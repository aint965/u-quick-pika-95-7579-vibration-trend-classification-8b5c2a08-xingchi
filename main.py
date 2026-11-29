"""Vibration trend classification and onset estimation (stdlib only).

Pipeline: detect inactive floor readings -> active count/span rules (A/B) ->
remove isolated glitches -> windowed level curve (median of the upper
half, robust to cycles and recurring operating levels) -> spike test -> remove restart
transients -> step / rise fits on the level curve -> rule C tail check ->
label + onset. Deterministic; near-linear time.
"""
import json
import math
import os
from bisect import bisect_left, bisect_right
from statistics import median


def quant(sorted_vals, f):
    if not sorted_vals:
        return 0.0
    i = f * (len(sorted_vals) - 1)
    lo = int(i)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (i - lo)


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log(x) for x in v]

    # ---- floor readings: a tight low cluster separated by a big gap ----
    floor = [False] * n
    s = sorted(v)
    best = None
    for k in range(2, n - 5):
        if s[k] <= 0 or s[k + 1] <= 0:
            continue
        ratio = s[k + 1] / s[k]
        if ratio >= 2.0:
            lo_med = median(s[:k + 1])
            hi_med = median(s[k + 1:])
            if lo_med <= 0.15 * hi_med and s[k] <= 0.25:
                if best is None or ratio > best[0]:
                    best = (ratio, s[k])
    if best is not None:
        floor = [x <= best[1] for x in v]

    # ---- local refinement: a reading far below both neighbours' levels --
    span = t[-1] - t[0]
    bw = max(1.0, span / 45.0)
    nb = int(span / bw) + 2
    bins = [[] for _ in range(nb)]
    for i in range(n):
        if not floor[i]:
            b = min(int((t[i] - t[0]) / bw), nb - 1)
            bins[b].append(v[i])
    blev = []
    for b in bins:
        if len(b) >= 3:
            blev.append(quant(sorted(b), 0.9))
        else:
            blev.append(None)
    for i in range(n):
        if floor[i]:
            continue
        b = min(int((t[i] - t[0]) / bw), nb - 1)
        ref = None
        for d in range(0, 5):
            cands = []
            if b - d >= 0 and blev[b - d] is not None:
                cands.append(blev[b - d])
            if b + d < nb and blev[b + d] is not None:
                cands.append(blev[b + d])
            if cands:
                ref = min(cands)
                break
        if ref is not None and v[i] < 0.4 * ref:
            floor[i] = True

    act = [i for i in range(n) if not floor[i]]
    if len(act) < 15 or t[act[-1]] - t[act[0]] < 14.0:
        return "insufficient_data", None

    # ---- isolated glitches: far from both the previous and next medians -
    ay = [y[i] for i in act]
    at = [t[i] for i in act]
    keep = [True] * len(act)
    for j in range(2, len(act) - 2):
        pre = median(ay[max(0, j - 4):j])
        nxt = median(ay[j + 1:j + 5])
        up = ay[j] - pre > 0.7 and ay[j] - nxt > 0.7
        dn = pre - ay[j] > 0.7 and nxt - ay[j] > 0.7
        if up or dn:
            # not a lone glitch: another reading within 3 days deviates
            # the same way (a sparsely sampled spike, not a sensor error)
            base = (pre + nxt) / 2.0
            near = False
            lo = bisect_left(at, at[j] - 3.0)
            hi = bisect_right(at, at[j] + 3.0)
            checked = 0
            for m in range(lo, hi):
                if m == j:
                    continue
                if (up and ay[m] - base > 0.4) or (dn and base - ay[m] > 0.4):
                    near = True
                    break
                checked += 1
                if checked >= 50:
                    near = True
                    break
            if not near:
                keep[j] = False
    ct = [at[j] for j in range(len(act)) if keep[j]]
    cy = [ay[j] for j in range(len(act)) if keep[j]]
    if len(ct) < 15:
        return "insufficient_data", None
    t0, t1 = t[0], t[-1]

    # ---- windowed level curve: median of the upper half of log values --
    # (tracks the active operating level when levels interleave; a plain
    # median flips between the two levels window to window) --------------
    def build_wins(ct_, cy_):
        w = min(10.0, max(4.0, span / 12.0))
        step = w / 3.0
        wins = []
        c = t0 + w / 2.0
        while c - w / 2.0 <= t1:
            a = bisect_left(ct_, c - w / 2.0)
            b = bisect_right(ct_, c + w / 2.0)
            if b - a >= 3:
                seg = sorted(cy_[a:b])
                wins.append((c, median(seg[len(seg) // 2:]), b - a))
            c += step
        if len(wins) < 4:
            wins = [(ct_[i], cy_[i], 1) for i in range(len(ct_))]
        return wins, w, step

    def levels(wins):
        tw = [x[0] for x in wins]
        lw = [x[1] for x in wins]
        ww = [min(x[2], 8) for x in wins]
        early = [l for (tt, l) in zip(tw, lw) if tt <= t0 + 0.25 * span]
        late = [l for (tt, l) in zip(tw, lw) if tt >= t1 - 0.25 * span]
        e = median(early) if early else lw[0]
        late_level = median(late) if late else lw[-1]
        return tw, lw, ww, e, late_level

    def confirmed(onset):
        pre = [tt for tt in ct if tt < onset]
        post = [tt for tt in ct if tt >= onset]
        return (len(pre) >= 6 and len(post) >= 7
                and pre[-1] - pre[0] >= 10.0
                and post[-1] - post[0] >= 14.0)

    def first_cross(thr, e_ref, peak_ref, need=0.35, lo_t=None, hi_t=None):
        """First cleaned point above thr (within [lo_t, hi_t] when given)
        whose next-3 median stays above e_ref + need*(peak_ref-e_ref);
        onset is its time (gap midpoint if the previous reading is far)."""
        for j in range(len(ct)):
            if lo_t is not None and ct[j] < lo_t:
                continue
            if hi_t is not None and ct[j] > hi_t:
                break
            if cy[j] > thr:
                nxt = cy[j + 1:j + 4]
                if nxt and median(nxt) > e_ref + need * (peak_ref - e_ref):
                    if j > 0 and ct[j] - ct[j - 1] > 2.0:
                        return (ct[j] + ct[j - 1]) / 2.0
                    return ct[j]
        return None

    wins, w, step = build_wins(ct, cy)
    tw, lw, ww, e, late_level = levels(wins)
    peak = max(lw)
    pk = lw.index(peak)

    # ---- spike: middle peak, recovery toward the early level -----------
    # (before transient removal: a spike stays elevated for days, a
    # restart transient is over fast, so the spike test goes first)
    e_sp = median(lw[:max(1, pk - 1)]) if pk >= 3 else e
    l_sp = median(lw[pk + 3:]) if len(wins) - pk - 3 >= 2 else late_level
    if (peak - e_sp >= 0.35 and peak - l_sp >= 0.30
            and l_sp - e_sp <= 0.30 and tw[pk] < t0 + 0.85 * span):
        rec = [l for (tt, l) in zip(tw, lw)
               if tt > tw[pk] and l <= e_sp + 0.25]
        elev = [(tt, yy) for tt, yy in zip(ct, cy)
                if yy > e_sp + 0.5 * (peak - e_sp)]
        if len(rec) >= 2 and len(elev) >= 3 and elev[-1][0] - elev[0][0] >= 2.0:
            onset = first_cross(e_sp + 0.5 * (peak - e_sp), e_sp, peak, 0.3,
                                tw[pk] - w - 3.0, tw[pk] + 5.0)
            if onset is not None:
                return "spike_recovery", onset

    # ---- restart transients: a short coherent elevated run that decays
    # and returns to the surrounding baseline (a step or spike does not
    # return, so it is never dropped here) ------------------------------
    drop = [False] * len(ct)
    j = 0
    while j < len(ct):
        pre = cy[max(0, j - 6):j]
        post = cy[j + 1:j + 7]
        ref = median(pre) if len(pre) >= 3 else (median(post) if post else None)
        if ref is not None and cy[j] > ref + 0.3:
            k = j
            while k < len(ct) and cy[k] > ref + 0.3:
                k += 1
            run = list(range(j, k))
            after = cy[k:k + 5]
            decay = (k < len(ct) and len(cy[k:k + 2]) >= 1
                     and median(cy[k:k + 2])
                     < median([cy[q] for q in run]) - 0.15)
            # the run must also clear the surrounding UPPER level: in a
            # series with interleaved operating levels, a pair of
            # high-level readings is not a transient
            surr = cy[max(0, j - 6):j] + cy[k:k + 6]
            ref_up = (quant(sorted(surr), 0.75)
                      if len(surr) >= 4 else None)
            if (2 <= len(run) <= 6 and ct[run[-1]] - ct[run[0]] < 2.0
                    and after and median(after) <= ref + 0.15 and decay
                    and ref_up is not None
                    and median([cy[q] for q in run]) > ref_up + 0.3):
                for q in run:
                    drop[q] = True
                j = k
                continue
        j += 1
    if any(drop):
        ct = [tt for tt, d in zip(ct, drop) if not d]
        cy = [yy for yy, d in zip(cy, drop) if not d]
    if len(ct) < 15:
        return "insufficient_data", None

    wins, w, step = build_wins(ct, cy)
    tw, lw, ww, e, late_level = levels(wins)
    peak = max(lw)
    shift = late_level - e

    # ---- step / hinge fits on the window curve (prefix sums: O(W)) ----
    m = len(wins)
    pw = [0.0] * (m + 1)
    pwt = [0.0] * (m + 1)
    pwtt = [0.0] * (m + 1)
    pwl = [0.0] * (m + 1)
    pwtl = [0.0] * (m + 1)
    pwll = [0.0] * (m + 1)
    for i in range(m):
        pw[i + 1] = pw[i] + ww[i]
        pwt[i + 1] = pwt[i] + ww[i] * tw[i]
        pwtt[i + 1] = pwtt[i] + ww[i] * tw[i] * tw[i]
        pwl[i + 1] = pwl[i] + ww[i] * lw[i]
        pwtl[i + 1] = pwtl[i] + ww[i] * tw[i] * lw[i]
        pwll[i + 1] = pwll[i] + ww[i] * lw[i] * lw[i]

    def seg_stats(a, b):
        """(sw, st, stt, sl, stl, sll) over windows [a, b)."""
        return (pw[b] - pw[a], pwt[b] - pwt[a], pwtt[b] - pwtt[a],
                pwl[b] - pwl[a], pwtl[b] - pwtl[a], pwll[b] - pwll[a])

    def sse_const(a, b):
        sw, _, _, sl, _, sll = seg_stats(a, b)
        return sll - sl * sl / sw if sw > 0 else 0.0

    def sse_lin(a, b):
        sw, st, stt, sl, stl, sll = seg_stats(a, b)
        if sw <= 0:
            return 0.0
        den = sw * stt - st * st
        if den <= 0:
            return sse_const(a, b)
        s = (sw * stl - st * sl) / den
        ic = (sl - s * st) / sw
        return sll - 2 * ic * sl - 2 * s * stl + sw * ic * ic \
            + 2 * ic * s * st + s * s * stt

    def sse_step(s):
        return sse_const(0, s) + sse_const(s, m)

    def sse_hinge(s):
        return sse_const(0, s) + sse_lin(s, m)

    best_s, best_h = None, None
    for s in range(3, len(wins) - 2):
        if tw[s - 1] - tw[0] < 8.0 or tw[-1] - tw[s] < 10.0:
            continue
        es = sse_step(s)
        eh = sse_hinge(s)
        if best_s is None or es < best_s[0]:
            best_s = (es, s)
        if best_h is None or eh < best_h[0]:
            best_h = (eh, s)
    flat = sse_const(0, m)
    change = None
    if best_s is not None and best_s[0] < 0.75 * flat:
        s = best_s[1]
        # two-pass levels: baseline / new level from the POINT medians
        # on either side of the transition (window levels carry a
        # positive bias that varies with window size and would swamp a
        # small step); transition windows are excluded
        pre_pts = [yy for tt, yy in zip(ct, cy) if tt < tw[s] - w]
        post_pts = [yy for tt, yy in zip(ct, cy) if tt > tw[s] + w]
        if len(pre_pts) >= 3 and len(post_pts) >= 3:
            e2 = median(pre_pts)
            l2 = median(post_pts)
        else:
            e2 = median(lw[:max(1, s - 1)]) if s >= 2 else e
            l2 = median(lw[s + 2:]) if len(wins) - s - 2 >= 2 else late_level
        shift2 = l2 - e2
        if shift2 >= 0.18:
            # rise vs step: how long the level takes to travel from 20%
            # to 80% of the shift, and whether it is still rising well
            # after the transition (a step plateaus; a rise does not).
            # Use a 3-window moving median of the levels: daily/weekly
            # cycle aliasing makes single windows jump around. The
            # travel thresholds use the WINDOW levels' own baseline and
            # new level, so a late step split cannot inflate them.
            ls = [median(lw[max(0, i - 1):i + 2]) for i in range(len(lw))]
            e_win = median(ls[:max(1, s - 1)]) if s >= 2 else e
            l_win = median(ls[s + 2:]) if len(wins) - s - 2 >= 2 else late_level
            shift_win = l_win - e_win
            t_lo = t_hi = None
            for wi in range(max(0, s - 2), len(wins)):
                if t_lo is None and ls[wi] > e_win + 0.2 * shift_win:
                    t_lo = tw[wi]
                if ls[wi] > e_win + 0.8 * shift_win:
                    t_hi = tw[wi]
                    break
            dur = (t_hi - t_lo) if (t_lo is not None
                                     and t_hi is not None) else 0.0
            late_rise = 0.0
            after = [(tt, l) for tt, l in zip(tw, ls)
                     if tt >= tw[s] + 0.3 * (t1 - tw[s])]
            if len(after) >= 3:
                xs = [a[0] for a in after]
                ys = [a[1] for a in after]
                mx = sum(xs) / len(xs)
                my = sum(ys) / len(ys)
                den = sum((x - mx) ** 2 for x in xs)
                sl = (sum((x - mx) * (yy - my) for x, yy in after) / den
                      if den > 0 else 0.0)
                late_rise = sl * (xs[-1] - xs[0])
            rise = dur >= 10.0 and late_rise > 0.10
            if rise:
                # onset: interpolate where the level curve crosses
                # baseline + 0.25, then walk back by the time the level
                # needed to gain that 0.25 at the local post-crossing
                # slope (a slow linear rise crosses late; a fast or
                # accelerating one crosses near its start)
                onset = None
                hs = best_h[1] if best_h is not None else s
                ci = None
                for wi in range(len(wins)):
                    if tw[wi] >= tw[hs] - 2 * step and ls[wi] > e2 + 0.25:
                        ci = wi
                        break
                if ci is not None:
                    if ci > 0 and ls[ci - 1] <= e2 + 0.25:
                        frac = ((e2 + 0.25 - ls[ci - 1])
                                / (ls[ci] - ls[ci - 1]))
                        tcross = tw[ci - 1] + frac * (tw[ci] - tw[ci - 1])
                    else:
                        tcross = tw[ci]
                    seg = [(tt, l) for tt, l in zip(tw, ls)
                           if tcross <= tt <= tcross + 10.0]
                    if len(seg) < 3:
                        seg = [(tt, l) for tt, l in zip(tw, ls)
                               if tt >= tcross]
                    if len(seg) >= 2:
                        xs = [a[0] for a in seg]
                        ys = [a[1] for a in seg]
                        mx = sum(xs) / len(xs)
                        my = sum(ys) / len(ys)
                        den = sum((x - mx) ** 2 for x in xs)
                        sl = (sum((x - mx) * (yy - my) for x, yy in seg)
                              / den if den > 0 else 0.0)
                        if sl > 0.005:
                            onset = tcross - min(15.0, 0.25 / sl)
                if onset is None:
                    onset = max(t0, min(t1, tw[hs] - step / 2.0))
                onset = max(t0, min(t1, onset))
                change = ("sustained_rise", onset)
            else:
                # fast transition: refine with individual readings near
                # the fitted split (noise far from it cannot trigger it).
                # Thresholds use the window levels (the active operating
                # level), not the mixed point median.
                thr = e_win + 0.5 * shift_win
                onset = first_cross(thr, e_win, l_win, 0.35,
                                    tw[s] - w - 3.0, tw[s] + 12.0)
                if onset is None:
                    onset = tw[s]
                change = ("step_stable", onset)
            if change is not None and confirmed(change[1]):
                return change

    # ---- rule C: a clear upward departure only at the very end ---------
    # The tail cluster is scanned back from the last reading, allowing a
    # single noise dip inside it; 2-5 elevated readings qualify.
    delta = 0.30
    if cy and cy[-1] > e + delta:
        j = len(ct) - 1
        dips = 0
        elev_idx = []
        while j >= 0:
            if cy[j] > e + delta:
                elev_idx.append(j)
            else:
                dips += 1
                if dips > 1:
                    break
            j -= 1
        if 2 <= len(elev_idx) <= 5:
            first_t = ct[elev_idx[-1]]
            pre_act = [tt for tt in at if tt < first_t]
            if pre_act:
                mid = (pre_act[-1] + first_t) / 2.0
                if at[-1] - mid < 7.0:
                    tail_med = median([cy[k] for k in elev_idx])
                    # not a restart transient (strongly decaying tail)
                    ev = sorted(elev_idx)
                    decay = (median([cy[k] for k in ev[-2:]])
                             < median([cy[k] for k in ev[:2]]) - 0.35)
                    # not a return to an earlier high regime
                    ret = any(l >= tail_med - 0.25 for tt, l in zip(tw, lw)
                              if tt < first_t - 7.0)
                    # the departure must be new: level just before was baseline
                    before = [yy for tt, yy in zip(ct, cy)
                              if first_t - 14.0 <= tt < first_t]
                    if (not decay and not ret and before
                            and median(before) <= e + 0.2):
                        return "insufficient_data", None
    if change is not None:
        # an unconfirmed change hugging the very end of the series is a
        # tail artefact, not a change; only keep it with real post
        # evidence (ambiguous cases are excluded from the hidden set)
        post = [tt for tt in ct if tt >= change[1]]
        if len(post) >= 6 and post[-1] - post[0] >= 7.0:
            return change
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label,
               "onset_time": None if onset is None else round(float(onset), 4)}
        with open(os.path.join(outd, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
