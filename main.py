#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series per input file and reports
its underlying trend plus the time its baseline first departed.

Input:  a UTF-8 JSON line {"timestamps": [...], "values": [...]} per .in file
        in MAKEFUN_INPUT_DIR (default /input). Times are elapsed days,
        strictly increasing; values are positive amplitudes.
Output: a UTF-8 JSON line {"label": ..., "onset_time": ...} per matching
        .out file in MAKEFUN_OUTPUT_DIR (default /output), same stem.
        label is one of sustained_rise, step_stable, spike_recovery,
        no_change, insufficient_data. onset_time is a finite number inside
        the input time range for a change, else null.

Method (all in log10 amplitude, where baselines, steps and rises are
additive and the low inactive floor sits far below the active level):
  1. Split off low inactive (floor) readings: the largest gap (>=0.35 dex)
     in the lower part of the sorted log-values whose lower side is at
     most -0.6 dex; if no clean gap exists, a 1-D 2-means split whose low
     centre is at most -0.75 dex. Everything below the cut is floor, the
     rest is active. Isolated glitches stay active: they count for the
     data rules.
  2. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data whatever the shape.
  3. A short spike is looked for directly on the raw active readings
     with a donut baseline (median of the neighbours, excluding the
     point and its two nearest on each side): a brief elevation stands
     out, a step's bump fails the recovery check, a rise fails it too,
     and a restart transient fails the shape check.
  4. Otherwise the active readings are binned (~5 per bin) and two
     level tracks are kept: the bin median (low noise, but it moves
     when the mix of recurring levels shifts) and the median of the
     bin's upper half (it follows the upper operating level whatever
     the mix). Three change shapes are fitted on the binned levels
     (L1 loss, robust): a step up to a plateau, a flat-then-linear
     rise anchored at the pre level, and a spike that recovers toward
     the earlier baseline. A shape only competes when its best fit is
     close to the best fit of any shape, and a change must be novel
     (above every sustained pre-change level), persistent (a step
     stays up, a rise keeps climbing into its last third, a spike
     recovers), and big enough next to the series' own noise. A change
     found on the median track must also show on the upper track, so
     a mere mix shift cannot pose as a change. Otherwise no_change.
  5. Onset is refined on the raw active readings: for a step or spike,
     the split maximising the local two-sample median difference; for
     a rise, the anchored fit's breakpoint, with a wave guard: a
     pre-onset bump can sit on the rise line extrapolated backwards,
     so when the fitted onset is already high yet flat for days after
     it, the onset moves to where the slope actually turns on.
     The midpoint of the bracketing adjacent active readings is
     reported, so it lies inside the bracketing interval the checker
     tolerates.
  6. A detected change must be confirmed: at least 6 active readings
     spanning 10 days strictly before onset and at least 7 at/after
     onset spanning 14 days. Otherwise insufficient_data (this covers
     the tail-only rule: a departure with too few readings at the very
     end cannot be confirmed).

Pure standard library, deterministic, no network, no wall clock.
"""

import json
import math
import os
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

FLOOR_GAP_MIN = 0.35
FLOOR_MAX = -0.60
BIN_COARSE = 8
BIN_FINE = 3
BIN_MAX = 160
BIN_MIN = 8


def _l1(vals, centre):
    return sum(abs(v - centre) for v in vals)


def _linfit(xs, ys):
    """Least-squares line (slope, intercept) for paired lists."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return slope, my - slope * mx


def _sustained_max(levels, upto):
    """Highest level held for 3 consecutive bins before index `upto`.

    A lone transient bin cannot set it; a genuine earlier regime can.
    """
    if upto <= 0:
        return None
    pre = levels[:upto]
    if len(pre) < 3:
        return median(pre)
    best = None
    for i in range(len(pre) - 2):
        m = median(pre[i : i + 3])
        if best is None or m > best:
            best = m
    return best


def _bins(ta, ya, size):
    """Equal-count bins: (times, median levels, upper levels, starts).

    The median level is low-noise for a single operating level; the
    upper level (median of the bin's upper half) follows the upper
    operating level whatever the mix of recurring levels is.
    """
    na = len(ta)
    nb = min(BIN_MAX, max(BIN_MIN, (na + size - 1) // size))
    T, Lm, Lu, starts = [], [], [], []
    for b in range(nb):
        lo = b * na // nb
        hi = (b + 1) * na // nb
        if hi <= lo:
            continue
        starts.append(lo)
        T.append(median(ta[lo:hi]))
        s = sorted(ya[lo:hi])
        Lm.append(median(s))
        Lu.append(median(s[len(s) // 2 :]))
    return T, Lm, Lu, starts


def _sigma_of(levels):
    """Per-bin noise from first differences (robust to the change)."""
    if len(levels) < 3:
        return 0.005
    diffs = [levels[i + 1] - levels[i] for i in range(len(levels) - 1)]
    md = median(diffs)
    mad = median([abs(d - md) for d in diffs])
    return max(1.048 * mad, 0.005)


def _swing_of(levels):
    """90th percentile of |first differences|: the series' own swing.

    MAD-based sigma under-reads when a series mostly sits still and
    occasionally jumps between recurring levels; a change must clear
    the typical swing too, or a level flip poses as a change.
    """
    if len(levels) < 3:
        return 0.0
    ad = sorted(abs(levels[i + 1] - levels[i]) for i in range(len(levels) - 1))
    return ad[int(0.9 * (len(ad) - 1))]


def _fit_step(T, L):
    nb = len(L)
    cands = []
    for j in range(3, nb - 2):
        pre = median(L[:j])
        post = median(L[j:])
        loss = _l1(L[:j], pre) + _l1(L[j:], post)
        cands.append((loss, j, pre, post))
    cands.sort(key=lambda c: c[0])
    return cands


def _fit_rise(T, L):
    """Flat, then a line anchored at the pre level at the onset bin."""
    nb = len(L)
    cands = []
    for j in range(3, nb - 2):
        pre = median(L[:j])
        xs = [x - T[j] for x in T[j:]]
        ys = L[j:]
        num = sum(x * (y - pre) for x, y in zip(xs, ys))
        den = sum(x * x for x in xs)
        slope = num / den if den > 0 else 0.0
        loss = _l1(L[:j], pre) + sum(
            abs(y - (pre + slope * x)) for x, y in zip(xs, ys)
        )
        cands.append((loss, j, pre, slope, T[j]))
    cands.sort(key=lambda c: c[0])
    return cands


def _fit_spike(T, L, starts, na):
    nb = len(L)
    if nb < 7:
        return []

    def local_up(j):
        a = median(L[max(0, j - 4) : j]) if j > 0 else None
        b = median(L[j : min(nb, j + 4)])
        if a is None or b is None:
            return -1e9
        return b - a

    def local_down(r):
        a = median(L[max(0, r - 4) : r]) if r > 0 else None
        b = median(L[r : min(nb, r + 4)])
        if a is None or b is None:
            return 1e9
        return b - a

    ups = sorted((local_up(j), j) for j in range(3, nb - 2))
    downs = sorted((local_down(r), r) for r in range(4, nb - 1))
    top_ups = [j for u, j in ups[-8:] if u > 0]
    top_downs = [r for d, r in downs[:8] if d < 0]
    cands = []
    for j in top_ups:
        pre = median(L[:j])
        for r in top_downs:
            if r < j + 2:
                continue
            mid = median(L[j:r])
            post = median(L[r:])
            loss = _l1(L[:j], pre) + _l1(L[j:r], mid) + _l1(L[r:], post)
            cands.append((loss, j, r, pre, mid, post))
    cands.sort(key=lambda c: c[0])
    return cands


def _pick_spike(cands, T, L, starts, na, ta, sigma):
    """Return ((kind, j, r), loss) for the best gate-passing spike."""
    swing = _swing_of(L)
    for cand in cands[:8]:
        _, j, r, pre, mid, post = cand
        elev = mid - pre
        rec = abs(post - pre)
        post_last = median(L[max(r, len(L) - 3) :])
        rec_last = abs(post_last - pre)
        last_elev = starts[r] - 1 if r < len(starts) else na - 1
        dur = ta[last_elev] - ta[starts[j]]
        elev_readings = starts[r] - starts[j] if r < len(starts) else na - starts[j]
        smax = _sustained_max(L, j)
        novel = smax is None or mid >= smax + max(0.03, sigma)
        if (
            elev >= max(0.12, 3.0 * sigma, 0.8 * swing)
            and rec <= max(0.12, 0.5 * elev, 3.0 * sigma)
            and rec_last <= max(0.12, 0.5 * elev, 3.0 * sigma)
            and mid - post_last >= 0.5 * elev
            and dur >= 2.0
            and r - j >= 2
            and elev_readings >= 5
            and len(L) - r >= 3
            and novel
        ):
            return (("spike_recovery", j, r), cand[0])
    return None, None


def _pick_rise(cands, T, L, sigma):
    """Return ((kind, j, None), loss) for the best gate-passing rise."""
    nb = len(L)
    swing = _swing_of(L)
    for cand in cands[:8]:
        _, j, pre, slope, anchor = cand
        end = pre + slope * (T[-1] - anchor)
        total = end - pre
        post_n = nb - j
        third = max(1, post_n // 3)
        first_third = median(L[j + 1 : j + 1 + third]) if j + 1 < nb else pre
        last_third = median(L[nb - third : nb])
        smax = _sustained_max(L, j)
        novel = smax is None or end >= smax + max(0.05, 1.5 * sigma)
        if (
            slope > 0.0
            and total >= max(0.12, 4.0 * sigma, 0.5 * swing)
            and last_third - first_third >= max(0.10, 3.0 * sigma, 0.6 * swing)
            and novel
        ):
            return (("sustained_rise", j, None), cand[0])
    return None, None


def _pick_step(cands, T, L, sigma):
    """Return ((kind, j, None), loss) for the best gate-passing step."""
    nb = len(L)
    swing = _swing_of(L)
    for cand in cands[:8]:
        _, j, pre, post = cand
        jump = post - pre
        se = sigma * math.sqrt(1.0 / j + 1.0 / (nb - j))
        post_n = nb - j
        third = max(1, post_n // 3)
        last_third = median(L[nb - third : nb])
        slope_p, _ = _linfit(T[j:], L[j:])
        drift = abs(slope_p) * (T[-1] - T[j])
        # Late slope: a step's plateau is flat at the end; a slowing
        # rise still climbs there. Reject when the last third of the
        # post segment rises by more than a third of the jump.
        post_idx = list(range(j, nb))
        late_n = max(2, len(post_idx) // 3)
        late_idx = post_idx[-late_n:]
        slope_late, _ = _linfit(
            [T[i] for i in late_idx], [L[i] for i in late_idx]
        )
        late_rise = slope_late * (T[-1] - T[late_idx[0]])
        smax = _sustained_max(L, j)
        novel = smax is None or post >= smax + max(0.03, sigma)
        if (
            jump >= max(0.055, 4.0 * se, 2.0 * sigma, 0.8 * swing)
            and last_third - pre >= 0.6 * jump
            and drift <= 0.35 * jump + max(0.05, sigma)
            and late_rise <= 0.30 * jump + max(0.06, 1.5 * sigma)
            and novel
        ):
            return (("step_stable", j, None), cand[0])
    return None, None


def _rolling_median(ya, win=7):
    n = len(ya)
    half = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(ya[lo:hi]))
    return out


def _slope_over(ta, sm, i0, days):
    """Least-squares slope of the smoothed series over [ta[i0], +days]."""
    t0 = ta[i0]
    xs = []
    ys = []
    for i in range(i0, len(ta)):
        if ta[i] - t0 > days:
            break
        xs.append(ta[i])
        ys.append(sm[i])
    if len(xs) < 3:
        return 0.0
    slope, _ = _linfit(xs, ys)
    return slope


def _donut_spike(ta, ya):
    """Find a verified spike directly on the raw active readings.

    The baseline for a reading is the median of active readings
    2-12 days away on either side (time-based, so a dense cluster of
    spike readings cannot drag its own baseline up). A short elevation
    stands out in the residual; a step's residual bump fails the
    recovery check (its raw post level stays high); a rise fails it
    too; a restart transient fails the shape check (it starts at its
    peak right after a gap). Returns the run's start index, or None.
    """
    na = len(ta)
    if na < 20:
        return None
    # Subsample the evaluation points for very long series: a spike
    # lasting >=2 days still leaves >=4 subsampled readings, and the
    # neighbour scan stays cheap. Runs are mapped back to raw indices.
    step = max(1, na // 2000)
    idx = list(range(0, na, step))
    ns = len(idx)
    ts = [ta[i] for i in idx]
    ys = [ya[i] for i in idx]
    import bisect

    resid = []
    for a in range(ns):
        near = []
        for lo_t, hi_t in ((ts[a] - 12.0, ts[a] - 2.0), (ts[a] + 2.0, ts[a] + 12.0)):
            b0 = bisect.bisect_left(ts, lo_t)
            b1 = bisect.bisect_right(ts, hi_t)
            near.extend(ys[b0:b1])
        if len(near) < 3:
            near = []
            for lo_t, hi_t in (
                (ts[a] - 25.0, ts[a] - 2.0),
                (ts[a] + 2.0, ts[a] + 25.0),
            ):
                b0 = bisect.bisect_left(ts, lo_t)
                b1 = bisect.bisect_right(ts, hi_t)
                near.extend(ys[b0:b1])
        resid.append(ys[a] - (median(near) if near else ys[a]))
    med_r = median(resid)
    sig_r = max(1.4826 * median([abs(x - med_r) for x in resid]), 0.005)
    thresh = max(0.12, 3.0 * sig_r)
    best = None
    i = 0
    while i < ns:
        if resid[i] < thresh:
            i += 1
            continue
        j = i
        while j + 1 < ns and resid[j + 1] >= thresh:
            j += 1
        run = list(range(i, j + 1))
        run_days = ts[j] - ts[i]
        run_elev = median([resid[k] for k in run])
        pre_seg = ys[max(0, i - 10) : i]
        post_seg = ys[j + 1 : min(ns, j + 11)]
        if len(pre_seg) >= 4 and len(post_seg) >= 4:
            pre = median(pre_seg)
            post = median(post_seg)
            rec = abs(post - pre)
            pre_hi = sorted(pre_seg)[int(0.9 * (len(pre_seg) - 1))]
            novel = (pre + run_elev) >= pre_hi + 0.05
            gap_before = ts[i] - ts[i - 1] if i > 0 else 0.0
            starts_at_peak = resid[i] >= max(resid[k] for k in run) - 0.03
            transient = gap_before >= 4.0 and starts_at_peak
            if (
                len(run) >= 4
                and run_days >= 2.0
                and run_elev >= thresh
                and rec <= max(0.12, 0.5 * run_elev, 3.0 * sig_r)
                and novel
                and not transient
            ):
                score = run_elev * math.sqrt(len(run))
                if best is None or score > best[0]:
                    best = (score, i)
        i = j + 1
    return idx[best[1]] if best is not None else None


def classify(timestamps, values):
    """Return (label, onset_time or None) for one series."""
    n = len(timestamps)
    if n == 0 or len(values) != n:
        return "insufficient_data", None
    y = []
    for v in values:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return "insufficient_data", None
        if not math.isfinite(fv) or fv <= 0.0:
            fv = 1e-12
        y.append(math.log10(fv))
    t = [float(x) for x in timestamps]

    # ---- 1. floor split -----------------------------------------------
    ys = sorted(y)
    p70 = ys[min(n - 1, int(0.70 * n))]
    cut = None
    best_gap = 0.0
    for i in range(n - 1):
        if ys[i] > p70:
            break
        gap = ys[i + 1] - ys[i]
        if gap >= FLOOR_GAP_MIN and ys[i] <= FLOOR_MAX and gap > best_gap:
            best_gap = gap
            cut = 0.5 * (ys[i] + ys[i + 1])
    if cut is None:
        c0, c1 = ys[0], ys[-1]
        for _ in range(50):
            g0 = [v for v in y if abs(v - c0) <= abs(v - c1)]
            g1 = [v for v in y if abs(v - c0) > abs(v - c1)]
            if not g0 or not g1:
                break
            n0 = sum(g0) / len(g0)
            n1 = sum(g1) / len(g1)
            if abs(n0 - c0) < 1e-9 and abs(n1 - c1) < 1e-9:
                c0, c1 = n0, n1
                break
            c0, c1 = n0, n1
        if c0 > c1:
            c0, c1 = c1, c0
            g0, g1 = g1, g0
        if c1 - c0 >= 0.45 and c0 <= -0.75 and len(g0) >= 3:
            cut = 0.5 * (c0 + c1)
    ta = []
    ya = []
    for tt, yy in zip(t, y):
        if cut is None or yy >= cut:
            ta.append(tt)
            ya.append(yy)
    na = len(ta)

    # ---- 2. rules A / B ------------------------------------------------
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- 2b. short spike on the raw readings ---------------------------
    donut_k = _donut_spike(ta, ya)
    if donut_k is not None:
        best_k = donut_k
        best_score = None
        for k in range(max(1, donut_k - 2), min(na - 1, donut_k + 2) + 1):
            a = median(ya[max(0, k - 4) : k])
            b = median(ya[k : min(na, k + 4)])
            if best_score is None or b - a > best_score:
                best_score = b - a
                best_k = k
        onset = 0.5 * (ta[best_k - 1] + ta[best_k])
        onset = min(max(onset, t[0]), t[-1])
        pre_n = best_k
        post_n = na - best_k
        pre_span = ta[best_k - 1] - ta[0] if best_k > 0 else 0.0
        post_span = ta[-1] - ta[best_k] if best_k < na else 0.0
        if pre_n < 6 or pre_span < 10.0 or post_n < 7 or post_span < 14.0:
            return "insufficient_data", None
        return "spike_recovery", onset

    # ---- 3. binned levels (median + upper) ------------------------------
    T, Lm, Lu, starts = _bins(ta, ya, BIN_COARSE)
    nb = len(Lm)
    if nb < 6:
        return "insufficient_data", None
    sig_m = _sigma_of(Lm)
    sig_u = _sigma_of(Lu)
    Tf, Lmf, Luf, starts_f = _bins(ta, ya, BIN_FINE)
    sig_uf = _sigma_of(Luf)

    step_m = _fit_step(T, Lm)
    rise_m = _fit_rise(T, Lm)
    step_u = _fit_step(T, Lu)
    rise_u = _fit_rise(T, Lu)
    spike_u = _fit_spike(T, Lu, starts, na)
    spike_f = _fit_spike(Tf, Luf, starts_f, na)

    # ---- 4. model selection --------------------------------------------
    # Spike on the upper tracks first (it is distinctive, and its
    # recovery gates already separate it from steps and rises).
    # Then rise and step compete by fit loss: a step's rise fit can
    # look plausible and a slow rise's step fit can too, but the true
    # shape fits clearly better. A median-track change must also show
    # on the upper track, so a mix shift of recurring levels cannot
    # pose as a change. Each candidate carries its own binning, so a
    # fine-track onset index is never read against coarse starts.
    model = None
    model_T = None
    model_L = None
    model_starts = None
    model_nb = None
    spike_cand = None
    m, loss = _pick_spike(spike_f, Tf, Luf, starts_f, na, ta, sig_uf)
    if m is not None:
        spike_cand = (m, loss, Tf, Luf, starts_f)
    m, loss = _pick_spike(spike_u, T, Lu, starts, na, ta, sig_u)
    if m is not None and (spike_cand is None or loss < spike_cand[1]):
        spike_cand = (m, loss, T, Lu, starts)
    if spike_cand is not None:
        model, _l, model_T, model_L, model_starts = spike_cand
        model_nb = len(model_L)
    if model is None:
        rise_cand = None
        m, loss = _pick_rise(rise_u, T, Lu, sig_u)
        if m is not None:
            rise_cand = (m, loss, T, Lu, starts)
        if rise_cand is None:
            m, loss = _pick_rise(rise_m, T, Lm, sig_m)
            if m is not None:
                _, j, _r = m
                post_n = nb - j
                third = max(1, post_n // 3)
                first_u = median(Lu[j + 1 : j + 1 + third]) if j + 1 < nb else 0.0
                last_u = median(Lu[nb - third : nb])
                first_m = median(Lm[j + 1 : j + 1 + third]) if j + 1 < nb else 0.0
                last_m = median(Lm[nb - third : nb])
                if last_u - first_u >= 0.5 * (last_m - first_m):
                    rise_cand = (m, loss, T, Lm, starts)
        step_cand = None
        m, loss = _pick_step(step_u, T, Lu, sig_u)
        if m is not None:
            step_cand = (m, loss, T, Lu, starts)
        if step_cand is None:
            m, loss = _pick_step(step_m, T, Lm, sig_m)
            if m is not None:
                _, j, _r = m
                pre_u = median(Lu[:j])
                post_u = median(Lu[j:])
                jump = median(Lm[j:]) - median(Lm[:j])
                if post_u - pre_u >= 0.5 * jump:
                    step_cand = (m, loss, T, Lm, starts)
        if rise_cand is not None and step_cand is not None:
            pick = rise_cand if rise_cand[1] <= step_cand[1] else step_cand
            # Tiebreak on the fine upper track: with ~3x more bins, a
            # gradual climb separates from an abrupt step far better
            # than on the coarse track.
            fr, fl_r = _pick_rise(_fit_rise(Tf, Luf), Tf, Luf, sig_uf)
            fs, fl_s = _pick_step(_fit_step(Tf, Luf), Tf, Luf, sig_uf)
            if fr is not None and fs is not None:
                pick = rise_cand if fl_r <= fl_s else step_cand
            model, _l, model_T, model_L, model_starts = pick
        elif rise_cand is not None:
            model, _l, model_T, model_L, model_starts = rise_cand
        elif step_cand is not None:
            model, _l, model_T, model_L, model_starts = step_cand
        if model is not None:
            model_nb = len(model_L)
    if model is None:
        return "no_change", None

    kind, j, r = model
    Tm = model_T
    Lm_sel = model_L
    k0 = model_starts[j]

    # ---- 5. onset refinement on raw active readings --------------------
    bin_size = max(1, na // model_nb)
    win = min(120, max(15, 3 * bin_size))
    lo_k = max(1, k0 - win)
    hi_k = min(na - 1, k0 + win)

    if kind in ("step_stable", "spike_recovery"):
        w2 = min(12, max(4, na // 8))
        scored = []
        for k in range(lo_k, hi_k + 1):
            a = median(ya[max(0, k - w2) : k])
            b = median(ya[k : min(na, k + w2)])
            scored.append((b - a, k))
        if scored:
            top = max(s for s, _ in scored)
            near = [k for s, k in scored if s >= top - 0.25 * max(top, 0.02)]
            best_k = min(near, key=lambda k: (abs(k - k0), k))
        else:
            best_k = k0
        onset = 0.5 * (ta[best_k - 1] + ta[best_k])
    else:
        # sustained_rise: refine the breakpoint by the anchored fit's
        # loss as the onset bracket moves over raw active readings.
        # The scan runs on the fine upper bins: with ~3x more points
        # than the coarse track, the loss minimum is far sharper.
        scan_T = Tf
        scan_L = Luf
        def anchored_loss(mid_t):
            pre_idx = [i for i, x in enumerate(scan_T) if x < mid_t]
            post_idx = [i for i, x in enumerate(scan_T) if x >= mid_t]
            if len(pre_idx) < 2 or len(post_idx) < 3:
                return None
            pre = median([scan_L[i] for i in pre_idx])
            xs = [scan_T[i] - mid_t for i in post_idx]
            num = sum(x * (scan_L[i] - pre) for x, i in zip(xs, post_idx))
            den = sum(x * x for x in xs)
            slope = num / den if den > 0 else 0.0
            return sum(abs(scan_L[i] - pre) for i in pre_idx) + sum(
                abs(scan_L[i] - (pre + slope * (scan_T[i] - mid_t)))
                for i in post_idx
            )

        best_k = k0
        best_loss = anchored_loss(0.5 * (ta[k0 - 1] + ta[k0]))
        for k in range(lo_k, hi_k + 1):
            mid_t = 0.5 * (ta[k - 1] + ta[k])
            loss = anchored_loss(mid_t)
            if loss is None:
                continue
            if best_loss is None or loss < best_loss - 1e-12 or (
                abs(loss - best_loss) <= 1e-12 and abs(k - k0) < abs(best_k - k0)
            ):
                best_loss = loss
                best_k = k
        onset = 0.5 * (ta[best_k - 1] + ta[best_k])

        # Raw-data scan: with the slope fixed from the binned rise fit,
        # the L1 loss over the raw active readings localises a linear
        # breakpoint far more sharply than binned scans do.
        pre_r0 = median(Lm_sel[:j])
        xs_r0 = [x - Tm[j] for x in Tm[j:]]
        num_r0 = sum(x * (yy - pre_r0) for x, yy in zip(xs_r0, Lm_sel[j:]))
        den_r0 = sum(x * x for x in xs_r0)
        slope_r0 = num_r0 / den_r0 if den_r0 > 0 else 0.0
        if slope_r0 > 0.0 and na <= 3000:
            raw_best_k = best_k
            raw_best_loss = None
            for k in range(lo_k, hi_k + 1):
                mid_t = 0.5 * (ta[k - 1] + ta[k])
                pre_raw = median(ya[:k]) if k > 0 else ya[0]
                loss = sum(abs(ya[i] - pre_raw) for i in range(k))
                loss += sum(
                    abs(ya[i] - (pre_raw + slope_r0 * (ta[i] - mid_t)))
                    for i in range(k, na)
                )
                if raw_best_loss is None or loss < raw_best_loss - 1e-12:
                    raw_best_loss = loss
                    raw_best_k = k
            best_k = raw_best_k
            onset = 0.5 * (ta[best_k - 1] + ta[best_k])

        # Curved rises (steep early, flat late: sqrt, two-stage) defeat
        # the straight-line scan: the line fit spreads the misfit and
        # pulls the breakpoint far too early. When the post segment's
        # early slope is at least twice its late slope, the onset is
        # instead the first sustained departure from the pre level:
        # two consecutive 5-reading windows whose medians clear it.
        # A linear rise keeps the scan's answer.
        mid_t = onset
        post_b = [i for i, x in enumerate(scan_T) if x >= mid_t]
        if len(post_b) >= 6:
            third = max(2, len(post_b) // 3)
            early_b = post_b[:third]
            late_b = post_b[-third:]
            s_early, _ = _linfit(
                [scan_T[i] for i in early_b], [scan_L[i] for i in early_b]
            )
            s_late, _ = _linfit(
                [scan_T[i] for i in late_b], [scan_L[i] for i in late_b]
            )
            if s_early > 0.0 and s_early >= 2.0 * max(s_late, 0.001):
                base = median(ya[: max(1, k0 // 2)])
                thr = base + max(0.04, 1.5 * sig_u)
                for k in range(lo_k, hi_k + 1):
                    if k + 10 > na:
                        break
                    w1 = median(ya[k : k + 5])
                    w2 = median(ya[k + 5 : k + 10])
                    if w1 >= thr and w2 >= thr:
                        best_k = k
                        onset = 0.5 * (ta[best_k - 1] + ta[best_k])
                        break

        # Wave guard: a pre-onset bump can sit exactly on the rise line
        # extrapolated backwards, pulling the loss minimum far too
        # early. A bump is already high at the fitted onset yet flat
        # for days after it; a genuine gradual rise starts at the
        # pre level and climbs. When the fitted onset looks like a
        # bump, move it to where the slope actually turns on.
        # The baseline is the earliest half of the pre-onset readings:
        # uncontaminated by a late pre-onset wave.
        pre_r = median(Lm_sel[:j])
        xs_r = [x - Tm[j] for x in Tm[j:]]
        num_r = sum(x * (yy - pre_r) for x, yy in zip(xs_r, Lm_sel[j:]))
        den_r = sum(x * x for x in xs_r)
        slope_r = num_r / den_r if den_r > 0 else 0.0
        total_r = slope_r * (Tm[-1] - Tm[j])
        if slope_r > 0.0 and total_r > 0.0:
            base = median(ya[: max(1, k0 // 2)])
            sm = _rolling_median(ya, 7)
            ka = best_k
            early_level = median(sm[ka : min(na, ka + 4)])
            stall = _slope_over(ta, sm, ka, 8.0)
            if early_level >= base + 0.05 and stall < 0.3 * slope_r:
                turn = None
                for k in range(ka, min(na - 1, ka + win) + 1):
                    s1 = _slope_over(ta, sm, k, 12.0)
                    if s1 < 0.7 * slope_r:
                        continue
                    t_end = ta[k] + 12.0
                    idx = [i for i in range(k, na) if ta[i] <= t_end]
                    if not idx:
                        continue
                    last = idx[-1]
                    lvl = median(sm[max(k, last - 2) : last + 1])
                    if lvl >= base + 0.35 * total_r:
                        turn = k
                        break
                if turn is not None:
                    best_k = turn
                    onset = 0.5 * (ta[best_k - 1] + ta[best_k])

    onset = min(max(onset, t[0]), t[-1])

    # ---- 6. confirmation gate on the refined onset ---------------------
    pre_n = best_k
    post_n = na - best_k
    pre_span = ta[best_k - 1] - ta[0] if best_k > 0 else 0.0
    post_span = ta[-1] - ta[best_k] if best_k < na else 0.0
    if pre_n < 6 or pre_span < 10.0 or post_n < 7 or post_span < 14.0:
        return "insufficient_data", None
    return kind, onset


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            line = fh.read().strip()
        data = json.loads(line)
        label, onset = classify(data["timestamps"], data["values"])
    except Exception:
        label, onset = "insufficient_data", None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[: -len(".in")]
        process_file(
            os.path.join(in_dir, name),
            os.path.join(out_dir, stem + ".out"),
        )


if __name__ == "__main__":
    main()
