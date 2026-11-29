#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (keys `timestamps` and
`values`) and writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR
(keys `label` and `onset_time`).

Method (see the prose design spec for the reasoning):
  * work in log10(value): level changes are multiplicative;
  * split low inactive "floor" readings off the active series by the largest
    gap in the sorted log-values, with guards so a genuine step or spike is
    never mistaken for floor;
  * drop isolated single-reading glitches (values only; their times stay);
  * apply the brief's rules A (<15 active readings) and B (active span <14 d);
  * scan split points with three least-squares models -- a two-level model,
    a kink model (constant before, straight line after), and a continuity
    kink (the post line is pinned to the pre level at the kink, which locates
    gradual rises far better) -- all scored from prefix sums, so the scan is
    linear; a local 5-vs-5 jump score backs it up for short spikes. A change
    needs a real level shift and a large residual improvement, so slow
    negligible drift does not count;
  * the onset is the kink split; its time is the midpoint of the bracketing
    active readings;
  * the shape (rise / step / spike) comes from robust medians before, just
    after (skipping the ramp/overshoot), and at the end of the change;
  * rule C (a clear departure only at the very end, 2-5 readings, <7 days)
    is checked when no change is confirmed; otherwise the answer is no_change.

Standard library only. Deterministic: no randomness, no clock, no unordered
iteration. Only the contents of the output directory are ever cleared (the
.out files being replaced); the directory itself is never removed.
"""

import json
import math
import os
import sys

# --- tunables (decades = units of log10) -----------------------------------
FLOOR_GAP_BIG = 0.60      # confident floor split: gap this large in log space
FLOOR_GAP_SMALL = 0.35    # cautious floor split: gap this large + interleaving
FLOOR_GAP_TINY = 0.15     # bridged-gap floor split: small gap + big level ratio
FLOOR_RATIO_BIG = 4.0     # confident split needs low median <= high / this
FLOOR_RATIO_SMALL = 2.5   # cautious split needs low median <= high / this
FLOOR_RATIO_TINY = 3.0    # bridged-gap split needs low median <= high / this
FLOOR_BOTTOM_SPREAD = 0.15  # the lowest half of the low side must span <= this
GLITCH_DEVIATION = 0.60   # a lone reading this far from its neighbours is a glitch
GLITCH_NEIGHBOUR_SPREAD = 0.35  # neighbours must agree this tightly to call it
MIN_SHIFT = 0.05          # smallest level shift that counts as a change
MIN_F = 12.0              # smallest residual-improvement ratio for a change
LOCAL_WINDOW = 5          # readings per side of the local jump score
MIN_LOCAL_SHIFT = 0.15    # smallest local jump that counts (a genuine short
                          # spike jumps ~0.2 dex; cycles jump ~0.1, and the
                          # repetition guard below keeps those out)
MIN_LOCAL_SCORE = 6.0     # smallest local jump score (in noise units)
EARLY_SKIP = 4            # readings skipped after onset before the early level
EARLY_WINDOW = 7          # readings in the early-post level window
LATE_WINDOW = 7           # readings in the late-post level window
SPIKE_RECOVERED = 0.40    # fraction of elevation gone by the end => spike
RISE_FRACTION = 0.25      # late-minus-early over early-minus-pre => rise
RISE_MIN_CLIMB = 0.10     # a rise must climb at least this much after the
                          # early window (cycle phase alone moves ~0.07)
SPIKE_MIN_READINGS = 5    # elevated readings needed to call a spike, not a blip
SPIKE_MIN_SPAN = 2.0      # days of elevation needed for a spike
RULE_C_MAX_TAIL = 5       # rule C: at most this many elevated tail readings
RULE_C_MIN_TAIL = 2       # rule C: at least this many elevated tail readings
RULE_C_MAX_DAYS = 7.0     # rule C: tail shorter than this many days
RULE_C_MIN_SHIFT = 0.10   # rule C: tail clearly above the earlier level
LOG10 = math.log(10.0)


def median(xs):
    """Median of a non-empty sequence of numbers."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def split_floor(logs):
    """Return the log-value cut separating floor readings from active ones.

    None when there is no floor. The cut is the midpoint of the largest gap
    between consecutive sorted log-values, accepted only when the gap is big
    enough and the low side really is a floor (far below the high side, and
    either a big gap or time-interleaved with the active readings, so a
    genuine step or spike is never cut off as floor).
    """
    n = len(logs)
    if n < 4:
        return None
    # Find the largest gap on the glitch-kept readings: a lone glitch-down
    # reading sitting between the floor cluster and the active level would
    # otherwise bridge the gap and hide the floor (the gap it leaves is
    # small, the real floor gap is large). The cut itself is still applied
    # to the full series below, so floor readings stay floor.
    keep = remove_glitches(logs)
    kept = [v for v, k in zip(logs, keep) if k]
    if len(kept) < 4:
        kept = list(logs)
    ordered = sorted(kept)
    best_gap = 0.0
    best_i = -1
    for i in range(len(ordered) - 1):
        gap = ordered[i + 1] - ordered[i]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0:
        return None
    cut = (ordered[best_i] + ordered[best_i + 1]) / 2.0
    low = [v for v in logs if v <= cut]
    high = [v for v in logs if v > cut]
    if len(high) < 3:
        return None
    # The floor is a real low cluster, not a lone outlier at the top: the
    # lowest half of the low side must be tight. A steep rise or a huge
    # glitch leaves a spread-out low side (its early readings climb), and a
    # single glitch-up reading leaves a one-reading high side.
    low_sorted = sorted(low)
    bottom_half = low_sorted[:max(1, len(low_sorted) // 2)]
    if bottom_half[-1] - bottom_half[0] > FLOOR_BOTTOM_SPREAD:
        return None
    med_low = median(low)
    med_high = median(high)
    if best_gap >= FLOOR_GAP_BIG and med_low <= med_high - math.log10(FLOOR_RATIO_BIG):
        return cut
    # The cautious tiers need the floor to recur: a genuine step or spike
    # is one contiguous block (the low side appears once or twice), while
    # floor readings come back again and again through the series. A lone
    # reading far from its own side's level is a glitch, not a recurrence:
    # it must neither split a block nor start a spurious run, so singleton
    # runs that sit far from their side's median are flipped before the
    # count. (A floor reading interleaved with active readings sits close
    # to the low median, so it still counts.)
    flags = [v <= cut for v in logs]
    eff = list(flags)
    for i in range(1, n - 1):
        if flags[i] != flags[i - 1] and flags[i] != flags[i + 1]:
            if flags[i] and abs(logs[i] - med_low) > 0.15:
                eff[i] = False
            elif not flags[i] and abs(logs[i] - med_high) > 0.15:
                eff[i] = True
    low_runs = 0
    prev_low = eff[0]
    if prev_low:
        low_runs = 1
    for is_low in eff[1:]:
        if is_low and not prev_low:
            low_runs += 1
        prev_low = is_low
    if low_runs < 3:
        return None
    if best_gap >= FLOOR_GAP_SMALL and med_low <= med_high - math.log10(FLOOR_RATIO_SMALL):
        return cut
    if best_gap >= FLOOR_GAP_TINY and med_low <= med_high - math.log10(FLOOR_RATIO_TINY):
        # A few stray readings between the floor cluster and the active level
        # can bridge the gap and shrink it below the cautious threshold; the
        # level ratio and the recurrence still betray the floor.
        return cut
    return None


def remove_glitches(logs):
    """Drop isolated readings that jump far from agreeing neighbours.

    Returns a boolean keep-list. A reading counts as a glitch when it sits
    further than GLITCH_DEVIATION from the median of its nearest neighbours
    while those neighbours agree with each other. Runs of deviating readings
    (transients, ramps, steps) are never glitches.
    """
    n = len(logs)
    keep = [True] * n
    for i in range(n):
        neigh = [logs[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
        if len(neigh) < 2:
            continue
        centre = median(neigh)
        if abs(logs[i] - centre) > GLITCH_DEVIATION and max(neigh) - min(neigh) < GLITCH_NEIGHBOUR_SPREAD:
            keep[i] = False
    return keep


def segment_sse(prefix, a, b, linear=False):
    """Residual sum of squares of log-values over indices [a, b).

    prefix holds running sums of y, y*y, u, u*u, u*y where u is time shifted
    by the first timestamp. linear=True fits a straight line against time;
    otherwise a constant level. Returns (sse, mean).
    """
    s1, s2, u1, u2, uy, cnt = prefix
    n = b - a
    if n <= 0:
        return 0.0, 0.0
    sy = s1[b] - s1[a]
    syy = s2[b] - s2[a]
    mean = sy / n
    sse_const = syy - sy * sy / n
    if sse_const < 0.0 and sse_const > -1e-9:
        sse_const = 0.0
    if not linear or n < 3:
        return sse_const, mean
    su = u1[b] - u1[a]
    suu = u2[b] - u2[a]
    suy = uy[b] - uy[a]
    denom = n * suu - su * su
    if denom <= 1e-12:
        return sse_const, mean
    numer = n * suy - su * sy
    sse_lin = sse_const - numer * numer / (n * denom)
    if sse_lin < 0.0 and sse_lin > -1e-9:
        sse_lin = 0.0
    return sse_lin, mean


def segment_sse_cont(prefix, a, b, level, u_kink):
    """Residual sum of squares over [a, b) of a line pinned to `level` at
    time-offset u_kink (the kink point). The slope is free; only the level
    at the kink is fixed. Closed form from the same prefix sums, so the
    scan over kink positions stays linear."""
    s1, s2, u1, u2, uy, cnt = prefix
    n = b - a
    if n < 2:
        return 0.0
    sy = s1[b] - s1[a]
    syy = s2[b] - s2[a]
    su = u1[b] - u1[a]
    suu = u2[b] - u2[a]
    suy = uy[b] - uy[a]
    sxx = suu - 2.0 * u_kink * su + n * u_kink * u_kink
    sxyr = suy - u_kink * sy - level * su + n * level * u_kink
    syy_r = syy - 2.0 * level * sy + n * level * level
    if sxx <= 1e-12:
        return max(0.0, syy_r)
    sse = syy_r - sxyr * sxyr / sxx
    if sse < 0.0 and sse > -1e-9:
        sse = 0.0
    return max(0.0, sse)


def build_prefix(ts, ys):
    """Running sums of y, y*y, u, u*u, u*y with u = t - t0."""
    n = len(ys)
    s1 = [0.0] * (n + 1)
    s2 = [0.0] * (n + 1)
    u1 = [0.0] * (n + 1)
    u2 = [0.0] * (n + 1)
    uy = [0.0] * (n + 1)
    t0 = ts[0]
    for i in range(n):
        y = ys[i]
        u = ts[i] - t0
        s1[i + 1] = s1[i] + y
        s2[i + 1] = s2[i] + y * y
        u1[i + 1] = u1[i] + u
        u2[i + 1] = u2[i] + u * u
        uy[i + 1] = uy[i] + u * y
    return (s1, s2, u1, u2, uy, n)


def noise_scale(ys):
    """Robust noise scale from successive differences of the log-values."""
    if len(ys) < 3:
        return 0.02
    diffs = sorted(abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1))
    # Lower quartile of the absolute steps: cycle jumps inflate the median,
    # the quiet steps show the true noise.
    q = diffs[len(diffs) // 4]
    scale = q / 0.6745 / math.sqrt(2.0)
    if scale < 0.02:
        scale = 0.02
    if scale > 0.30:
        scale = 0.30
    return scale


def classify(ts, vs):
    """Return (label, onset_time or None) for one series."""
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    logs = []
    for v in vs:
        if v <= 0.0:
            logs.append(math.log10(1e-12))
        else:
            logs.append(math.log10(v))

    # --- floor split -------------------------------------------------------
    cut = split_floor(logs)
    if cut is None:
        active_idx = list(range(n))
    else:
        active_idx = [i for i in range(n) if logs[i] > cut]
    at = [ts[i] for i in active_idx]          # active times (glitches kept)
    alogs = [logs[i] for i in active_idx]     # active log-values

    # --- rules A and B -----------------------------------------------------
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # --- glitch removal (values only) --------------------------------------
    keep = remove_glitches(alogs)
    ct = [at[i] for i in range(len(at)) if keep[i]]
    cy = [alogs[i] for i in range(len(at)) if keep[i]]
    m = len(cy)
    if m < 15:
        return "insufficient_data", None
    if ct[-1] - ct[0] < 14.0:
        return "insufficient_data", None

    # --- baseline and noise ------------------------------------------------
    k_base = min(10, max(6, m // 8))
    baseline = median(cy[:k_base])
    noise = noise_scale(cy)

    # --- change scan: two-level model, kink model, local jump --------------
    # The two-level model locates steps (its split is driven by the level
    # shift); the kink model (constant before, line after) locates rises and
    # ramps. Either may fire. The onset is then refined by the first
    # statistically significant sustained jump between the two coarse splits.
    prefix = build_prefix(ct, cy)
    base_sse, _ = segment_sse(prefix, 0, m)
    best_flat = None
    best_flat_sse = None
    best_flat_shift = 0.0
    best_kink = None
    best_kink_sse = None
    best_kink_shift = 0.0
    best_cont = None
    best_cont_sse = None
    for j in range(6, m - 6):
        if ct[j - 1] - ct[0] < 10.0:
            continue
        if ct[-1] - ct[j] < 14.0:
            continue
        sse_pre, mean_pre = segment_sse(prefix, 0, j)
        sse_post_flat, mean_post = segment_sse(prefix, j, m)
        total_flat = sse_pre + sse_post_flat
        if best_flat_sse is None or total_flat < best_flat_sse:
            best_flat_sse = total_flat
            best_flat = j
            best_flat_shift = mean_post - mean_pre
        sse_post_lin, _ = segment_sse(prefix, j, m, linear=True)
        total_kink = sse_pre + sse_post_lin
        if best_kink_sse is None or total_kink < best_kink_sse:
            best_kink_sse = total_kink
            best_kink = j
            best_kink_shift = mean_post - mean_pre
        # Continuity kink: the post-onset line is pinned to the pre-onset
        # level at the kink, so it cannot absorb the flat pre-segment into
        # a long ramp the way a free line can. It locates gradual rises
        # far better than the free kink; steps and spikes do not use it.
        sse_post_cont = segment_sse_cont(prefix, j, m, mean_pre, ct[j] - ct[0])
        total_cont = sse_pre + sse_post_cont
        if best_cont_sse is None or total_cont < best_cont_sse:
            best_cont_sse = total_cont
            best_cont = j

    def f_stat(best_sse):
        if base_sse <= 0.0 or best_sse is None:
            return 0.0
        dof = m - 4
        if dof <= 0 or best_sse <= 0.0:
            return 0.0
        return ((base_sse - best_sse) / 2.0) / (best_sse / dof)

    flat_ok = (
        best_flat is not None
        and best_flat_shift > MIN_SHIFT
        and f_stat(best_flat_sse) > MIN_F
    )
    kink_ok = (
        best_kink is not None
        and best_kink_shift > MIN_SHIFT
        and f_stat(best_kink_sse) > MIN_F
    )

    # Local 5-vs-5 jump score, for short spikes the level models dilute.
    # A cycle repeats its jumps at every block boundary, a spike jumps once:
    # collect every candidate jump, and reject the local detection when
    # similar jumps recur elsewhere in the series.
    best_local = None
    best_local_shift = 0.0
    best_local_score = 0.0
    local_candidates = []
    w = LOCAL_WINDOW
    for j in range(6, m - 6):
        if ct[j - 1] - ct[0] < 10.0:
            continue
        if ct[-1] - ct[j] < 14.0:
            continue
        lo = j - w if j - w >= 0 else 0
        hi = j + w if j + w <= m else m
        if j - lo < 3 or hi - j < 3:
            continue
        mean_pre = sum(cy[lo:j]) / (j - lo)
        mean_post = sum(cy[j:hi]) / (hi - j)
        shift = mean_post - mean_pre
        se = noise * math.sqrt(1.0 / (j - lo) + 1.0 / (hi - j))
        score = shift / se if se > 0 else 0.0
        if shift > MIN_LOCAL_SHIFT and score > MIN_LOCAL_SCORE:
            local_candidates.append(j)
        if score > best_local_score:
            best_local_score = score
            best_local = j
            best_local_shift = shift
    local_ok = (
        best_local is not None
        and best_local_shift > MIN_LOCAL_SHIFT
        and best_local_score > MIN_LOCAL_SCORE
        and sum(1 for j in local_candidates if abs(j - best_local) >= 5) < 2
    )

    coarse = None
    if flat_ok:
        coarse = best_flat
    elif kink_ok:
        coarse = best_kink
    elif local_ok:
        coarse = best_local

    onset_idx = None
    if coarse is not None:
        onset_idx = refine_onset(ct, cy, coarse, best_kink, noise)
        if onset_idx is None:
            onset_idx = coarse

    if onset_idx is not None:
        label = None
        # A rise's onset is best located by the continuity kink (see the
        # scan above): try it first, and take it when the shape at its
        # split is a rise. A step or spike never reads as a rise there,
        # so this cannot hijack those shapes. The pinned line can still
        # start early on noise, so walk it forward with the slope
        # refinement: it lands where the climb actually shows, and leaves
        # a slow rise at the kink split when no slope shows yet. And the
        # pinned line must explain the series about as well as two levels:
        # a transient early in the series plus a step later can read as a
        # "rise" at the transient, but there the two-level model fits far
        # better, so the kink is not a rise at all.
        if (best_cont is not None and best_cont_sse is not None
                and best_flat_sse is not None
                and best_cont_sse <= best_flat_sse * 1.2):
            shape_cont = classify_shape(ct, cy, best_cont, baseline)
            if shape_cont == "sustained_rise":
                cand = refine_rise_onset(ct, cy, best_cont, noise)
                if cand is not None:
                    shape_cand = classify_shape(ct, cy, cand, baseline)
                    if shape_cand is not None:
                        onset_idx = cand
                        label = shape_cand
                if label is None:
                    onset_idx = best_cont
                    label = "sustained_rise"
        if label is None:
            label = classify_shape(ct, cy, onset_idx, baseline)
            if label == "sustained_rise":
                refined = refine_rise_onset(ct, cy, onset_idx, noise)
                if refined is not None and refined != onset_idx:
                    relabel = classify_shape(ct, cy, refined, baseline)
                    if relabel is not None:
                        onset_idx = refined
                        label = relabel
            elif label == "step_stable" and best_cont is not None and best_cont < onset_idx:
                # A ramped step: the level-jump search lands at the ramp's
                # end (where the jump is clear), while the continuity kink
                # sits at the ramp's first elevated reading. If the readings
                # between the kink and the jump onset are already elevated
                # above the pre level, the change starts at the kink.
                pre_c = median(cy[:best_cont])
                between = cy[best_cont:onset_idx]
                if between and median(between) - pre_c > 0.03:
                    shape_c = classify_shape(ct, cy, best_cont, baseline)
                    if shape_c == "step_stable":
                        onset_idx = best_cont
                        label = "step_stable"
        if label is not None:
            onset = (ct[onset_idx - 1] + ct[onset_idx]) / 2.0
            if onset < ct[0]:
                onset = ct[0]
            if onset > ct[-1]:
                onset = ct[-1]
            return label, round(onset, 4)

    # --- rule C: a clear departure only at the very end --------------------
    label_c = check_rule_c(at, ct, cy, baseline)
    if label_c is not None:
        return label_c, None
    return "no_change", None


def refine_onset(ct, cy, coarse, kink_j, noise):
    """First statistically significant sustained jump near the coarse splits.

    The coarse splits can land early (a kink line absorbs the flat stretch
    before a gradual rise) or mid-ramp, so scan from the earlier of the two
    coarse splits to just past the later one for the first index where the
    level genuinely steps up: the median of the next 10 readings clears the
    median of the previous 10 by more than both an absolute floor and several
    noise units, and the mean of the next 5 clears the previous 5 as well.
    Cycles fail the noise test (their blocks are not far enough above the
    noise) and a lone noisy reading fails the median test. Returns None when
    no such jump exists (caller falls back to the coarse split).
    """
    m = len(cy)
    lo = coarse
    if kink_j is not None:
        lo = min(lo, kink_j)
    start = max(6, lo)
    hi = coarse
    if kink_j is not None:
        hi = max(hi, kink_j)
    end = min(m - 7, hi + 5)
    if end < start:
        return None
    se10 = noise * math.sqrt(2.0 / 10.0) * 1.25
    thresh10 = max(0.05, 3.5 * se10)
    for j in range(start, end + 1):
        if j - 10 < 0 or j + 10 > m:
            continue
        if ct[j - 1] - ct[0] < 10.0:
            continue
        if ct[-1] - ct[j] < 14.0:
            continue
        jump10 = median(cy[j:j + 10]) - median(cy[j - 10:j])
        if jump10 <= thresh10:
            continue
        jump5 = sum(cy[j:j + 5]) / 5.0 - sum(cy[j - 5:j]) / 5.0
        if jump5 <= 0.05:
            continue
        # The jump must hold past the next cycle block: a daily/weekly
        # cycle steps up by ~0.1 dex and steps back down a block later, so
        # a jump whose level is gone 10 readings on is a cycle, not a
        # change. (A short spike fails this too and falls back to its
        # coarse split, which is where its onset belongs.)
        if j + 20 <= m:
            sustained = median(cy[j + 10:j + 20]) - median(cy[j - 10:j])
            if sustained <= thresh10:
                continue
        return j
    return None


def refine_rise_onset(ct, cy, start_idx, noise):
    """For a sustained rise, move the onset to where the slope turns positive.

    A level jump alone cannot tell a rise from a cycle block: the pre-rise
    series can step between operating levels that sit as far apart as the
    rise's first readings. What sets the rise apart is that the level keeps
    climbing right after the onset, so scan forward from the level-jump
    onset for the first index where the median of the following 5 readings
    clears the median of the 5 readings at the index by a clear margin (and
    the 10-vs-10 level jump still holds). Returns None when no such index
    exists (caller keeps the level-jump onset).
    """
    m = len(cy)
    se_slope = noise * 1.25 * math.sqrt(2.0 / 5.0)
    thresh_slope = max(0.07, 3.5 * se_slope)
    se10 = noise * math.sqrt(2.0 / 10.0) * 1.25
    thresh10 = max(0.05, 3.5 * se10)
    # Only a short walk: the caller starts from a kink split that is already
    # close, so a slope that only shows 25 readings on is a later, steeper
    # stretch of the rise, not its onset.
    end = min(m - 10, start_idx + 10)
    for j in range(start_idx, end + 1):
        if ct[j - 1] - ct[0] < 10.0:
            continue
        if ct[-1] - ct[j] < 14.0:
            continue
        if j - 10 < 0 or j + 10 > m:
            continue
        jump10 = median(cy[j:j + 10]) - median(cy[j - 10:j])
        if jump10 <= thresh10:
            continue
        slope5 = median(cy[j + 5:j + 10]) - median(cy[j:j + 5])
        if slope5 <= thresh_slope:
            continue
        return j
    return None


def classify_shape(ct, cy, j, baseline):
    """Shape of a confirmed change at onset index j, or None if it is really
    a transient: no sustained elevation in the early or late post levels."""
    m = len(cy)
    pre = median(cy[:j])
    # The early window must actually be early: if a long inactive stretch
    # sits inside it (the window straddles a data gap), the window would
    # measure a much later level and the shape would be meaningless at this
    # split. Ordinary sampling gaps are fine; only a gap far longer than
    # the series' own spacing straddles. The bound scales with the
    # series' spacing, so sparse series are not punished.
    if m > 1:
        gaps = sorted(ct[i + 1] - ct[i] for i in range(m - 1))
        med_gap = gaps[len(gaps) // 2]
    else:
        med_gap = 1.0
    early_gap_bound = max(25.0, 10.0 * med_gap)
    win_end = min(m - 1, j + EARLY_SKIP + EARLY_WINDOW)
    for i in range(j, win_end):
        if ct[i + 1] - ct[i] > early_gap_bound:
            return None
    early_vals = cy[j + EARLY_SKIP:j + EARLY_SKIP + EARLY_WINDOW]
    if len(early_vals) < 3:
        early_vals = cy[j:min(m, j + EARLY_WINDOW)]
    if len(early_vals) < 3:
        return None
    early = median(early_vals)
    # The peak window (no skip) catches a short spike's elevation before it
    # recovers; the skipped early window is for the rise/step shape, where a
    # ramp or overshoot right at the onset would mislead.
    peak_vals = cy[j:min(m, j + 7)]
    peak = median(peak_vals) if len(peak_vals) >= 3 else early
    # The late level averages the last third of the post-onset readings (at
    # least 7), so a daily/weekly cycle phase at the very end cannot flip
    # the shape: a full cycle averages out, a real level change does not.
    late_span = max(LATE_WINDOW, (m - j) // 3)
    late_vals = cy[max(j, m - late_span):]
    if len(late_vals) < 3:
        late_vals = cy[j:]
    late = median(late_vals)
    elev_early = early - pre
    elev_late = late - pre
    elev_peak = peak - pre
    if elev_early < 0.03 and elev_late < 0.03 and elev_peak < 0.03:
        return None  # no sustained elevation: a transient, not a change
    # Spike: most of the peak elevation is gone by the end.
    if elev_peak > 0.05:
        recovered = (peak - late) / elev_peak
        if recovered > SPIKE_RECOVERED:
            # A spike must be a real multi-reading, multi-day elevation.
            # Count elevated readings in the window after onset (a dip or
            # two inside the spike does not end it).
            thresh = pre + 0.5 * elev_peak
            window = cy[j:min(m, j + 15)]
            count = sum(1 for v in window if v > thresh)
            span = 0.0
            last = -1
            for k in range(j, min(m, j + 15)):
                if cy[k] > thresh:
                    last = k
            if last >= 0:
                span = ct[last] - ct[j]
            if count >= SPIKE_MIN_READINGS and span >= SPIKE_MIN_SPAN:
                return "spike_recovery"
            # Not a spike after all: if the late level is still clearly
            # above the pre level it is a step (with a long overshoot);
            # if it came back down it was a transient.
            if elev_late > 0.05:
                return "step_stable"
            return None
    # Rise: the late level sits clearly above the early level. The climb
    # must clear both a fraction of the early elevation and an absolute
    # floor: a step's early and late windows can differ by a daily/weekly
    # cycle phase (~0.07 dex), so a climb smaller than that is a step, not
    # a rise. A ramped step also has late above early (the ramp finishes
    # after the early window), but only by the ramp's tail -- under the
    # floor -- so it stays a step.
    if elev_early > 0.05 and (late - early) > max(RISE_FRACTION * elev_early, RISE_MIN_CLIMB):
        return "sustained_rise"
    # Otherwise the level moved up and stayed up. A step needs the elevation
    # to start at the onset: an elevation that only shows up at the very end
    # (a tail) is not a step, so it falls through to rule C / no_change.
    # And the new level must be new: if a sustained 5-reading window before
    # the onset already sits at the early level (within a tight tolerance),
    # this is a cycle block revisiting an old level, not a step. A restart
    # transient is only 3 readings, so no 5-window median reaches its
    # level, and a small step is still told apart from a cycle block whose
    # level sits a few hundredths below it.
    if elev_early > 0.03:
        seen = False
        # Windows in the first 10 readings do not count: a restart
        # transient sits there and decays over ~5 readings, so its window
        # median can reach a later step's level. A cycle block repeats
        # later in the series, so it is still caught.
        for s in range(10, max(10, j - 4)):
            if abs(median(cy[s:s + 5]) - early) <= 0.03:
                seen = True
                break
        if not seen:
            return "step_stable"
    return None


def check_rule_c(at, ct, cy, baseline):
    """Rule C: a clear upward departure only at the very end, 2-5 elevated
    active readings, under 7 days from the midpoint. Returns
    'insufficient_data' when it fires, else None."""
    m = len(cy)
    # Try tail lengths from 2 to 5; the longest clear tail wins.
    for k in range(RULE_C_MAX_TAIL, RULE_C_MIN_TAIL - 1, -1):
        if m - k < 6:
            continue
        tail = cy[m - k:]
        tail_med = median(tail)
        pre_med = median(cy[:m - k])
        if tail_med - pre_med < RULE_C_MIN_SHIFT:
            continue
        # The tail must hold its elevation, not decay back (a restart
        # transient decays; a departure holds).
        if tail[-1] < tail[0] - 0.10:
            continue
        # A return to an earlier high regime is not a new departure. Only
        # windows that end before the tail starts count: a window overlapping
        # the tail would "see" the tail itself.
        seen_before = False
        for s in range(0, m - 2 * k):
            window = cy[s:s + k]
            if len(window) == k and median(window) > tail_med - 0.05:
                seen_before = True
                break
        if seen_before:
            continue
        # Times use the full active list (glitches included).
        first_tail_time = ct[m - k]
        pos = None
        for idx in range(len(at)):
            if at[idx] == first_tail_time:
                pos = idx
                break
        if pos is None or pos == 0:
            continue
        last_pre_time = at[pos - 1]
        midpoint = (last_pre_time + first_tail_time) / 2.0
        if at[-1] - midpoint < RULE_C_MAX_DAYS:
            return "insufficient_data"
    return None


def process_file(in_path, out_path):
    """Classify one .in file and write its .out file."""
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    # Clear only the contents of the output directory (the .out files this
    # program is about to replace). The directory itself is never removed.
    try:
        for name in os.listdir(output_dir):
            if name.endswith(".out"):
                try:
                    os.remove(os.path.join(output_dir, name))
                except OSError:
                    pass
    except OSError:
        pass
    try:
        names = sorted(os.listdir(input_dir))
    except OSError as exc:
        print("cannot list input dir: %s" % exc, file=sys.stderr)
        return 1
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, name[:-3] + ".out")
        try:
            process_file(in_path, out_path)
        except Exception as exc:  # never lose the whole run over one case
            print("error on %s: %s" % (name, exc), file=sys.stderr)
            try:
                with open(out_path, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps({"label": "insufficient_data", "onset_time": None}) + "\n")
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
