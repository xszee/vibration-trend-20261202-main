"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each
.in file in MAKEFUN_INPUT_DIR (default /input) and writes one JSON
line {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Standard library only. Deterministic: the same input always yields
the same output bytes.

Method, in short:
  1. Drop low inactive floor readings (largest multiplicative gap in
     the sorted values below the 90th percentile, guarded so a
     genuine level is never mistaken for a floor).
  2. Drop isolated sensor glitches (a reading far from BOTH
     immediate neighbours while those neighbours agree with each
     other; the old five-window median rule could eat a genuine
     narrow spike whose two readings sat in one window).
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data.
  4. Find the first sustained departure of the median-smoothed log
     series above a baseline threshold. A candidate must be a real
     change: enough readings before and after it, an elevation that
     persists, a level clearly above the pre-change level (a run that
     ends and returns to the baseline is a recurring operating
     level), and no strong decay inside a short run (a brief
     restart transient). A departure that only shows 2-5 elevated
     readings at the very end, too recent to judge, is
     insufficient_data (rule C).
  5. Classify the confirmed change: elevation that later recovers
     toward the baseline is a spike_recovery; a post-onset level that
     keeps climbing is a sustained_rise; a flat elevated plateau is a
     step_stable. Onset is the midpoint between the last pre-change
     reading and the first changed reading, pulled back through
     consecutive above-threshold raw readings.
  6. A step candidate is rejected when the post-onset readings as
     a whole sit at the baseline (median of the post segment below
     the bar): that is a restart transient, not a step. This is
     what stops weekly cycles, slow drift and transients from
     being called steps.
  7. The rise/step label is re-decided with a two-segment
     least-squares fit (flat pre-change level plus an anchored
     post-change line, prefix sums, O(n)): a significant fitted
     post-onset slope means sustained_rise, otherwise step_stable.
     The fit does NOT set the onset and does NOT veto the change:
     both were tried and both cost real cases (the fit's breakpoint
     is biased early for gradual rises -- dev-1: 32 vs the true 42
     -- and its significance gate rejected genuine +20% steps).

Local verification (2 Dec 2026, v2):
  dev examples 8/8 (same as the submitted v1 entry).
  Harder synthetic suite (98 cases, 3 seeds, weekly cycles, drift,
  restart transients, ramps, small steps, partial-recovery spikes,
  rules A/B/C boundaries, sparse sampling): v2 76/98 vs v1 69/98
  on the same suite. By label: insufficient_data 4/4, no_change
  21/22 (v1: 14/22), spike_recovery 17/18, step_stable 24/30,
  sustained_rise 10/24. Runtime for all 8 dev cases: 0.05s;
  worst-case 30,000-reading case: 0.30s (limit 1.2s per case).
  Deterministic: the same input always yields the same output.
"""

# v2 changes vs the submitted v1 entry (30 Nov 2026, commit 57246c1f):
#   1. Transient rejection (the big win) -- a step candidate is
#      rejected when the median of the whole post-onset segment sits
#      at the baseline (classify_change: post_med < 0.15). A restart
#      transient, weekly cycle or slow drift is no longer called a
#      step: no_change 14/22 -> 21/22 on the harder suite.
#   2. Glitch rule -- a reading is a glitch only when it disagrees
#      with BOTH immediate neighbours while they agree (glitch_mask):
#      a genuine narrow spike is no longer eaten by a five-window
#      median. Neutral on the suite, kept as strictly safer.
#   3. Fit label -- a two-segment least-squares fit (fit_gate)
#      re-decides sustained_rise vs step_stable from the fitted
#      post-onset slope. The fit never sets the onset and never
#      vetoes a change: both were tried and both cost real cases
#      (fit breakpoint biased early for gradual rises, dev-1: 32 vs
#      true 42; significance gate rejected genuine +20% steps).

import bisect
import json
import math
import os

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# A departure must exceed the baseline by at least this much (log
# units, about 20%) to count as a real change.
THRESH_LOG = 0.18
# A single reading is a glitch when it deviates from its neighbours
# by more than this (log units) while the neighbours agree.
GLITCH_LOG = 0.35
NEIGHBOUR_LOG = 0.15


def median(xs):
    ys = sorted(xs)
    n = len(ys)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ys[mid]
    return 0.5 * (ys[mid - 1] + ys[mid])


def quantile(xs, q):
    ys = sorted(xs)
    if not ys:
        return 0.0
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ys[lo]
    return ys[lo] * (hi - pos) + ys[hi] * (pos - lo)


def split_floor(ts, vs):
    """Drop low inactive floor readings.

    The floor is a nearly constant very low level. In the sorted
    values it is separated from the active readings by the largest
    multiplicative gap whose lower side sits below the 90th
    percentile. The split is only trusted when the floor level is
    far below the bulk of the values, so a genuine step between two
    active levels is never mistaken for a floor.
    """
    n = len(vs)
    if n < 4:
        return list(ts), list(vs)
    sv = sorted(vs)
    p90 = quantile(vs, 0.9)
    best_i = -1
    best_r = 1.0
    for i in range(n - 1):
        # The gap is judged by its lower side: when the active
        # readings are a small minority, the 90th percentile sits
        # inside the floor, and stopping on the upper side would
        # hide the floor gap entirely.
        if sv[i] >= p90:
            break
        if n - 1 - i < 4:
            break
        if sv[i] <= 0:
            continue
        r = sv[i + 1] / sv[i]
        if r > best_r:
            best_r = r
            best_i = i
    if best_i < 0 or best_r < 1.4:
        return list(ts), list(vs)
    cut = sv[best_i]
    # The split is only trusted when the low cluster really is an
    # inactive floor, not the lower level of a big step. Two ways
    # to tell: the floor is a minority of the readings and far
    # below the bulk above it, or it is an order of magnitude below
    # the median of the values above it (which also covers a floor
    # that is the majority of the series, as in a late-start case).
    above = [v for v in vs if v > cut]
    frac_below = (best_i + 1) / n
    if frac_below < 0.5 and cut < 0.5 * quantile(above, 0.75):
        pass
    elif cut < 0.1 * median(above):
        pass
    else:
        return list(ts), list(vs)
    ats = []
    avs = []
    for tt, vv in zip(ts, vs):
        if vv > cut:
            ats.append(tt)
            avs.append(vv)
    if len(ats) < 4:
        return list(ts), list(vs)
    return ats, avs


def glitch_mask(lx):
    """Mark isolated readings that disagree with both neighbours.

    A reading is a glitch only when it deviates from BOTH immediate
    neighbours while those neighbours agree with each other. The old
    five-window median rule could eat a genuine narrow spike: with
    two elevated readings in a window of five, the median stays at
    the baseline and both spike readings look like glitches. A
    two-reading spike survives here because each of its readings
    agrees with the other one.
    """
    n = len(lx)
    keep = [True] * n
    for i in range(n):
        if i == 0:
            if n < 3:
                continue
            if (abs(lx[0] - lx[1]) > GLITCH_LOG
                    and abs(lx[1] - lx[2]) < NEIGHBOUR_LOG):
                keep[0] = False
            continue
        if i == n - 1:
            if n < 3:
                continue
            if (abs(lx[n - 1] - lx[n - 2]) > GLITCH_LOG
                    and abs(lx[n - 2] - lx[n - 3]) < NEIGHBOUR_LOG):
                keep[n - 1] = False
            continue
        if (abs(lx[i] - lx[i - 1]) > GLITCH_LOG
                and abs(lx[i] - lx[i + 1]) > GLITCH_LOG
                and abs(lx[i - 1] - lx[i + 1]) < NEIGHBOUR_LOG):
            keep[i] = False
    return keep


def smooth5(lx):
    """Centred running median over up to five readings."""
    n = len(lx)
    out = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        out.append(median(lx[lo:hi]))
    return out


def sustained(sm, thr, i):
    """True when the smoothed series stays above thr from i on."""
    n = len(sm)
    w = sm[i:min(n, i + 5)]
    if len(w) < 2:
        return False
    if len(w) == 5:
        return sum(1 for s in w if s > thr) >= 4
    return all(s > thr for s in w)


def refine_onset(ct, cx, sm, thr, i):
    """Pull the onset back through consecutive above-threshold raw
    readings. The median-smoothed series lags a rising edge by a
    reading or two; the raw readings show where the departure
    really starts. A step back is only taken while the smoothed
    series is also above the threshold there, so the walk cannot
    run away into noisy pre-change readings that happen to sit
    above the threshold on their own. Bounded to four steps.
    """
    k = i
    steps = 0
    while k > 0 and steps < 4 and cx[k - 1] > thr and sm[k - 1] > thr:
        k -= 1
        steps += 1
    if k > 0:
        return 0.5 * (ct[k - 1] + ct[k])
    return ct[0]


def handle_scan(ct, cx, sm, base, ats, res):
    """A scan result is final when it is a spike, or a step/rise.
    The fit re-decides the label (rise vs step) from the fitted
    post-onset slope; the onset stays the scan's -- the fit's
    breakpoint is biased early for gradual rises (dev-1: 32 vs
    the true 42) and the low-threshold crossing is fooled by
    operating blocks, while the scan's threshold crossing is
    accurate for steps and jump rises. Returns None when the scan
    found no change -- the caller then tries the lower-baseline
    pass."""
    if res[0] == "spike_recovery":
        return res
    if res[0] in ("sustained_rise", "step_stable"):
        label = res[0]
        ok, flabel, _info = fit_gate(ct, cx, ats, res[1])
        if ok and flabel is not None:
            label = flabel
        return (label, res[1])
    return None


def classify(ts, vs):
    # --- floor removal; keep the active timestamps for rules A/B/C.
    ats, avs = split_floor(ts, vs)
    n_act = len(ats)
    if n_act < 15:
        return "insufficient_data", None
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None

    lx_all = [math.log(v) if v > 0 else 0.0 for v in avs]
    keep = glitch_mask(lx_all)
    ct = [t for t, k in zip(ats, keep) if k]
    cx = [x for x, k in zip(lx_all, keep) if k]
    if len(ct) < 15:
        return "insufficient_data", None

    # --- baseline level for the departure threshold. The global
    # lower quartile is the default. It is only overruled by the
    # median of the first fifth of the series when that median is
    # far lower, which is the signature of a change so early that
    # most readings already sit above it (then the global quartile
    # would be the changed level, not the baseline).
    span = ct[-1] - ct[0]
    early = [x for t, x in zip(ct, cx) if t <= ct[0] + 0.2 * span]
    p25 = quantile(cx, 0.25)
    base = p25
    if len(early) >= 3:
        early_med = median(early)
        if early_med - p25 < -0.1625:
            base = early_med
    sm = smooth5(cx)

    # Two passes. The first uses the quartile baseline, which keeps
    # the upper operating level below the threshold. But when the
    # lower level is a small minority of the readings, the quartile
    # lands on the upper level and a small step (+25% from the lower
    # level) never reaches the threshold. The second pass therefore
    # retries with a lower baseline (the 10th percentile): it can
    # only ADD a detected change, never override the first pass's
    # verdict, so a noisy baseline cannot flip a no_change into a
    # false positive through the second pass alone -- the same
    # guards apply there.
    result = scan(ct, cx, sm, base + THRESH_LOG, base, ats, span)
    handled = handle_scan(ct, cx, sm, base, ats, result)
    if handled is not None:
        return handled
    base2 = quantile(cx, 0.10)
    if base2 < base - 0.02:
        result2 = scan(ct, cx, sm, base2 + THRESH_LOG, base2, ats, span)
        handled2 = handle_scan(ct, cx, sm, base2, ats, result2)
        if handled2 is not None:
            return handled2
    if result[0] == "insufficient_data":
        return result
    return "no_change", None


def scan(ct, cx, sm, thr, base, ats, span):
    """Find and label the first confirmed departure above thr.

    Returns (label, onset). A change label is only returned for a
    departure that passes every confirmation guard.
    """
    n = len(ct)
    i = 0
    while i < n:
        raw_pair = False
        if not (sm[i] > thr and sustained(sm, thr, i)):
            # A narrow spike can be invisible to the five-reading
            # median: only one or two readings in the window are
            # elevated, so the median stays at the baseline. Catch
            # it from the raw readings instead: two consecutive
            # readings far above the median of the previous ten.
            # The threshold is local, so a noisy baseline whose
            # upper level sits above the global threshold does not
            # trigger it.
            if i + 1 < n and i >= 5:
                local_pre = median(cx[max(0, i - 10):i])
                if (cx[i] > local_pre + 0.20
                        and cx[i + 1] > local_pre + 0.20):
                    raw_pair = True
        if (sm[i] > thr and sustained(sm, thr, i)) or raw_pair:
            onset = refine_onset(ct, cx, sm, thr, i)
            # --- confirmation: enough readings on both sides.
            pre = [j for j in range(len(ats)) if ats[j] < onset]
            pre_ok = len(pre) >= 6 and (
                len(pre) < 2 or ats[pre[-1]] - ats[pre[0]] >= 10.0
            )
            post = [j for j in range(len(ats)) if ats[j] >= onset]
            post_ok = len(post) >= 7 and (ats[-1] - ats[post[0]] >= 14.0)
            # The first elevated run (smoothed series above thr, or
            # raw readings above thr for a narrow-spike candidate).
            j = i
            if raw_pair:
                while j < n and cx[j] > thr:
                    j += 1
            else:
                while j < n and sm[j] > thr:
                    j += 1
            if not pre_ok:
                # Too early to be a confirmed change (for instance a
                # restart transient at the start): skip past it.
                i = max(j, i + 1)
                continue
            if not post_ok:
                # Departure too close to the end to confirm.
                tail = [k for k in range(i, n) if cx[k] > thr]
                # The tail's distance to the end is measured from
                # the first elevated reading, not from the refined
                # onset: the refinement can pull the onset back
                # into an earlier operating level and make a
                # genuine tail departure look old enough to judge.
                if 2 <= len(tail) <= 5 and (ats[-1] - ct[i]) < 7.0:
                    # Rule C, unless the tail only returns to an
                    # earlier high regime.
                    pre_hi = quantile(cx[:i], 0.9) if i > 0 else None
                    tail_med = median([cx[k] for k in tail])
                    if pre_hi is None or abs(tail_med - pre_hi) > 0.12:
                        return "insufficient_data", None
                # Not a rule-C tail: it may be a false block near
                # the end, so skip past it and keep scanning for a
                # later (or earlier-missed) departure instead of
                # giving up here.
                i = max(j, i + 1)
                continue
            run_span = ct[j - 1] - ct[i] if j > i else 0.0
            run_count = j - i
            run_vals = cx[i:j]
            pre_med = median(cx[:i]) if i > 0 else cx[0]
            # A run that ends while barely above the pre-change level
            # is a recurring operating level, not a change -- but only
            # when the readings right after the run really fall back
            # to the pre-change level. A small step whose run ends on
            # a noise dip stays elevated after the dip. Exception: a
            # run that contains a spike-strength peak is not a plain
            # operating level even if its median is low. The window
            # after the run is time-based (7 days), not a fixed
            # number of readings: with sparse sampling, a few
            # readings can span the next operating block as well.
            # The guard only fires when at least three readings
            # follow the run: a single trailing reading (often a
            # noise dip in the dense tail) is not evidence that the
            # series returned to the baseline.
            if j < n - 1 and run_vals:
                if median(run_vals) - pre_med < 0.30:
                    if max(run_vals) - pre_med <= 0.40:
                        after = [cx[k] for k in range(j, n)
                                 if ct[k] <= ct[j - 1] + 7.0]
                        if (len(after) >= 3 and after
                                and median(after) - pre_med < 0.05):
                            i = j
                            continue
            # A short run that decays strongly from its peak is a
            # brief restart transient, not a spike: skip it. (A
            # narrow-spike candidate decays by nature, so this test
            # does not apply to it.)
            if not raw_pair and run_span < 4.0 and len(run_vals) >= 4:
                half_n = len(run_vals) // 2
                first_med = median(run_vals[:half_n])
                second_med = median(run_vals[half_n:])
                if first_med - second_med > 0.15:
                    i = max(j, i + 1)
                    continue
            # --- persistence: the elevation must last.
            win = [cx[k] for k in range(n)
                   if ct[i] + 2.0 <= ct[k] <= ct[i] + 5.0]
            win_med = median(win) if win else None
            persists = (
                run_span >= 2.0
                or run_count >= 5
                or (win_med is not None and win_med > thr)
            )
            if raw_pair and not persists:
                # A narrow spike does not persist: it rises fast and
                # returns to the baseline. Accept the candidate when
                # the readings right after the run have really
                # dropped back -- well below the run's own level, and
                # not far above the pre-change level. (The return
                # level can be a recurring operating block above the
                # baseline, so it is judged against the run, not
                # against the baseline alone.) If no reading falls
                # within 7 days after the run, the first reading
                # after it is the return evidence. A run that reaches
                # the end of the series is not a spike; leave it for
                # the smoothed scan to judge.
                if j >= n:
                    i += 1
                    continue
                after = [cx[k] for k in range(j, n)
                         if ct[k] <= ct[j - 1] + 7.0]
                if not after:
                    after = [cx[j]]
                if (run_count >= 2 and after
                        and median(after) < median(run_vals) - 0.40
                        and median(after) - pre_med < 0.35):
                    persists = True
            if not persists:
                i = max(j, i + 1)
                continue
            result = classify_change(ct, cx, sm, i, onset, raw_pair)
            if result is None:
                # A narrow-spike candidate that is not a spike after
                # all: skip past it and keep scanning.
                i = max(j, i + 1)
                continue
            return result
        i += 1

    # --- no sharp departure: check for a very slow rise.
    start_med = median([x for t, x in zip(ct, cx)
                        if t <= ct[0] + 0.2 * span])
    end_med = median([x for t, x in zip(ct, cx)
                      if t >= ct[-1] - 0.2 * span])
    if end_med - start_med > 0.35:
        low_thr = base + 0.10
        for k in range(n):
            if sm[k] > low_thr and sustained(sm, low_thr, k):
                onset = refine_onset(ct, cx, sm, low_thr, k)
                return "sustained_rise", onset
    return "no_change", None


# A post-onset log slope below this (about 0.5%/day) is drift, not a
# rise; the fitted line is then treated as a flat step.
RISE_MIN_SLOPE = 0.005
def fit_gate(ct, cx, ats, onset_detected):
    """Two-segment least-squares fit on the cleaned log series, used
    only to (a) reject a scan candidate that is not a real change
    (cycle, drift, operating-level artefact) and (b) re-decide
    rise vs step from the fitted post-onset slope. The search is
    local to the detected onset (within 25 days): the gate must
    judge the candidate itself, not some other structure in the
    series, and a local search keeps the 30,000-reading case fast.
    It does NOT set the onset: the fit's breakpoint is biased
    early for gradual rises and late for concave ones, so the
    onset comes from estimate_onset instead. Returns
    (ok, label, info)."""
    n = len(ct)
    if n < 12 or len(ats) < 15:
        return (False, None, {})
    px = [0.0] * (n + 1)
    px2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    ptx = [0.0] * (n + 1)
    for i in range(n):
        x = cx[i]
        t = ct[i]
        px[i + 1] = px[i] + x
        px2[i + 1] = px2[i] + x * x
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        ptx[i + 1] = ptx[i] + t * x

    def sse_flat(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        sx = px[b] - px[a]
        sx2 = px2[b] - px2[a]
        v = sx2 - sx * sx / m
        return v if v > 0 else 0.0

    def sse_line(a, b, anchor_t, anchor_x):
        """Least-squares line on [a, b) anchored to pass through
        (anchor_t, anchor_x): the rise starts FROM the pre-change
        level at the breakpoint, it does not jump. Returns
        (sse, slope)."""
        m = b - a
        if m < 2:
            return sse_flat(a, b), 0.0
        sx = px[b] - px[a]
        sx2 = px2[b] - px2[a]
        st = pt[b] - pt[a]
        st2 = pt2[b] - pt2[a]
        stx = ptx[b] - ptx[a]
        su = st - m * anchor_t
        suu = st2 - 2.0 * anchor_t * st + m * anchor_t * anchor_t
        sux = stx - anchor_t * sx - anchor_x * su
        if suu <= 0:
            return sse_flat(a, b), 0.0
        slope = sux / suu
        syy = sx2 - 2.0 * anchor_x * sx + m * anchor_x * anchor_x
        v = syy - slope * sux
        return (v if v > 0 else 0.0), slope

    null_sse = sse_flat(0, n)
    if null_sse <= 0:
        return (False, None, {})
    n_ats = len(ats)
    best = None
    best_step = None
    for k in range(4, n - 3):
        onset_t = ct[k]
        if abs(onset_t - onset_detected) > 25.0:
            continue
        pre_n = bisect.bisect_left(ats, onset_t)
        post_n = n_ats - pre_n
        if pre_n < 6 or post_n < 7:
            continue
        if pre_n >= 2 and ats[pre_n - 1] - ats[0] < 10.0:
            continue
        if ats[-1] - ats[pre_n] < 14.0:
            continue
        sse_pre = sse_flat(0, k)
        sse_step = sse_pre + sse_flat(k, n)
        pre_mu_k = (px[k] - px[0]) / k
        sse_rise, slope = sse_line(k, n, ct[k], pre_mu_k)
        sse_rise = sse_pre + sse_rise
        if best_step is None or sse_step < best_step["sse"]:
            best_step = {"k": k, "sse": sse_step}
        if best is None or sse_step < best["sse"]:
            best = {"k": k, "sse": sse_step, "model": "step",
                    "slope": slope}
        if sse_rise < best["sse"]:
            best = {"k": k, "sse": sse_rise, "model": "rise",
                    "slope": slope}
    if best is None:
        return (False, None, {})
    improve = 1.0 - best["sse"] / null_sse
    k = best["k"]
    pre_mu = (px[k] - px[0]) / k if k else cx[0]
    post_mu = (px[n] - px[k]) / (n - k)
    shift = post_mu - pre_mu
    if best["model"] == "rise":
        end_val = pre_mu + best["slope"] * (ct[-1] - ct[k])
        shift = end_val - pre_mu
    sigma = math.sqrt(best["sse"] / max(1, n - 3))
    info = {"improve": improve, "shift": shift, "sigma": sigma,
            "model": best["model"], "slope": best["slope"],
            "onset_fit": ct[k], "pre_mu": pre_mu}
    if best["model"] == "rise" and best["slope"] >= RISE_MIN_SLOPE:
        sse_pre = sse_flat(0, k)
        sse_step_only = sse_pre + sse_flat(k, n)
        if best["sse"] < 0.97 * sse_step_only:
            return (True, "sustained_rise", info)
    return (True, "step_stable", info)




def classify_change(ct, cx, sm, i, onset, raw=False):
    """Label a confirmed change starting at cleaned index i.

    Returns (label, onset), or None for a narrow-spike candidate
    that turns out not to be a spike, so the caller can keep
    scanning. For a spike, the onset is taken from the start of
    the strong elevation itself, not from the trigger index: the
    trigger can sit inside a recurring high operating level that
    precedes the spike.
    """
    n = len(ct)
    pre_level = median(cx[:i])
    post_x = cx[i:]
    # Elevation of the first elevated run, measured against the
    # half-height between the baseline and the post-onset peak.
    # The run is measured on the raw readings: the smoothed series
    # blurs a narrow spike so much that its half-level run is only
    # one or two readings long. The run starts where the series
    # first reaches that half-height, not at i: the trigger index
    # can sit below it when the departure begins inside a recurring
    # high operating level.
    peak = max(cx[i:])
    # Half-height between the baseline and the post-onset peak.
    # The fraction is 0.35 for both paths: a decaying spike's
    # tail readings fall below the 0.5 level quickly, and with
    # sparse sampling only one reading may clear it -- too few
    # for the spike test -- while 0.35 still keeps the run inside
    # the spike itself (the surrounding operating levels sit
    # below it). The spike test's return condition is what
    # separates a spike from a step, not this level. (0.10 was
    # tried: it let the run swallow the surrounding operating
    # block and broke spike-long-6d and two spike-5d seeds.)
    half_frac = 0.35
    half = pre_level + half_frac * (peak - pre_level)
    run_start = None
    for k in range(i, n):
        if cx[k] >= half:
            run_start = k
            break
    if run_start is None:
        return None if raw else ("step_stable", onset)
    if raw and ct[run_start] - ct[i] > 3.0:
        # The strong elevation belongs to a later event, not to
        # this candidate.
        return None
    run_end = n
    for k in range(run_start, n):
        if cx[k] < half:
            run_end = k
            break
    run = cx[run_start:run_end]
    elev = median(run) - pre_level if run else 0.0
    run_span = ct[run_end - 1] - ct[run_start] if run_end > run_start else 0.0
    # Recovery: level of the last third of the post-onset segment.
    m = len(post_x)
    third = max(1, m // 3)
    rec = median(post_x[-third:]) - pre_level
    if (
        peak - pre_level > 0.40
        and elev > 0.15
        and rec < 0.35
        and (elev - rec) > 0.25
        and run_end < n
        and len(run) >= 2
    ):
        # No minimum run_span: two readings at the same timestamp
        # are still two measurements of one excursion, and the
        # return test above is what separates a spike from a step.
        if run_start > 0:
            spike_onset = 0.5 * (ct[run_start - 1] + ct[run_start])
        else:
            spike_onset = ct[0]
        return "spike_recovery", spike_onset
    if raw:
        return None
    # Trend across the post-onset segment: still climbing, or flat.
    # The early level skips the first few readings: a step that
    # ramps up over a day or two pulls an early median down and
    # would look like a climb. (The middle third was tried and was
    # too weak: it misses rises whose climb is front-loaded.) The
    # late level is the last third, but a brief tail spike at the
    # very end is excluded when it jumps far above the readings
    # immediately before it.
    skip = min(3, m // 4)
    early_window = post_x[skip:skip + third]
    first = median(early_window) if early_window else median(post_x[:third])
    tail_cut = ct[-1] - 7.0
    pre_tail = [x for t, x in zip(ct[i:], post_x) if t < tail_cut]
    tail_vals = [x for t, x in zip(ct[i:], post_x) if t >= tail_cut]
    last = median(post_x[-third:])
    # A tail spike jumps far above the readings immediately before
    # it; a continuing rise only climbs a little over the same
    # span, so the jump is judged against the last three pre-tail
    # readings, not against the whole pre-tail third.
    if (tail_vals and len(pre_tail) >= 3
            and median(tail_vals) - median(pre_tail[-3:]) > 0.3):
        last = median(pre_tail[-third:])
    # A step must persist: if the post-onset readings as a whole
    # sit at the baseline, the departure was a restart transient,
    # not a step. Judged by the median of the whole post segment,
    # not the last third: a small step's tail median can dip below
    # the bar on a lower operating block, while a transient's post
    # median is at the baseline whatever part of the tail it sits
    # in. (The spike test above still uses the last-third level,
    # which is what measures recovery.)
    post_med = median(post_x) - pre_level if post_x else 0.0
    if post_med < 0.15:
        return None
    if last - first > 0.15:
        return "sustained_rise", onset
    return "step_stable", onset


def solve_one(data):
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = round(float(onset), 4)
        onset = min(max(onset, float(ts[0])), float(ts[-1]))
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(
        f for f in os.listdir(in_dir) if f.endswith(".in")
    )
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        answer = solve_one(data)
        with open(
            os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
