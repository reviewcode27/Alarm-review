#!/usr/bin/env python3
"""Revision 1 - Round 4: formal verification and industrial validation (answers the Draft 49 technical review).

No new predictive model. Same matched windows, thresholds and reference as Rounds 3 / 3.5 / 3.6 (24 h before,
outage L = 1..24 h, 12 h after, stride 6 h), held-out scopes Mine A test [classQ90] and Mine B last 30%.

E4.1  Formal verification (exhaustive, no data) of
        V1  the reduced 2k-state alarm (h, r) gives the same output as the (h, up, down) alarm of Eq. (1)
        V2  how many (h, up, down) states are reachable (the draft said 14)
        V3  soundness of the exact observer EX (true state always in the set; definite => correct)
        V4  exactness / least abstention for per-hour evidence (definite <=> every consistent completion agrees)
        V5  corrupted readings: trusting a corrupted reading can make EX wrong; marking it untrusted cannot
        V6  recovery limit: after >= k unconstrained missing hours EX is definite exactly from the first run of k
            equal readings; after L < k hours from (h, r), EX stays definite through the gap iff r + L < k
      and on the data: the bit-mask EX equals the published EX, and the recovery limit predicts EX's UNKNOWN
      hours after every outage with L >= k (mismatches must be 0).
E4.2  Untrusted return. "-u" observers treat the first reading after an outage as untrusted (both sides admitted)
      until the next reading agrees with it within a tolerance fixed in advance (training hourly bound at
      q = 0.999); if it disagrees it stays untrusted and the next reading becomes the candidate. An evidence
      conflict (empty feasible set) falls back to the exact observer for that outage and is flagged; the
      constrained set must always be a subset of EX's (integrity check). Scenarios: random, spike on return,
      stuck (stale) value on return. Check: EX-u wrong hours in windows where no corrupted reading was trusted
      must be 0.
E4.3  Conformal audit of window-level Kalman evidence (KF-W): number of calibration windows per outage length;
      variants  r36 (as Round 3.6: overlapping calibration windows, rank capped at the largest score, pooled
      fallback), strict (rank ceil((n+1)q) > n -> unbounded interval, no fallback), disjoint (strict and
      non-overlapping calibration windows); trajectory coverage and window state-error rate, on all test windows
      and on non-overlapping test windows (per L), with cluster-bootstrap and Clopper-Pearson intervals.
E4.4  Operational metrics (random outages; all windows and high-dust windows): 2 x 3 confusion
      (reference NORMAL/ALERT x displayed NORMAL/ALERT/UNKNOWN), alert-onset delay and missed onsets, displayed
      state transitions, longest UNKNOWN run, and exceedance coverage (hours with PM2.5 >= threshold during which
      ALERT is shown; also for the reference alarm itself).
E4.5  Failure episodes: wrong hours of the observer configurations grouped into physical episodes (same series,
      overlapping hours); windows per episode; missed vs false alert hours; results with the largest episode
      excluded (sensitivity only); leave-one-cluster-out of the Ours / D4C and Ours / Observer-KF ratios.
E4.6  Compute: per-update latency (median, p95, max) of the bit-mask kernel and the interval observer, peak
      memory, cost of the return replay versus outage length, and a vectorised kernel for 10 ... 10,000 sensors.

Naming used in the outputs (as in the revised paper):
  EX                       exact observer, no evidence
  Observer-KF              Kalman + per-hour split-conformal interval (KF-CP, level chosen on training data)
  Observer-Empirical       hourly bound + envelope + endpoint + neighbour interval (was "Ours")
  ... -u                   the same with the untrusted-return rule and EX fallback on conflict

Jupyter (after the setup cell; restart the kernel first):
    import importlib, r1_round2b_evidence as e2b, r1_round3 as r3, r1_round4 as r4
    for m in (e2b, r3, r4): importlib.reload(m)
    r4.run(MINE_A, MINE_B, OUT / "r4", n_jobs=8,
           selection_csv=OUT / "r2b_evidence_v3" / "e2b_selection.csv")
    # options: kfcp={"A": 0.9, "B": 0.8} (levels chosen on training data in Round 3), boot=1000, bench=True
Verification alone (seconds, no data):  r4.verify(OUT / "r4")
"""
import itertools
import math
import os
import platform
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import r1_round2_e2 as e2
import r1_round2b_evidence as e2b
import r1_round3 as r3
import r1_round1 as r1
import r1_data_audit as audit
import r0b_sampling_rate as sr
from r1_round2_e2 import step, ABOVE, BELOW, WARM, POST, K, LENGTHS, STRIDE

VERSION = "r4 v1.4 (2026-12-05): loosely confirmed return (agreement beyond ep_tol) tests the evidence but does not narrow the set; v1.3: final protocol (return always checked against forward evidence; OEMU endpoint at evidence bound); v1.2: falsification latch (observer v4), contradicts/first_wrong, v3 comparison; v1.1: observe_u ep_tol; r4 v1 (2026-12-04): verification, untrusted return, conformal audit, operations, episodes, compute"
SEED = r3.SEED
INF = float("inf")
EPS = e2b.EPS
KF_W_QS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)
KCAL_STRIDE, KCAL_CAP = 6, 6000
TOL_Q = 0.999                      # confirmation tolerance: training hourly bound at this level (fixed in advance)
BLOCK_B = 168
log_lines = []

EX, EXU = "EX", "EX-u"
OKF, OKFU = "Observer-KF", "Observer-KF-u"
OEM, OEMU = "Observer-Empirical", "Observer-Empirical-u"
D2, D4C, D4R = "D2 timer", "D4C contradiction-only", "D4R re-confirm"
LOCF, KFM, LIN = r3.LOCF, r3.KFM, r3.LIN
REF = "Reference (uninterrupted)"      # the alarm on the full data: its own exceedance coverage and transitions
OEM3 = "Observer-Empirical (v3)"        # published v3 observer, no falsification latch (paired comparison)
OBSERVERS = (EX, EXU, OKF, OKFU, OEM, OEMU)
SCEN_POL = {"random": (D2, D4C, D4R, LOCF, KFM, LIN) + OBSERVERS + (OEM3,),
            "spike_return": (D4C, D4R) + OBSERVERS + (OEM3,),
            "stuck_return": (D4C, D4R) + OBSERVERS + (OEM3,)}


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


# ============================================================================ reduced alarm and bit-mask kernel
def red_step(h, r, s, k):
    """Reduced persistence alarm: h alarm, r consecutive readings opposing h (0..k-1); s = 1 HIGH, 0 LOW."""
    if s == h:
        return h, 0
    if r < k - 1:
        return h, r + 1
    return 1 - h, 0


def full_to_red(z, k):
    h, up, dn = z
    return h, (up if h == 0 else dn)


def make_table(k):
    """NEXT[S][mask] for S = 0 (LOW), 1 (HIGH), 2 (either); bit index = h * k + r."""
    n = 1 << (2 * k)
    nxt = np.zeros((3, n), dtype=np.int64)
    for mask in range(n):
        for S, sides in ((0, (0,)), (1, (1,)), (2, (0, 1))):
            m2 = 0
            for b in range(2 * k):
                if mask >> b & 1:
                    h, r = divmod(b, k)
                    for s in sides:
                        h2, r2 = red_step(h, r, s, k)
                        m2 |= 1 << (h2 * k + r2)
            nxt[S, mask] = m2
    return nxt


def mask_display(mask, k):
    lo = mask & ((1 << k) - 1)
    hi = mask >> k
    if mask == 0:
        return 2                     # empty set: evidence conflict, never a definite state
    if hi == 0:
        return 0
    if lo == 0:
        return 1
    return 2


_TAB = {}


def table(k):
    if k not in _TAB:
        _TAB[k] = make_table(k)
    return _TAB[k]


def ex_mask(S_seq, k=K, mask=1):
    """Bit-mask observer over admitted-side codes (0 LOW, 1 HIGH, 2 either). Returns displays."""
    nxt = table(k)
    out = np.empty(len(S_seq), dtype=np.int8)
    for i, S in enumerate(S_seq):
        mask = int(nxt[S, mask])
        out[i] = mask_display(mask, k)
    return out


def side_codes(y, thr, lo=None, hi=None):
    """0 LOW, 1 HIGH, 2 either. Readings are decisive; missing hours use the interval if given (log1p)."""
    tA = math.log1p(thr)
    c = np.where(np.nan_to_num(y, nan=-1.0) >= thr, 1, 0)
    miss = np.isnan(y)
    if lo is None:
        return np.where(miss, 2, c)
    above, below = lo >= tA - EPS, hi < tA - EPS
    return np.where(miss, np.where(above, 1, np.where(below, 0, 2)), c)


# ============================================================================ E4.1 verification
def _full_out(seq, k):
    z, out = (0, 0, 0), []
    for s in seq:
        z = step(z, ABOVE if s else BELOW, k)
        out.append(z[0])
    return out


def _red_out(seq, k, h=0, r=0):
    out = []
    for s in seq:
        h, r = red_step(h, r, s, k)
        out.append(h)
    return out


def _sets_out(Ssets, k, init):
    """Set observer over reduced states with per-hour admitted side sets."""
    F, out = {init}, []
    for S in Ssets:
        F = {red_step(h, r, s, k) for (h, r) in F for s in S}
        hs = {h for h, _ in F}
        out.append(hs.pop() if len(hs) == 1 else 2)
    return out


def verify(out=None, ks=(2, 3, 4)):
    rows = []

    def rec(name, k, cases, failures, note=""):
        rows.append(dict(check=name, k=k, cases=cases, failures=failures, passed=failures == 0, note=note))

    for k in ks:
        nmax = {2: 14, 3: 14, 4: 13}.get(k, 12)
        # V1 reduced == full
        c = f_ = 0
        for n in range(1, nmax + 1):
            for seq in itertools.product((0, 1), repeat=n):
                c += 1
                f_ += _full_out(seq, k) != _red_out(seq, k)
        rec("V1 reduced (h,r) alarm = (h,up,down) alarm, every binary sequence", k, c, f_, f"lengths 1..{nmax}")
        # V2 reachable (h, up, down) states
        R, fr = {(0, 0, 0)}, [(0, 0, 0)]
        while fr:
            z = fr.pop()
            for s in (ABOVE, BELOW):
                n2 = step(z, s, k)
                if n2 not in R:
                    R.add(n2)
                    fr.append(n2)
        rec("V2 reachable (h,up,down) states (count in note; bound 2(2k+1))", k, len(R), 0,
            f"{len(R)} reachable vs bound {2 * (2 * k + 1)}; reduced form has {2 * k}")
        # V3 EX soundness, every true sequence x every missing mask, every initial state
        n3 = {2: 9, 3: 9, 4: 8}.get(k, 8)
        c = f_ = 0
        for init in [(h, r) for h in (0, 1) for r in range(k)]:
            for seq in itertools.product((0, 1), repeat=n3):
                ref = _red_out(seq, k, *init)
                for mask in itertools.product((0, 1), repeat=n3):
                    S = [(0, 1) if m else (s,) for s, m in zip(seq, mask)]
                    d = _sets_out(S, k, init)
                    c += 1
                    f_ += any(a != 2 and a != b for a, b in zip(d, ref))
        rec("V3 EX sound: definite => equals the uninterrupted alarm", k, c, f_, f"length {n3}, all masks, all initial states")
        # V4 exactness for per-hour evidence: definite <=> all completions agree (both directions)
        n4 = {2: 8, 3: 7, 4: 6}.get(k, 6)
        c = f_ = 0
        for init in [(h, r) for h in (0, 1) for r in range(k)]:
            for Ss in itertools.product(((0,), (1,), (0, 1)), repeat=n4):
                d = _sets_out(Ss, k, init)
                comps = [_red_out(seq, k, *init) for seq in itertools.product(*Ss)]
                for t in range(n4):
                    vals = {cm[t] for cm in comps}
                    brute = vals.pop() if len(vals) == 1 else 2
                    c += 1
                    f_ += brute != d[t]
        rec("V4 per-hour evidence: observer definite <=> every consistent sequence agrees", k, c, f_,
            f"length {n4}, all admitted-set sequences, all initial states")
        # V5 corrupted readings
        n5 = {2: 8, 3: 8, 4: 7}.get(k, 7)
        c = trusted_wrong = untrusted_wrong = 0
        for seq in itertools.product((0, 1), repeat=n5):
            ref = _red_out(seq, k)
            for pos in range(n5):
                bad = list(seq)
                bad[pos] = 1 - bad[pos]
                St = [(s,) for s in bad]
                Su = [(0, 1) if i == pos else (s,) for i, s in enumerate(bad)]
                c += 1
                trusted_wrong += any(a != 2 and a != b for a, b in zip(_sets_out(St, k, (0, 0)), ref))
                untrusted_wrong += any(a != 2 and a != b for a, b in zip(_sets_out(Su, k, (0, 0)), ref))
        rec("V5a one corrupted reading TRUSTED: sequences with a wrong definite state (expected > 0)", k, c, 0,
            f"{trusted_wrong} of {c} sequences wrong when the corrupted reading is trusted")
        rec("V5b one corrupted reading marked UNTRUSTED (both sides): wrong definite states", k, c, untrusted_wrong)
        # V6 recovery limit
        c = f_ = 0
        for init in [(h, r) for h in (0, 1) for r in range(k)]:
            for L in range(k, k + 4):
                for M in range(1, 9):
                    for ret in itertools.product((0, 1), repeat=M):
                        d = _sets_out([(0, 1)] * L + [(s,) for s in ret], k, init)[L:]
                        run, prev, seen = 0, None, []
                        for s in ret:
                            run = run + 1 if s == prev else 1
                            prev = s
                            seen.append(bool(seen and seen[-1]) or run >= k)
                        c += 1
                        f_ += any((a != 2) != b for a, b in zip(d, seen))
        rec("V6a L >= k free hours: EX definite exactly from the first run of k equal readings", k, c, f_,
            "all initial states, L = k..k+3, returns of length 1..8")
        c = f_ = 0
        for h in (0, 1):
            for r in range(k):
                for L in range(1, k):
                    d = _sets_out([(0, 1)] * L, k, (h, r))
                    c += 1
                    f_ += (d[-1] != 2) != (r + L < k)
        rec("V6b L < k free hours from (h, r): EX definite at the end of the gap <=> r + L < k", k, c, f_)
    # V7 empty set (relational evidence that contradicts itself): never a definite state, conflict counted
    x = np.array([10.0] * 6 + [np.nan] * 3 + [10.0] * 4)
    lo = np.full(len(x), -INF); hi = np.full(len(x), INF)
    lo[7], hi[7] = math.log1p(500), math.log1p(600)          # neighbour interval far above
    st = {}
    d, _ = observe_u(x, 50.0, K, delta=0.01, env=None, ext=(lo, hi), tol=0.05, stats=st)
    dex = ex_mask(side_codes(x, 50.0), K)
    bad = int(np.any((d != 2) & (dex != 2) & (d != dex)))
    rec("V7 contradictory evidence: empty set flagged, falls back to EX, never contradicts EX", K, 1,
        bad + int(st.get("conflicts", 0) == 0), f"conflicts flagged: {st.get('conflicts', 0)}")
    df = pd.DataFrame(rows)
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(out) / "e41_verification.csv", index=False)
    return df


# ============================================================================ E4.2 observer with untrusted return
def observe_u(x, thr, k=K, delta=None, env=None, ext=None, endpoint=False, tol=None, stats=None, ep_tol=None,
              loose="check"):
    """Set observer (states (h, up, down) with value intervals, as Round 2b) in which the first reading after an
    outage is UNTRUSTED (both sides admitted) until the next reading agrees with it within tol (log1p). If it
    disagrees it stays a missing hour and the next reading becomes the candidate. Once confirmed, the candidate
    is used as an observed reading and as endpoint evidence (from that hour on; shown displays are never
    revised). An empty feasible set (evidence conflict) falls back to the exact observer's set and is counted.
    stats (dict): confirmed, rejected, conflicts, integrity (constrained set not inside EX's set; must stay 0),
    trusted_returns (list of (candidate hour, confirmed hour)).
    ep_tol (Round 4.1): a confirmed candidate is used as ENDPOINT evidence (backward bounds over the outage) only
    if the next reading also agrees within ep_tol; otherwise it is trusted as a reading but the outage is not
    re-interpreted. None = tol (Round 4 behaviour).
    loose (Round 5, v1.4): what a LOOSELY confirmed return (agreement within tol but not within ep_tol) does with
    relational evidence. "check" (final): it is tested against the forward evidence (hourly bound, envelope); a
    contradiction falsifies the evidence (exact observer's set), otherwise the set is NOT narrowed by it.
    "prune" = r4 v1.3 (the loose return also narrows the set); "ignore" = r4 v1.2 (no test, no narrowing).
    A return confirmed within ep_tol always tests and narrows (forward and, with endpoint, backward)."""
    tA = tB = math.log1p(thr)
    tol = INF if tol is None else tol
    feas = {(0, 0, 0): (-INF, INF)}
    exs = {(0, 0, 0)}
    out = np.zeros(len(x), dtype=np.int8)
    y0, j, before, g0, pend = None, 0, None, 0, None
    latched = [False]                  # falsification latch (v4): no evidence for the rest of the outage
    st = stats if stats is not None else {}
    for key in ("confirmed", "rejected", "conflicts", "integrity", "nv", "falsified"):
        st.setdefault(key, 0)
    st.setdefault("trusted_returns", [])

    def missing_hour(i, feas, exs, j):
        exn = {step(z, s, k) for z in exs for s in (ABOVE, BELOW)}
        if latched[0]:
            return {z: (-INF, INF) for z in exn}, exn
        lo_c, hi_c = -INF, INF
        if env is not None and y0 is not None:
            e_ = env[min(j, len(env) - 1)]
            lo_c, hi_c = y0 - e_, y0 + e_
        if ext is not None:
            lo_c, hi_c = max(lo_c, ext[0][i]), min(hi_c, ext[1][i])
        new = e2b._prop(feas, k, tA, tB, delta, lo_c, hi_c) if lo_c <= hi_c + 2 * EPS else {}
        if not new:
            st["conflicts"] += 1
            st["falsified"] += 1
            latched[0] = True
            new = {z: (-INF, INF) for z in exn}
        return new, exn

    for i, v in enumerate(x):
        if np.isnan(v):
            pend = None                     # an unconfirmed candidate stays a missing hour
            if j == 0:
                before, g0 = feas, i
                latched[0] = False
            j += 1
            feas, exs = missing_hour(i, feas, exs, j)
        else:
            y = math.log1p(max(v, 0.0))
            side = ABOVE if v >= thr else BELOW
            if pend is not None:
                pi, yr, sr_, pfeas, pexs, pj = pend
                pend = None
                if abs(y - yr) <= tol + EPS:
                    st["confirmed"] += 1
                    st["trusted_returns"].append((pi, i))
                    use_ep = abs(y - yr) <= (tol if ep_tol is None else ep_tol) + EPS
                    relational = delta is not None or env is not None
                    if latched[0]:
                        keep = pexs
                    elif (use_ep and (relational or ext is not None)) or (relational and loose != "ignore"):
                        # the confirmed return must be explainable by the forward evidence (hourly bound, envelope):
                        # always tested; it narrows the set (and re-reads the outage backward) only within ep_tol
                        keep, nv = e2b._return_evidence(pfeas, before, g0, pj, y0, yr, k, tA, tB, delta, env, ext,
                                                        endpoint and use_ep)
                        st["nv"] += nv
                        if nv:                 # the confirmed return contradicts the evidence: falsified
                            st["falsified"] += 1
                            keep = pexs
                        elif not use_ep and loose == "check":
                            keep = pfeas       # loosely confirmed: a test of the evidence, not a value anchor
                    else:
                        keep = pfeas
                    feas = {step(z, sr_, k): (yr, yr) for z in keep}
                    exs = {step(z, sr_, k) for z in pexs}
                    y0, j = yr, 0
                else:
                    st["rejected"] += 1
            if j > 0:                        # first reading after an outage (or after a rejected candidate)
                pend = (i, y, side, feas, exs, j)
                j += 1
                feas, exs = missing_hour(i, feas, exs, j)
            else:
                feas = {step(z, side, k): (y, y) for z in feas}
                exs = {step(z, side, k) for z in exs}
                y0 = y
        if not set(feas) <= exs:
            st["integrity"] += 1
        hs = {z[0] for z in feas}
        out[i] = hs.pop() if len(hs) == 1 else 2
    return out, st["conflicts"]


# ============================================================================ KF-W calibration variants (E4.3)
def _rank_quantile(v, q, strict):
    v = np.sort(np.asarray(v, float))
    n = len(v)
    if n == 0:
        return INF if strict else np.nan
    r = math.ceil((n + 1) * q)
    if r > n:
        return INF if strict else float(v[-1])
    return float(v[r - 1])


def kfw_scores(series_list, Q, R, disjoint, rng):
    """Calibration scores per outage length: max over the gap of |y - centre| / sd (Kalman, log1p)."""
    sc = {}
    for L in LENGTHS:
        w = WARM + L
        st = w if disjoint else KCAL_STRIDE
        items = []
        for si, x in enumerate(series_list):
            yl = np.log1p(np.clip(x, 0, None))
            cs = np.r_[0, np.cumsum(np.isfinite(yl))]
            for t in range(0, len(yl) - w + 1, st):
                if cs[t + w] - cs[t] == w:
                    items.append((si, t))
        if len(items) > KCAL_CAP:
            items = [items[i] for i in rng.choice(len(items), KCAL_CAP, replace=False)]
        s = []
        for si, t in items:
            yy = np.log1p(np.clip(series_list[si][t:t + w], 0, None)).copy()
            tru = yy[WARM:].copy()
            yy[WARM:] = np.nan
            cen, sd, _ = r3.kf_gap(yy, Q, R)
            s.append(float(np.max(np.abs(tru - cen[WARM:]) / sd[WARM:])))
        sc[L] = np.array(s)
    return sc


def kfw_variants(series_list, Q, R, rng):
    """{variant: {q: {L: radius}}} and calibration counts."""
    s_ov = kfw_scores(series_list, Q, R, False, rng)
    s_dj = kfw_scores(series_list, Q, R, True, rng)
    out, counts = {}, []
    for name, sc, strict in (("r36", s_ov, False), ("strict", s_ov, True), ("disjoint", s_dj, True)):
        out[name] = {}
        for q in KF_W_QS:
            rad, acc = {}, 0.0
            for L in LENGTHS:
                if name == "r36":
                    v = _rank_quantile(sc[L], q, False) if len(sc[L]) >= 20 else np.nan
                    if np.isfinite(v):
                        acc = max(acc, v)
                    elif acc == 0.0:
                        acc = _rank_quantile(np.concatenate([u for u in sc.values() if len(u)]), q, False)
                    rad[L] = acc
                else:
                    v = _rank_quantile(sc[L], q, True)
                    acc = max(acc, v)
                    rad[L] = acc
            out[name][q] = rad
        for L in LENGTHS:
            counts.append(dict(variant=name, L=L, n_cal=len(sc[L]),
                               min_n_for_q999=math.ceil(1 / (1 - 0.999)) - 1,
                               **{f"radius_q{q:g}": round(out[name][q][L], 3) for q in (0.9, 0.99, 0.999)}))
    return out, counts


# ============================================================================ per-window metrics
def ops_metrics(d, ref, xc, thr, lo_i):
    """Over hours lo_i .. end: 2x3 confusion, onset delay, transitions, longest UNKNOWN run, exceedance."""
    dd, rr, xx = d[lo_i:], ref[lo_i:], xc[lo_i:]
    conf = [int(((rr == a) & (dd == b)).sum()) for a in (0, 1) for b in (0, 1, 2)]
    onset = np.where((ref[lo_i - 1:-1] == 0) & (ref[lo_i:] == 1))[0]
    delay, missed = np.nan, 0
    if len(onset):
        o = int(onset[0])
        hit = np.where(dd[o:] == 1)[0]
        if len(hit):
            delay = int(hit[0])
        else:
            missed = 1
    last, tr = None, 0
    for v in d[lo_i - 1:]:
        if v != 2:
            if last is not None and v != last:
                tr += 1
            last = v
    run = best = 0
    for v in dd:
        run = run + 1 if v == 2 else 0
        best = max(best, run)
    exc = xx >= thr
    return conf + [delay, missed, tr, best, int(exc.sum()), int((exc & (dd == 1)).sum())]


OPS_COLS = ["N_N", "N_A", "N_U", "A_N", "A_A", "A_U", "onset_delay", "onset_missed", "transitions",
            "longest_unknown", "exc_h", "exc_alert_h"]


def worker(J):
    thr, x = J["thr"], J["x"]
    base = e2.policies(thr, K, {})
    d1, env = J["dq"][J["sel"]["q"]]
    tol = J["dq"][TOL_Q][0]
    Q, R, cq = J["kf"]
    kq = J["kfcp_q"]
    kfw = J["kfw"]
    rec, kw_rec = [], []
    chk = dict(ex_mask_mismatch=0, limit_mismatch=0, limit_windows=0, ex_wrong=0, exu_wrong_clean=0,
               integrity=0, conflicts=0)
    t_lo, t_hi, end_max = J.get("t_rng") or (0, len(x), len(x))
    cs = np.r_[0, np.cumsum(~np.isnan(x))]
    for L in LENGTHS:
        w = WARM + L + POST
        for t in range(t_lo, min(t_hi, len(x) - w + 1), STRIDE):
            if t + w > end_max:
                break
            if cs[t + w] - cs[t] != w:
                continue
            xc = x[t:t + w]
            ref = r3.alarm(xc, thr)
            g = slice(WARM, WARM + L)
            hd = int(ref[WARM - 1] == 1 or bool((xc[g] >= thr).any()))
            contra = int((xc[WARM + L] >= thr) != (ref[WARM - 1] == 1))
            cl = J["cluster"] if not J.get("block_h") else f"{J['cluster']}-w{t // J['block_h']}"
            ext_w = None
            if J["ext"] is not None and J["sel"]["sq"]:
                lo_, hi_ = J["ext"][J["sel"]["sq"]]
                ext_w = (lo_[t:t + w].copy(), hi_[t:t + w].copy())
            for scen, pols in SCEN_POL.items():
                if scen not in J["scenarios"]:
                    continue
                y = xc.copy()
                y[g] = np.nan
                if scen == "spike_return":
                    y[WARM + L] = max(4 * xc[WARM + L], xc[WARM + L] + 40)
                elif scen == "stuck_return":
                    y[WARM + L] = xc[WARM - 1]
                yl = np.log1p(np.clip(y, 0, None))
                cen, sd, jj = r3.kf_gap(yl, Q, R)
                miss = np.isnan(y)
                c_ = cq[kq][np.clip(jj, 0, len(cq[kq]) - 1)]
                klo = np.where(miss & ~np.isnan(cen), cen - c_ * sd, -INF)
                khi = np.where(miss & ~np.isnan(cen), cen + c_ * sd, INF)
                disp, info = {}, {}
                for nm in pols:
                    st = {}
                    if nm in (D2, D4C, D4R):
                        dsp = base[nm](y)[0]
                    elif nm == LOCF:
                        xi = y.copy(); xi[g] = y[WARM - 1]; dsp = r3.alarm(xi, thr)
                    elif nm == KFM:
                        xi = y.copy(); xi[g] = np.expm1(cen[g]); dsp = r3.alarm(xi, thr)
                    elif nm == LIN:
                        xi = y.copy()
                        a0, a1 = yl[WARM - 1], yl[WARM + L]
                        xi[g] = np.expm1(a0 + (a1 - a0) * np.arange(1, L + 1) / (L + 1)); dsp = r3.alarm(xi, thr)
                    elif nm == EX:
                        dsp = e2b.observe(y, thr, K)[0]
                    elif nm == EXU:
                        dsp = observe_u(y, thr, K, tol=tol, stats=st)[0]
                    elif nm == OKF:
                        dsp = e2b.observe(y, thr, K, ext=(klo, khi))[0]
                    elif nm == OKFU:
                        dsp = observe_u(y, thr, K, ext=(klo, khi), tol=tol, stats=st)[0]
                    elif nm == OEM:
                        dsp = e2b.observe(y, thr, K, d1, env, ext_w, True, stats=st)[0]
                    elif nm == OEM3:
                        dsp = e2b.observe(y, thr, K, d1, env, ext_w, True, stats=st, latch=False)[0]
                    elif nm == OEMU:
                        dsp = observe_u(y, thr, K, d1, env, ext_w, True, tol=tol, stats=st, ep_tol=d1)[0]
                    dsp = np.asarray(dsp)
                    disp[nm], info[nm] = dsp, st
                    chk["integrity"] += st.get("integrity", 0)
                    chk["conflicts"] += st.get("conflicts", 0)
                # checks
                if scen == "random":
                    dm = ex_mask(side_codes(y, thr), K)
                    chk["ex_mask_mismatch"] += int((dm != disp[EX]).sum())
                    if L >= K:
                        chk["limit_windows"] += 1
                        sides = (xc >= thr).astype(int)
                        p, run = None, 0
                        for i in range(WARM + L, w):
                            run = run + 1 if (i > WARM + L and sides[i] == sides[i - 1]) else 1
                            if run >= K:
                                p = i
                                break
                        post = disp[EX][WARM + L:]
                        pred = np.full(w - WARM - L, 2) if p is None else np.r_[np.full(p - WARM - L, 2),
                                                                                  np.full(w - p, -1)]
                        ok = np.all((pred == 2) == (post == 2))
                        chk["limit_mismatch"] += int(not ok)
                ex_w = int(((disp[EX][WARM:] != 2) & (disp[EX][WARM:] != ref[WARM:])).sum())
                if scen == "random":
                    chk["ex_wrong"] += ex_w
                    disp[REF], info[REF] = ref.astype(np.int8), {}
                corrupt_trusted = 0
                if scen != "random":
                    corrupt_trusted = int(any(pi == WARM + L for pi, _ in info[EXU].get("trusted_returns", [])))
                    wu = int(((disp[EXU][WARM:] != 2) & (disp[EXU][WARM:] != ref[WARM:])).sum())
                    if not corrupt_trusted:
                        chk["exu_wrong_clean"] += wu
                for nm, dsp in disp.items():
                    wr = (dsp != 2) & (dsp != ref)
                    wr[:WARM] = False
                    idx = np.where(wr)[0]
                    m = ops_metrics(dsp, ref, xc, thr, WARM)
                    st = info[nm]
                    rec.append((J["scope"], scen, J["key"], cl, int(t), L, nm, hd,
                         int(wr[g].sum()), int(wr[WARM + L:].sum()),
                         int((dsp[g] == 2).sum()), int((dsp[WARM + L:] == 2).sum()),
                         int((wr & (ref == 1)).sum()), int((wr & (ref == 0)).sum()),
                         int(t + idx[0]) if len(idx) else -1, int(t + idx[-1]) if len(idx) else -1,
                         st.get("confirmed", 0), st.get("rejected", 0), st.get("conflicts", 0),
                         corrupt_trusted if nm in (EXU, OKFU, OEMU) else 0, *m,
                         contra, int(dsp[WARM + L] != 2 and dsp[WARM + L] != ref[WARM + L]), st.get("falsified", 0)))
                # E4.3 KF-W audit (random only): fast exact per-hour observer
                if scen == "random":
                    tru = np.log1p(np.clip(xc[g], 0, None))
                    for var, byq in kfw.items():
                        for q, rad in byq.items():
                            r_ = rad[L]
                            lo = np.where(miss, cen - r_ * sd, -INF) if np.isfinite(r_) else np.full(w, -INF)
                            hi = np.where(miss, cen + r_ * sd, INF) if np.isfinite(r_) else np.full(w, INF)
                            covd = bool(np.all((tru >= lo[g] - EPS) & (tru <= hi[g] + EPS)))
                            dsp = ex_mask(side_codes(y, thr, lo, hi), K)
                            bad = bool(np.any((dsp[WARM:] != 2) & (dsp[WARM:] != ref[WARM:])))
                            kw_rec.append((J["scope"], J["key"], cl, int(t), L, var, q, int(covd), int(bad),
                                           int((dsp[WARM:] != 2).sum())))
    cols = ["scope", "scenario", "key", "cluster", "t", "L", "policy", "high_dust", "gap_wrong", "post_wrong",
            "gap_unknown", "post_unknown", "missed_alert_h", "false_alert_h", "wrong_first_abs", "wrong_last_abs",
            "confirmed", "rejected", "conflicts", "corrupt_trusted"] + OPS_COLS + ["contradicts", "first_wrong",
                                                                                  "falsified"]
    df = pd.DataFrame(rec, columns=cols)
    kw = pd.DataFrame(kw_rec, columns=["scope", "key", "cluster", "t", "L", "variant", "q", "traj_covered",
                                       "window_wrong", "shown_h"])
    return df, kw, chk


def run_jobs(jobs, n_jobs):
    res = None
    if n_jobs and n_jobs > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                res = list(ex.map(worker, jobs, chunksize=1))
        except Exception as e:
            say(f"   parallel run failed ({type(e).__name__}: {e}); running serially")
    if res is None:
        res = [worker(j) for j in jobs]
    chk = {}
    for _, _, c in res:
        for k_, v in c.items():
            chk[k_] = chk.get(k_, 0) + v
    df = pd.concat([r[0] for r in res if len(r[0])], ignore_index=True)
    kw = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    return df, kw, chk


# ============================================================================ summaries
def boot_ci(d, num, den, rng, B):
    """Cluster bootstrap of sum(num) / sum(den)."""
    g = d.groupby("cluster", observed=True)[[num, den]].sum()
    a, b = g[num].to_numpy(float), g[den].to_numpy(float)
    if len(a) < 2 or b.sum() == 0:
        return np.nan, np.nan
    ix = rng.integers(0, len(a), size=(B, len(a)))
    den = b[ix].sum(1)
    v = np.where(den > 0, a[ix].sum(1) / np.where(den > 0, den, 1), np.nan)   # resamples with no denominator dropped
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def clopper_pearson(x, n, a=0.05):
    try:
        from scipy.stats import beta
    except ImportError:
        return np.nan, np.nan
    lo = 0.0 if x == 0 else float(beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return lo, hi


def summary_scenarios(df, rng, B):
    rows = []
    d0 = df.assign(wrong=df.gap_wrong + df.post_wrong, unknown=df.gap_unknown + df.post_unknown, one=1)
    for (sc, scen, pol), d in d0.groupby(["scope", "scenario", "policy"], observed=True):
        lo, hi = boot_ci(d, "wrong", "one", rng, B)
        ulo, uhi = boot_ci(d, "unknown", "one", rng, B)
        rows.append(dict(scope=sc, scenario=scen, policy=pol, windows=len(d), wrong_h=round(d.wrong.mean(), 4),
                         wrong_lo=round(lo, 4), wrong_hi=round(hi, 4), unknown_h=round(d.unknown.mean(), 3),
                         unknown_lo=round(ulo, 3), unknown_hi=round(uhi, 3),
                         missed_alert_h=round(d.missed_alert_h.mean(), 4),
                         false_alert_h=round(d.false_alert_h.mean(), 4),
                         returns_rejected_pct=round(100 * (d.rejected > 0).mean(), 2),
                         corrupt_trusted_pct=round(100 * d.corrupt_trusted.mean(), 2),
                         conflict_windows_pct=round(100 * (d.conflicts > 0).mean(), 3)))
    return pd.DataFrame(rows)


def paired_u(df, rng, B):
    """-u minus the published observer, paired by window: wrong and UNKNOWN hours per window, cluster bootstrap."""
    rows = []
    d0 = df.assign(wrong=df.gap_wrong + df.post_wrong, unknown=df.gap_unknown + df.post_unknown)
    for a_, b_ in ((EX, EXU), (OKF, OKFU), (OEM, OEMU)):
        for (sc, scen), d in d0.groupby(["scope", "scenario"], observed=True):
            p = d[d.policy.isin([a_, b_])].pivot_table(index=["cluster", "key", "t", "L"], columns="policy",
                                                       values=["wrong", "unknown"], observed=True)
            if p.empty or (a_ not in p["wrong"].columns) or (b_ not in p["wrong"].columns):
                continue
            cl = p.index.get_level_values("cluster").astype(str).to_numpy()
            for met in ("wrong", "unknown"):
                diff = (p[met][b_] - p[met][a_]).to_numpy(float)
                g = pd.Series(diff).groupby(cl).agg(["sum", "count"])
                s_, n_ = g["sum"].to_numpy(), g["count"].to_numpy()
                ix = rng.integers(0, len(s_), size=(B, len(s_)))
                bs = s_[ix].sum(1) / n_[ix].sum(1)
                rows.append(dict(scope=sc, scenario=scen, published=a_, untrusted=b_, metric=f"{met}_h_per_window",
                                 published_mean=round(float(p[met][a_].mean()), 4),
                                 untrusted_mean=round(float(p[met][b_].mean()), 4),
                                 diff=round(float(diff.mean()), 4), diff_lo=round(float(np.percentile(bs, 2.5)), 4),
                                 diff_hi=round(float(np.percentile(bs, 97.5)), 4)))
    return pd.DataFrame(rows)


def summary_ops(df, rng, B):
    rows = []
    r_ = df[df.scenario == "random"]
    for subset, dd in (("all windows", r_), ("high dust", r_[r_.high_dust == 1])):
        for (sc, pol), d in dd.groupby(["scope", "policy"], observed=True):
            tot = d[OPS_COLS[:6]].sum()
            refA = tot.A_N + tot.A_A + tot.A_U
            refN = tot.N_N + tot.N_A + tot.N_U
            on = d[d.onset_delay.notna() | (d.onset_missed == 1)]
            lo, hi = boot_ci(d, "exc_alert_h", "exc_h", rng, B)
            rows.append(dict(scope=sc, subset=subset, policy=pol, windows=len(d),
                             **{f"{c}_h": round(tot[c] / len(d), 3) for c in OPS_COLS[:6]},
                             missed_alert_pct=round(100 * tot.A_N / max(refA, 1), 2),
                             withheld_alert_pct=round(100 * tot.A_U / max(refA, 1), 2),
                             false_alert_pct=round(100 * tot.N_A / max(refN, 1), 2),
                             onsets=len(on), onset_delay_median_h=(round(float(on.onset_delay.median()), 2)
                                                                   if on.onset_delay.notna().any() else np.nan),
                             onset_missed_pct=round(100 * on.onset_missed.mean(), 2) if len(on) else np.nan,
                             transitions_per_window=round(d.transitions.mean(), 3),
                             longest_unknown_mean_h=round(d.longest_unknown.mean(), 2),
                             exceedance_alert_pct=round(100 * d.exc_alert_h.sum() / max(d.exc_h.sum(), 1), 2),
                             exc_lo=round(100 * lo, 2), exc_hi=round(100 * hi, 2)))
    return pd.DataFrame(rows)


def episodes(df):
    """Group wrong hours into physical episodes per series (overlapping absolute hour ranges)."""
    rows = []
    r_ = df[(df.scenario == "random") & (df.wrong_first_abs >= 0)]
    for (sc, pol, key), d in r_.groupby(["scope", "policy", "key"], observed=True):
        iv = d.sort_values("wrong_first_abs")[["wrong_first_abs", "wrong_last_abs", "gap_wrong", "post_wrong",
                                               "missed_alert_h", "false_alert_h", "cluster"]].to_numpy()
        cur = None
        for a, b, gw, pw, ma, fa, cl in iv:
            if cur is None or a > cur["end"]:
                if cur is not None:
                    rows.append(cur)
                cur = dict(scope=sc, policy=pol, key=key, cluster=cl, start=int(a), end=int(b), windows=0,
                           wrong_h=0, missed_alert_h=0, false_alert_h=0)
            cur["end"] = max(cur["end"], int(b))
            cur["windows"] += 1
            cur["wrong_h"] += int(gw + pw)
            cur["missed_alert_h"] += int(ma)
            cur["false_alert_h"] += int(fa)
        if cur is not None:
            rows.append(cur)
    return pd.DataFrame(rows)


def episode_summary(ep, df):
    rows = []
    rnd = df[df.scenario == "random"]
    for (sc, pol), e in ep.groupby(["scope", "policy"]):
        d = rnd[(rnd.scope == sc) & (rnd.policy == pol)]
        tot_w = int((d.gap_wrong + d.post_wrong).sum())
        shown = int(((d.L + POST) - d.gap_unknown - d.post_unknown).sum())
        big = e.sort_values("wrong_h", ascending=False).iloc[0]
        keep = d[~((d.key == big.key) & (d.wrong_first_abs >= big.start) & (d.wrong_first_abs <= big.end))]
        w2 = int((keep.gap_wrong + keep.post_wrong).sum())
        rows.append(dict(scope=sc, policy=pol, episodes=len(e), series=e.key.nunique(), clusters=e.cluster.nunique(),
                         windows_with_error=int(e.windows.sum()), wrong_h_total=tot_w,
                         largest_episode_share_pct=round(100 * big.wrong_h / max(e.wrong_h.sum(), 1), 1),
                         largest_episode=f"{big.key} [{big.start}-{big.end}]",
                         missed_alert_h=int(e.missed_alert_h.sum()), false_alert_h=int(e.false_alert_h.sum()),
                         selective_risk_pct=round(100 * tot_w / max(shown, 1), 4),
                         wrong_h_per_window_excl_largest=round(w2 / max(len(keep), 1), 5),
                         wrong_h_per_window=round(tot_w / max(len(d), 1), 5)))
    return pd.DataFrame(rows)


def loo_ratios(df):
    rows = []
    rnd = df[df.scenario == "random"].assign(wrong=lambda d: d.gap_wrong + d.post_wrong,
                                             unknown=lambda d: d.gap_unknown + d.post_unknown)
    for sc, d in rnd.groupby("scope", observed=True):
        cls = d.cluster.unique()
        for num, den in ((OEM, D4C), (OEM, OKF), (OEMU, D4C)):
            vals = []
            for drop in [None] + list(cls):
                dd = d[d.cluster != drop] if drop is not None else d
                a = dd[dd.policy == num].wrong.mean()
                b = dd[dd.policy == den].wrong.mean()
                vals.append((drop, a / b if b > 0 else np.nan))
            full = vals[0][1]
            loo = np.array([v for _, v in vals[1:]], float)
            if not np.isfinite(loo).any():
                rows.append(dict(scope=sc, ratio=f"{num} / {den} (wrong h)", full=full, loo_min=np.nan, loo_max=np.nan,
                                 cluster_at_max=""))
                continue
            rows.append(dict(scope=sc, ratio=f"{num} / {den} (wrong h)", full=round(full, 4),
                             loo_min=round(np.nanmin(loo), 4), loo_max=round(np.nanmax(loo), 4),
                             cluster_at_max=str(vals[1 + int(np.nanargmax(loo))][0]) if np.isfinite(loo).any() else ""))
    return pd.DataFrame(rows)


def kfw_summary(kw, rng, B):
    rows = []
    for (sc, var, q), d in kw.groupby(["scope", "variant", "q"], observed=True):
        for design in ("all test windows", "non-overlapping (per L)"):
            dd = d
            if design.startswith("non"):
                keep = []
                for (key, L), e in d.groupby(["key", "L"], observed=True):
                    last = -10 ** 9
                    w = WARM + L + POST
                    e = e.sort_values("t")
                    for i, t in zip(e.index, e.t.to_numpy()):
                        if t >= last + w:
                            keep.append(i)
                            last = t
                dd = d.loc[keep]
            n, x = len(dd), int(dd.window_wrong.sum())
            lo, hi = clopper_pearson(x, n) if n else (np.nan, np.nan)
            blo, bhi = boot_ci(dd.assign(one=1), "window_wrong", "one", rng, B)
            rows.append(dict(scope=sc, variant=var, q=q, design=design, windows=n,
                             traj_coverage_pct=round(100 * dd.traj_covered.mean(), 2),
                             window_error_pct=round(100 * x / max(n, 1), 3), nominal_error_pct=round(100 * (1 - q), 1),
                             cp_upper_pct=round(100 * hi, 3), boot_lo_pct=round(100 * blo, 3),
                             boot_hi_pct=round(100 * bhi, 3), shown_h=round(dd.shown_h.mean(), 2)))
    by_L = (kw[kw.q == 0.9].groupby(["scope", "variant", "L"], observed=True)
            .agg(windows=("t", "size"), traj_coverage_pct=("traj_covered", "mean"),
                 window_error_pct=("window_wrong", "mean")).reset_index())
    by_L["traj_coverage_pct"] = (100 * by_L.traj_coverage_pct).round(2)
    by_L["window_error_pct"] = (100 * by_L.window_error_pct).round(3)
    return pd.DataFrame(rows), by_L


# ============================================================================ E4.6 compute
def bench(series, thr, d1, env, n_upd=100_000):
    rows = []
    rng = np.random.default_rng(SEED)
    k = K
    nxt = table(k)
    codes = side_codes(series, thr)
    codes = np.where(rng.random(len(codes)) < 0.05, 2, codes)
    seq = np.resize(codes, n_upd)
    lat = np.empty(n_upd)
    mask = 1
    for i, S in enumerate(seq):
        t0 = time.perf_counter_ns()
        mask = int(nxt[S, mask]); _ = mask_display(mask, k)
        lat[i] = time.perf_counter_ns() - t0
    rows.append(dict(item="bit-mask kernel, one sensor, one hourly update (Python)",
                     median_us=round(np.median(lat) / 1e3, 3), p95_us=round(np.percentile(lat, 95) / 1e3, 3),
                     max_us=round(lat.max() / 1e3, 3), state="1 integer, 2k = 6 bits", n=n_upd))
    # interval observer on windows of the real series
    xs = []
    for t in range(0, len(series) - 60, 30):
        xw = series[t:t + 60].copy()
        if np.isnan(xw).any():
            continue
        L = int(rng.integers(1, 25))
        xw[24:24 + L] = np.nan
        xs.append(xw)
        if len(xs) >= 300:
            break
    lat, fmax = [], 0
    tracemalloc.start()
    for xw in xs:
        t0 = time.perf_counter_ns()
        e2b.observe(xw, thr, k, d1, env, None, True)
        lat.append((time.perf_counter_ns() - t0) / len(xw))
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    lat = np.array(lat) if lat else np.array([np.nan])
    rows.append(dict(item="interval observer (hourly bound + envelope + endpoint), mean update per window",
                     median_us=round(np.median(lat) / 1e3, 2), p95_us=round(np.percentile(lat, 95) / 1e3, 2),
                     max_us=round(np.max(lat) / 1e3, 2), state=f"peak traced memory {peak / 1024:.1f} KiB",
                     n=len(xs)))
    # replay cost vs outage length
    for L in (1, 3, 6, 12, 24, 48, 96, 168):
        before = {(0, 0, 0): (-INF, INF)}
        feas = before
        for _ in range(L):
            feas = e2b._prop(feas, k, math.log1p(thr), math.log1p(thr), d1, -INF, INF)
        y0 = math.log1p(thr * 0.8)
        envL = np.r_[env, np.full(max(0, L + 2 - len(env)), env[-1])]
        ts = []
        for _ in range(200):
            t0 = time.perf_counter_ns()
            e2b._return_evidence(feas, before, 0, L, y0, math.log1p(thr * 1.2), k, math.log1p(thr),
                                 math.log1p(thr), d1, envL, None, True)
            ts.append(time.perf_counter_ns() - t0)
        rows.append(dict(item=f"return replay (endpoint evidence), outage L = {L} h", median_us=round(np.median(ts) / 1e3, 2),
                         p95_us=round(np.percentile(ts, 95) / 1e3, 2), max_us=round(np.max(ts) / 1e3, 2),
                         state=f"stores {L} hourly intervals", n=200))
    # vectorised kernel for many sensors
    for N in (10, 100, 1000, 10000):
        masks = np.ones(N, dtype=np.int64)
        S = rng.integers(0, 3, size=(200, N))
        t0 = time.perf_counter()
        for i in range(200):
            masks = nxt[S[i], masks]
        dt = (time.perf_counter() - t0) / 200
        rows.append(dict(item=f"vectorised bit-mask kernel, {N} sensors, one hourly update (NumPy)",
                         median_us=round(dt * 1e6, 2), p95_us=np.nan, max_us=np.nan,
                         state=f"{N * 8 / 1024:.1f} KiB of state (int64 per sensor)", n=200))
    df = pd.DataFrame(rows)
    df["machine"] = f"{platform.processor() or platform.machine()} | {platform.system()} | Python {platform.python_version()}"
    return df


# ============================================================================ run
def run(a_path, b_path, out, n_jobs=None, selection_csv=None, kfcp=None, boot=1000, bench_on=True):
    t0 = time.time()
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(SEED)
    kfcp = kfcp or {"A": 0.9, "B": 0.8}
    say(VERSION)
    say(f"Observer: {getattr(e2b, 'OBSERVER_VERSION', '?')}")

    say("\nE4.1 Formal verification (exhaustive) ...")
    ver = verify(out)
    for _, r_ in ver.iterrows():
        say(f"   [{'PASS' if r_.passed else 'FAIL'}] k={r_.k} {r_.check}: {r_.cases:,} cases, {r_.failures} failures"
            + (f" ({r_.note})" if r_.note else ""))

    say(f"\nReading data ... ({time.time() - t0:.0f} s)")
    sel = dict(r3.SELECTED)
    if selection_csv is not None and Path(selection_csv).exists():
        sel.update(r3.load_selection(selection_csv))
    a = r1.add_split(audit.read_mine_a(a_path))
    seg_test, seg_train = r1.series_for(a, "test"), r1.series_for(a, "train")
    ni = sr.native_intervals(a)
    grp_of = dict(zip(ni.entity_id, np.where(ni.native_interval_min == 60, "Mine A hourly (loc4)",
                                             "Mine A sub-hourly (loc1-3)")))
    gname = lambda key: grp_of.get(key.split("#")[0], "Mine A sub-hourly (loc1-3)")
    classes = ("Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")
    tr_by = {g: [s_["pm25_value"].to_numpy(float) for k_, s_ in seg_train.items() if gname(k_) == g] for g in classes}
    dA = {g: e2.deltas_from(tr_by[g], e2b.TQS) for g in classes}
    thr_cls = {g: float(np.nanquantile(np.concatenate(tr_by[g]), 0.9)) for g in classes}
    kfA, kfwA, counts = {}, {}, []
    for g in classes:
        Q, R = r3.kf_params(tr_by[g])
        kfA[g] = (Q, R, r3.kf_calibrate(tr_by[g], Q, R))
        kfwA[g], c_ = kfw_variants(tr_by[g], Q, R, rng)
        counts += [dict(scope=f"Mine A test [classQ90] / {g}", **c) for c in c_]
    med, _ = e2b.neighbour_medians(a)
    cal, _ = e2b.calibrate_spatial(seg_train, med, gname)
    xb = e2.mine_b_series(b_path)
    cut = int(0.7 * len(xb))
    thr_b = float(np.nanpercentile(xb[:cut], 90))
    dB = e2.deltas_from([xb[:cut]], e2b.TQS)
    Qb, Rb = r3.kf_params([xb[:cut]])
    kfB = (Qb, Rb, r3.kf_calibrate([xb[:cut]], Qb, Rb))
    kfwB, c_ = kfw_variants([xb[:cut]], Qb, Rb, rng)
    counts += [dict(scope="Mine B last 30%", **c) for c in c_]
    pd.DataFrame(counts).to_csv(out / "e43_calibration_counts.csv", index=False)
    say("   observer settings (from Round 2b, chosen on training windows): "
        + "; ".join(f"{k_}: q={v['q']:g}" + (f" sq={v['sq']:g}" if v['sq'] else "") for k_, v in sel.items()))
    say(f"   Observer-KF level (chosen on training data in Round 3): Mine A q={kfcp['A']:g}, Mine B q={kfcp['B']:g}")
    say(f"   confirmation tolerance = training hourly log-change bound at q={TOL_Q:g}: "
        + ", ".join(f"{g}: {dA[g][TOL_Q][0]:.3f}" for g in classes) + f", Mine B: {dB[TOL_Q][0]:.3f}")
    say(f"   thresholds: {', '.join(f'{g}: {v:.1f}' for g, v in thr_cls.items())}; Mine B {thr_b:.1f}")

    jobs = []
    for k_, s_ in seg_test.items():
        e = k_.split("#")[0]
        jobs.append(dict(key=k_, x=s_["pm25_value"].to_numpy(float), ext=e2b.ext_arrays(s_, med, cal, e),
                         cluster=e, scope="Mine A test [classQ90]", thr=thr_cls[gname(k_)], dq=dA[gname(k_)],
                         kf=kfA[gname(k_)], kfcp_q=kfcp["A"], kfw=kfwA[gname(k_)], sel=sel["classQ90"],
                         scenarios=("random", "spike_return", "stuck_return")))
    for c0 in range(cut, len(xb), 720):
        jobs.append(dict(key="MineB", x=xb, ext=None, cluster="B", block_h=BLOCK_B, scope="Mine B last 30%",
                         thr=thr_b, dq=dB, kf=kfB, kfcp_q=kfcp["B"], kfw=kfwB, sel=sel["MineB"],
                         scenarios=("random", "spike_return", "stuck_return"),
                         t_rng=(c0, min(c0 + 720, len(xb)), len(xb))))
    jobs.sort(key=lambda j: -len(j["x"]) if "t_rng" not in j else -(j["t_rng"][1] - j["t_rng"][0]))
    say(f"\nMatched windows: {len(jobs)} jobs, {n_jobs} workers ... ({time.time() - t0:.0f} s)  [slow part]")
    df, kw, chk = run_jobs(jobs, n_jobs)
    df.to_csv(out / "r4_windows.csv.gz", index=False)
    kw.to_csv(out / "r4_kfw_windows.csv.gz", index=False)
    say(f"   {len(df):,} policy-window records, {len(kw):,} KF-W audit records ({time.time() - t0:.0f} s)")

    say("\nChecks on the data (all must be 0):")
    say(f"   bit-mask EX vs published EX, differing hours: {chk['ex_mask_mismatch']}")
    say(f"   recovery limit (L >= k): windows where EX's UNKNOWN hours after the return differ from the prediction: "
        f"{chk['limit_mismatch']} of {chk['limit_windows']:,}")
    say(f"   EX wrong hours (random outages): {chk['ex_wrong']}")
    say(f"   EX-u wrong hours in corrupted-return windows where no corrupted reading was trusted: {chk['exu_wrong_clean']}")
    say(f"   integrity: constrained set outside EX's set (hours): {chk['integrity']}")
    say(f"   (evidence conflicts flagged and sent back to EX: {chk['conflicts']:,} hours)")

    # ------------------------------------------------------------------ E4.2
    say("\nE4.2 Untrusted return: wrong / UNKNOWN hours per window (cluster-bootstrap 95% CI)")
    sc_tab = summary_scenarios(df, rng, boot)
    sc_tab.to_csv(out / "e42_scenarios.csv", index=False)
    pu = paired_u(df, rng, boot)
    pu.to_csv(out / "e42_paired_untrusted.csv", index=False)
    show = sc_tab[sc_tab.policy.isin((D4C,) + OBSERVERS)]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        say(show[["scope", "scenario", "policy", "wrong_h", "wrong_lo", "wrong_hi", "unknown_h",
                  "returns_rejected_pct", "corrupt_trusted_pct"]].to_string(index=False))
        say("\n   paired change from the untrusted-return rule (-u minus published):")
        say(pu.to_string(index=False))

    # ------------------------------------------------------------------ E4.3
    say("\nE4.3 Conformal audit of window-level Kalman evidence (KF-W)")
    ks, kL = kfw_summary(kw, rng, boot)
    ks.to_csv(out / "e43_kfw_audit.csv", index=False)
    kL.to_csv(out / "e43_kfw_by_length.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        say(ks[ks.q.isin((0.8, 0.9, 0.95, 0.99))].to_string(index=False))
        cc = pd.DataFrame(counts)
        say("\n   calibration windows per outage length (variant: L=1 / 6 / 12 / 24):")
        for (sc, var), e in cc.groupby(["scope", "variant"]):
            nL = dict(zip(e.L, e.n_cal))
            say(f"   {sc} | {var}: {nL.get(1)} / {nL.get(6)} / {nL.get(12)} / {nL.get(24)}")

    # ------------------------------------------------------------------ E4.4
    say("\nE4.4 Operational metrics (random outages)")
    ops = summary_ops(df, rng, boot)
    ops.to_csv(out / "e44_operations.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        say(ops[["scope", "subset", "policy", "N_A_h", "A_N_h", "A_U_h", "missed_alert_pct", "withheld_alert_pct",
                 "false_alert_pct", "onset_delay_median_h", "onset_missed_pct", "transitions_per_window",
                 "exceedance_alert_pct"]].to_string(index=False))

    # ------------------------------------------------------------------ E4.5
    say("\nE4.5 Failure episodes (random outages)")
    ep = episodes(df[df.policy.isin(OBSERVERS + (D4C, OEM3))])
    if len(ep):                       # clock time of each episode (Mine A segments carry timestamps)
        def _ts(key, i):
            s_ = seg_test.get(key)
            return str(s_.index[int(i)]) if s_ is not None and 0 <= int(i) < len(s_) else f"hour {int(i)}"
        ep["start_time"] = [_ts(k_, i) for k_, i in zip(ep.key, ep.start)]
        ep["end_time"] = [_ts(k_, i) for k_, i in zip(ep.key, ep.end)]
    ep.to_csv(out / "e45_episodes.csv", index=False)
    es = episode_summary(ep, df) if len(ep) else pd.DataFrame()
    es.to_csv(out / "e45_episode_summary.csv", index=False)
    lr = loo_ratios(df)
    lr.to_csv(out / "e45_loo.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        if len(es):
            say(es.to_string(index=False))
        say(lr.to_string(index=False))

    # ------------------------------------------------------------------ E4.6
    if bench_on:
        say(f"\nE4.6 Compute (single core, this machine) ... ({time.time() - t0:.0f} s)")
        b = bench(xb[cut:], thr_b, dB[sel["MineB"]["q"]][0], dB[sel["MineB"]["q"]][1])
        b.to_csv(out / "e46_compute.csv", index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90):
            say(b.drop(columns="machine").to_string(index=False))
            say(f"   machine: {b.machine.iloc[0]}")

    say(f"\nDone in {time.time() - t0:.0f} s. Outputs in {out}")
    (out / "r4_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    return df, kw
