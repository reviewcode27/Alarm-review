#!/usr/bin/env python3
"""Revision 1 - Round 2b: evidence-constrained state recovery (ablation) and the two-tier output.

Builds on Round 2a (r1_round2_e2.py). Same matched windows, same reference (the alert on unmasked data), u = 0.

Observers (all track the SET of alert states (h, up, down) the uninterrupted alert can be in):
  EX     no assumption                                                    -> VERIFIED states
  EXe    + temporal evidence: hourly change bound and total-change envelope from the last reading (Round 2a)
  EXb    + endpoint evidence: when the sensor returns, every missing hour is re-checked against BOTH the last
           reading before and the first reading after the outage, and the state set is recomputed
           (used only from the return on; decisions shown during the outage are never revised)
  EXs    EX + spatial evidence only: the missing sensor's value lies in [neighbour median x offset range], the
           range calibrated per sensor on training hours (log scale; needs >= 2 neighbours reporting)
  EXf    temporal + endpoint + spatial (the full method)
  Two-tier output: VERIFIED if EX is certain, CONDITIONAL if only the constrained observer is certain, else UNKNOWN
  Each constrained family is run over a grid of training quantiles; the setting is chosen on TRAINING windows by a
  fixed rule (fewest wrong hours with UNKNOWN <= D4C) and then reported on held-out windows (Mine A test rows,
  Mine B last 30%).
If constraints exclude every state, the observer falls back to the unconstrained step (counted as a violation).
Return confirmation (all constrained observers): the first reading after an outage is used as evidence about the
gap only once the next reading agrees with it within the hourly bound; until then the return hour is stepped from
the forward set alone (a transient spike or a stale buffered value is never used to reinterpret the gap).

Checks printed at the top (all must be 0):
  - wrong VERIFIED hours (EX soundness)
  - windows with a wrong hour for EXe/EXb/EXs/EXf in which the true hidden trajectory satisfied every constraint
    (Theorem 4: a constrained observer can only be wrong when its assumption is broken)
Also: spatial calibration and informativeness per sensor, and whether neighbours are present during REAL gaps.

Jupyter (needs r1_round2_e2.py, r1_round1.py, r1_data_audit.py, r0b_sampling_rate.py in revision1):
    import importlib, r1_round2b_evidence as e2b
    importlib.reload(e2b)
    e2b.run(MINE_A, MINE_B, OUT / "r2b_evidence", n_jobs=8)
"""
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import r1_round2_e2 as e2
import r1_round1 as r1
import r1_data_audit as audit
import r0b_sampling_rate as sr
from r1_round2_e2 import step, ABOVE, BELOW, WARM, POST, K, S, TAU, LENGTHS, STRIDE, Q_MAIN

TQS = (0.9, 0.95, 0.99, 0.999)        # temporal bound quantiles (calibrated on training data)
SPATIAL_QS = (0.95, 0.99, 0.999)      # spatial offset-range quantiles (calibrated on training data)
MIN_CAL_H = 200
INF = float("inf")
OBSERVER_VERSION = "v4 (2026-12-05): falsification latch (latch=False = v3: plausibility gate + return confirmation)"
EPS = 1e-9   # log-scale tolerance: a reading a hair below the threshold can round to the threshold in log1p;
             # widening every comparison by EPS keeps both sides admissible there (more cautious, still sound)
log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


# ============================================================================ observer
def _prop(feas, k, tA, tB, delta, lo_c, hi_c):
    """One missing hour: every admissible side, intervals intersected with [lo_c, hi_c] (log1p scale)."""
    new = {}
    for z, (lo, hi) in feas.items():
        a, b = (-INF, INF) if delta is None else (max(lo - delta - EPS, 0.0), hi + delta + EPS)
        a, b = max(a, lo_c - EPS), min(b, hi_c + EPS)
        if a > b:
            continue
        for side, l2, h2, ok in ((ABOVE, max(a, tA - EPS), b, b >= tA - EPS), (BELOW, a, min(b, tB + EPS), a <= tB + EPS)):
            if not ok:
                continue
            z2 = step(z, side, k)
            if z2 in new:
                new[z2] = (min(new[z2][0], l2), max(new[z2][1], h2))
            else:
                new[z2] = (l2, h2)
    return new


def _free(feas, k):
    out = {}
    for z in feas:
        for side in (ABOVE, BELOW):
            out[step(z, side, k)] = (-INF, INF)
    return out


def _return_evidence(feas, before, g0, j, y0, y, k, tA, tB, delta, env, ext, endpoint):
    """State set at a returning reading y after j missing hours, pruned by the evidence that reading gives about
    the gap (hourly bound, envelope and, with endpoint=True, the backward pass). Returns (keep, violations)."""
    viol = 0
    base = feas
    # plausibility gate: the returning reading is used as endpoint evidence only if it is itself consistent with
    # the forward envelope
    plausible = env is None or y0 is None or abs(y - y0) <= env[min(j + 1, len(env) - 1)] + EPS
    if endpoint and env is not None and y0 is not None and plausible:
        F = before
        for m in range(1, j + 1):
            h_ = g0 + m - 1
            ef, eb = env[min(m, len(env) - 1)], env[min(j + 1 - m, len(env) - 1)]
            lo_c, hi_c = max(y0 - ef, y - eb), min(y0 + ef, y + eb)
            if ext is not None:
                lo_c, hi_c = max(lo_c, ext[0][h_]), min(hi_c, ext[1][h_])
            F = _prop(F, k, tA, tB, delta, lo_c, hi_c) if lo_c <= hi_c + 2 * EPS else {}
            if not F:
                break
        if F:
            base = F
        else:
            viol += 1
    keep = base
    if delta is not None:
        keep = {z: iv for z, iv in base.items() if iv[0] - delta - EPS <= y <= iv[1] + delta + EPS}
    if env is not None and y0 is not None and abs(y - y0) > env[min(j + 1, len(env) - 1)] + EPS:
        keep = {}
    if not keep:
        viol += 1
        keep = feas          # fall back to the forward set, never to the endpoint-recomputed one
    return keep, viol


def observe(x, thr, k=K, delta=None, env=None, ext=None, endpoint=False, confirm=True, stats=None, latch=True):
    """Returns (display 0/1/2, violations). ext = (lo_arr, hi_arr) spatial interval per hour (log1p), or None.
    confirm=True: the first reading after an outage is used as evidence about the gap (hourly bound, envelope,
    backward pass) only once the next reading agrees with it (|y_next - y_return| <= delta). Until then the
    return hour is stepped from the forward set alone. The display at the return hour is never revised; the
    confirmed evidence takes effect from the next hour on. A transient spike or a stale value at the return is
    then never used to reinterpret the gap. stats (dict, optional) counts confirmed / rejected returns and
    falsified outages.
    latch=True (v4, Round 4.2): evidence that is contradicted during an outage is FALSIFIED for that outage -
    (a) the evidence-constrained forward set becomes empty, or (b) the confirmed returning reading contradicts
    it (outside the forward envelope, no state consistent with the hourly bound, or an empty backward pass).
    The observer then replaces its set by the exact observer's set (no evidence), uses no evidence for the rest
    of that outage, and counts the outage in stats["falsified"]. Sound whenever the trusted readings are correct,
    whether or not the evidence holds. latch=False reproduces v3 exactly (fallback to the unconstrained step from
    the constrained set, or to the forward set at the return)."""
    x = np.asarray(x, float)
    tA = tB = math.log1p(thr)
    uses_evidence = delta is not None or env is not None
    feas = {(0, 0, 0): (-INF, INF)}
    exs = {(0, 0, 0)}
    out = np.zeros(len(x), dtype=int)
    viol, y0, j, before, g0 = 0, None, 0, None, 0
    pend = None
    latched = False
    if stats is not None:
        stats.setdefault("falsified", 0)
    for i, v in enumerate(x):
        if np.isnan(v):
            pend = None              # no next reading to confirm the return: the forward-only set stands
            if j == 0:
                before, g0 = feas, i
                latched = False
            j += 1
            exs = {step(z, s_, k) for z in exs for s_ in (ABOVE, BELOW)}
            if latched:
                new = {z: (-INF, INF) for z in exs}
            else:
                lo_c, hi_c = -INF, INF
                if env is not None and y0 is not None:
                    e_ = env[min(j, len(env) - 1)]
                    lo_c, hi_c = y0 - e_, y0 + e_
                if ext is not None:
                    lo_c, hi_c = max(lo_c, ext[0][i]), min(hi_c, ext[1][i])
                new = _prop(feas, k, tA, tB, delta, lo_c, hi_c)
                if not new:
                    viol += 1
                    if latch:
                        latched = True
                        if stats is not None:
                            stats["falsified"] += 1
                        new = {z: (-INF, INF) for z in exs}
                    else:
                        new = _free(feas, k)
        else:
            y = math.log1p(max(v, 0.0))
            side = ABOVE if v >= thr else BELOW
            if j > 0 and uses_evidence and confirm:
                pend = (feas, before, g0, j, y0, y, side, exs, latched)
                keep = feas
            elif j > 0 and uses_evidence:
                if latch and latched:
                    keep = {z: (-INF, INF) for z in exs}
                else:
                    keep, nv = _return_evidence(feas, before, g0, j, y0, y, k, tA, tB, delta, env, ext, endpoint)
                    viol += nv
                    if latch and nv:
                        keep = {z: (-INF, INF) for z in exs}
                        if stats is not None:
                            stats["falsified"] += 1
            else:
                if pend is not None:
                    fw, b_, g_, j_, y0_, yr, sr, ex_p, lat_p = pend
                    if delta is None or abs(y - yr) <= delta + EPS:
                        if latch and lat_p:
                            kp = {z: (-INF, INF) for z in ex_p}
                        else:
                            kp, nv = _return_evidence(fw, b_, g_, j_, y0_, yr, k, tA, tB, delta, env, ext, endpoint)
                            viol += nv
                            if latch and nv:
                                kp = {z: (-INF, INF) for z in ex_p}
                                if stats is not None:
                                    stats["falsified"] += 1
                        feas = {step(z, sr, k): (yr, yr) for z in kp}
                        if stats is not None:
                            stats["confirmed"] = stats.get("confirmed", 0) + 1
                    elif stats is not None:
                        stats["rejected"] = stats.get("rejected", 0) + 1
                    pend = None
                keep = feas
            new = {step(z, side, k): (y, y) for z in keep}
            exs = {step(z, side, k) for z in exs}
            y0, j = y, 0
        feas = new
        hs = {z[0] for z in feas}
        out[i] = hs.pop() if len(hs) == 1 else 2
    return out, viol


def excluded(yc, L, delta, env, ext_w, endpoint):
    """Does the TRUE hidden trajectory break any constraint the observer used? (log1p scale, window coords)"""
    y0, yr = yc[WARM - 1], yc[WARM + L]
    for m in range(1, L + 2):                       # gap hours and the return step
        t = WARM - 1 + m
        if delta is not None and abs(yc[t] - yc[t - 1]) > delta + 1e-12:
            return True
        if env is not None and abs(yc[t] - y0) > env[min(m, len(env) - 1)] + 1e-12:
            return True
        if m <= L:
            if endpoint and env is not None and abs(yc[t] - yr) > env[min(L + 1 - m, len(env) - 1)] + 1e-12:
                return True
            if ext_w is not None and not (ext_w[0][t] - 1e-12 <= yc[t] <= ext_w[1][t] + 1e-12):
                return True
    return False


# ============================================================================ windows
def worker(args):
    key, x, ext_by_q, cluster, group, scope, thr, dq, k, lengths, stride = args
    base = {n: f for n, f in e2.policies(thr, k, {}).items()
            if n in ("D2 timer", "D4 hold", "D4C contradiction-only", "D4R re-confirm")}
    variants = {"EX exact": dict()}
    for q in TQS:
        d1, env = dq[q]
        variants[f"EXe q={q:g}"] = dict(delta=d1, env=env)
        variants[f"EXb q={q:g}"] = dict(delta=d1, env=env, endpoint=True)
    if ext_by_q:
        for sq in SPATIAL_QS:
            variants[f"EXs sq={sq:g}"] = dict(ext=sq)
            for q in TQS:
                d1, env = dq[q]
                variants[f"EXf q={q:g} sq={sq:g}"] = dict(delta=d1, env=env, endpoint=True, ext=sq)
    n = len(x)
    cs = np.r_[0, np.cumsum(~np.isnan(x))]
    rec = []
    chk = dict(verified_wrong=0, wrong_without_violation=0)
    for L in lengths:
        w = WARM + L + POST
        for t in range(0, n - w + 1, stride):
            if cs[t + w] - cs[t] != w:
                continue
            xc = x[t:t + w]
            yc = np.log1p(np.clip(xc, 0, None))
            ref = e2.alarm_with_quality(xc, thr, 0.0, k, S, gap="reset", flag=None)
            y = xc.copy()
            y[WARM:WARM + L] = np.nan
            g, q_ = slice(WARM, WARM + L), slice(WARM + L, w)
            s0 = int(ref[WARM - 1])
            contra = int((xc[WARM + L] >= thr) != (s0 == 1))
            spatial_decides = 0
            if ext_by_q:
                lo_a, hi_a = ext_by_q[SPATIAL_QS[-1]]
                tA = math.log1p(thr)
                lo_w, hi_w = lo_a[t + WARM:t + WARM + L], hi_a[t + WARM:t + WARM + L]
                spatial_decides = int(((hi_w < tA) | (lo_w >= tA)).sum())
            disp = {nm: (f(y)[0], 0, 0) for nm, f in base.items()}
            for nm, kw in variants.items():
                ext_w = None
                if "ext" in kw:
                    lo_a, hi_a = ext_by_q[kw["ext"]]
                    ext_w = (lo_a[t:t + w], hi_a[t:t + w])
                d, viol = observe(y, thr, k, kw.get("delta"), kw.get("env"), ext_w, kw.get("endpoint", False))
                exc = excluded(yc, L, kw.get("delta"), kw.get("env"), ext_w, kw.get("endpoint", False)) if kw else False
                disp[nm] = (d, viol, int(exc))
            dex = disp["EX exact"][0][WARM:]
            rw = ref[WARM:]
            for nm, (d, viol, exc) in disp.items():
                wrong_g = int(((d[g] != 2) & (d[g] != ref[g])).sum())
                wrong_p = int(((d[q_] != 2) & (d[q_] != ref[q_])).sum())
                nonu = np.where(d[q_] != 2)[0]
                r = dict(scope=scope, group=group, cluster=cluster, L=L, policy=nm, s0=s0, contradicts=contra,
                         first_wrong=int(d[WARM + L] != 2 and d[WARM + L] != ref[WARM + L]),
                         gap_wrong=wrong_g, post_wrong=wrong_p,
                         gap_unknown=int((d[g] == 2).sum()), post_unknown=int((d[q_] == 2).sum()),
                         withheld_alert=int(((ref[WARM:] == 1) & (d[WARM:] == 2)).sum()),
                         wait=int(nonu[0]) if len(nonu) else POST, violations=viol, excluded=exc,
                         spatial_decides_h=spatial_decides)
                if nm[:3] in ("EXe", "EXb", "EXs", "EXf"):
                    dv = d[WARM:]
                    tier = np.where(dex != 2, dex, dv)            # VERIFIED if EX is certain, else this variant
                    cond = (dex == 2) & (dv != 2)
                    r.update(verified_h=int((dex != 2).sum()), conditional_h=int(cond.sum()),
                             conditional_wrong_h=int((cond & (dv != rw)).sum()),
                             tier_unknown_h=int((tier == 2).sum()), tier_wrong_h=int(((tier != 2) & (tier != rw)).sum()))
                    if (wrong_g + wrong_p) > 0 and not exc:
                        chk["wrong_without_violation"] += 1
                if nm == "EX exact":
                    chk["verified_wrong"] += wrong_g + wrong_p
                rec.append(r)
    df = pd.DataFrame(rec)
    for c in df.columns:
        if df[c].dtype.kind in "iu":
            df[c] = pd.to_numeric(df[c], downcast="integer")
    for c in ("scope", "group", "cluster", "policy"):
        if c in df:
            df[c] = df[c].astype("category")
    return df, chk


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
    chk = dict(verified_wrong=0, wrong_without_violation=0)
    for _, c in res:
        for kk in chk:
            chk[kk] += c[kk]
    df = pd.concat([r for r, _ in res if len(r)], ignore_index=True)
    for c in ("scope", "group", "cluster", "policy"):
        df[c] = df[c].astype(str).astype("category")
    return df, chk


# ============================================================================ spatial evidence
def neighbour_medians(a):
    h_all = audit.hourly(a, drop_excluded=False, min_count=1)
    panel = pd.DataFrame({e: h["pm25_value"] for e, h in h_all.items()})
    loc_of = a.drop_duplicates("entity_id").set_index("entity_id")["location_id"].astype(str).to_dict()
    med, n_nb = {}, {}
    for e in panel.columns:
        peers = [p for p in panel.columns if p != e and loc_of[p] == loc_of[e]]
        P = panel[peers]
        cnt = P.notna().sum(axis=1)
        med[e] = P.median(axis=1).where(cnt >= 2)
        n_nb[e] = cnt
    return med, n_nb


def calibrate_spatial(seg_train, med, gname):
    """Per-sensor log residual quantiles r = log1p(x) - log1p(neighbour median) on training hours."""
    res = {}
    for k_, s in seg_train.items():
        e = k_.split("#")[0]
        m = med[e].reindex(s.index)
        r = np.log1p(s["pm25_value"].clip(lower=0)) - np.log1p(m.clip(lower=0))
        res.setdefault(e, []).append(r.dropna().to_numpy())
    res = {e: np.concatenate(v) for e, v in res.items()}
    pooled = {}
    for e, v in res.items():
        pooled.setdefault(gname(e), []).append(v)
    pooled = {g: np.concatenate(v) for g, v in pooled.items()}
    cal, rows = {}, []
    for e in med:
        v = res.get(e, np.array([]))
        src = "sensor" if len(v) >= MIN_CAL_H else "class (too few sensor hours)"
        vv = v if len(v) >= MIN_CAL_H else pooled.get(gname(e), np.array([]))
        if len(vv) < MIN_CAL_H:
            continue
        cal[e] = {q: (float(np.quantile(vv, (1 - q) / 2)), float(np.quantile(vv, 1 - (1 - q) / 2))) for q in SPATIAL_QS}
        rows.append(dict(entity_id=e, group=gname(e), train_hours_with_neighbours=len(v), source=src,
                         median_ratio=round(math.exp(np.median(vv)), 3),
                         **{f"ratio_range_q{q:g}": f"{math.exp(cal[e][q][0]):.2f}-{math.exp(cal[e][q][1]):.2f}"
                            for q in SPATIAL_QS}))
    return cal, pd.DataFrame(rows)


def ext_arrays(seg, med, cal, e):
    if e not in cal:
        return None
    m = np.log1p(med[e].reindex(seg.index).clip(lower=0).to_numpy(float))
    out = {}
    for q, (rlo, rhi) in cal[e].items():
        lo = np.where(np.isnan(m), -INF, m + rlo)
        hi = np.where(np.isnan(m), INF, m + rhi)
        out[q] = (lo, hi)
    return out


def real_gap_neighbours(seg_all, n_nb, gname):
    rows = []
    for k_, s in seg_all.items():
        e = k_.split("#")[0]
        x = s["pm25_value"].to_numpy(float)
        nb = n_nb[e].reindex(s.index).fillna(0).to_numpy()
        st, en = audit.runs(np.isnan(x))
        for a_, b_ in zip(st, en):
            if a_ == 0 or b_ >= len(x):
                continue
            L = b_ - a_
            rows.append(dict(group=gname(e), gap_class="1-2 h" if L <= 2 else (f"3-{S} h" if L <= S else f">{S} h"),
                             gap_h=L, hours_with_2plus_neighbours=int((nb[a_:b_] >= 2).sum())))
    d = pd.DataFrame(rows)
    t = d.groupby(["group", "gap_class"]).agg(gaps=("gap_h", "size"), gap_hours=("gap_h", "sum"),
                                              covered=("hours_with_2plus_neighbours", "sum")).reset_index()
    t["share_gap_hours_with_neighbours_pct"] = (100 * t.covered / t.gap_hours).round(1)
    return t.drop(columns="covered")


# ============================================================================ summaries
def tier_table(df, chosen):
    """Two-tier output for the selected variant per scope: share of outage + 12 h hours that are VERIFIED,
    CONDITIONAL or UNKNOWN, and how often CONDITIONAL hours were wrong."""
    rows = []
    for sc, pol in chosen.items():
        d = df[(df.scope.astype(str) == sc) & (df.policy.astype(str) == pol)]
        if d.empty:
            continue
        v, c, cw, u, tw = (int(d[k].sum()) for k in ("verified_h", "conditional_h", "conditional_wrong_h",
                                                     "tier_unknown_h", "tier_wrong_h"))
        tot = max(v + c + u, 1)
        rows.append(dict(scope=sc, conditional_from=pol, windows=len(d), verified_pct=round(100 * v / tot, 1),
                         conditional_pct=round(100 * c / tot, 1), unknown_pct=round(100 * u / tot, 1),
                         conditional_wrong_pct=round(100 * cw / max(c, 1), 2), wrong_h_per_window=round(tw / len(d), 4),
                         unknown_h_per_window=round(u / len(d), 3)))
    return pd.DataFrame(rows)


def select(by_scope, pairs):
    """Pre-specified rule, applied on TRAINING windows only: among the q settings of each family, take the one with
    the fewest wrong hours whose UNKNOWN hours do not exceed D4C's; if none qualifies, the least UNKNOWN.
    pairs: [(train_scope, [eval scopes])]. Returns (table, {eval_scope: chosen full-method policy})."""
    rows, chosen = [], {}
    for tr, evs in pairs:
        d = by_scope[by_scope.scope.astype(str) == tr].set_index("policy")
        if "D4C contradiction-only" not in d.index:
            continue
        u0 = d.loc["D4C contradiction-only", "unknown_h"]
        for fam in ("EXe", "EXb", "EXs", "EXf"):
            c = d[d.index.astype(str).str.startswith(fam)]
            if c.empty:
                continue
            ok = c[c.unknown_h <= u0]
            pick = (ok.sort_values(["wrong_h", "unknown_h"]) if len(ok) else c.sort_values("unknown_h")).index[0]
            for ev in [tr] + evs:
                e_ = by_scope[(by_scope.scope.astype(str) == ev) & (by_scope.policy.astype(str).isin([pick, "D4C contradiction-only", "D4R re-confirm"]))]
                for _, r in e_.iterrows():
                    rows.append(dict(selected_on=tr, family=fam, selected=pick, evaluated_on=ev, policy=r.policy,
                                     wrong_h=r.wrong_h, wrong_lo=r.wrong_lo, wrong_hi=r.wrong_hi, unknown_h=r.unknown_h,
                                     first_wrong_pct=r.first_wrong_pct))
            if fam == "EXf" or (fam == "EXb" and not d.index.astype(str).str.startswith("EXf").any()):
                for ev in evs:
                    chosen[ev] = pick
    t = pd.DataFrame(rows).drop_duplicates(["selected_on", "family", "evaluated_on", "policy"])
    return t, chosen


def exclusion_table(df):
    d = df[df.policy.astype(str).str[:3].isin(["EXe", "EXb", "EXs", "EXf"])]
    d = d.assign(wrong=(d.gap_wrong + d.post_wrong) > 0)
    return d.groupby(["scope", "policy"], observed=True).agg(
        windows=("L", "size"), true_trajectory_excluded_pct=("excluded", lambda v: round(100 * v.mean(), 3)),
        windows_with_wrong_pct=("wrong", lambda v: round(100 * v.mean(), 3)),
        detected_violation_pct=("violations", lambda v: round(100 * (v > 0).mean(), 3))).reset_index()


def burden(series_ext, thr_of, dq_of, scope):
    """UNKNOWN share on the RECORDED series (real gaps, nothing masked) for every observer."""
    rows = {}
    for key, (x, ext_by_q, grp) in series_ext.items():
        thr, dq = thr_of[grp], dq_of[grp]
        v = ~np.isnan(x)
        pols = {n: (lambda f_: (lambda: f_(x)[0]))(f) for n, f in e2.policies(thr, K, {}).items()
                if n in ("D4 hold", "D4C contradiction-only", "D4R re-confirm")}
        pols["EX exact"] = lambda: observe(x, thr, K)[0]
        for q in TQS:
            pols[f"EXe q={q:g}"] = (lambda qq: (lambda: observe(x, thr, K, dq[qq][0], dq[qq][1])[0]))(q)
            pols[f"EXb q={q:g}"] = (lambda qq: (lambda: observe(x, thr, K, dq[qq][0], dq[qq][1], None, True)[0]))(q)
            if ext_by_q:
                for sq in SPATIAL_QS:
                    pols[f"EXf q={q:g} sq={sq:g}"] = (lambda qq, ss: (lambda: observe(x, thr, K, dq[qq][0], dq[qq][1],
                                                                                    ext_by_q[ss], True)[0]))(q, sq)
        for nm, f in pols.items():
            d = f()
            a = rows.setdefault(nm, [0, 0, 0])
            a[0] += len(x); a[1] += int((d == 2).sum()); a[2] += int(((d == 2) & v).sum())
    return pd.DataFrame([dict(scope=scope, policy=n, hours=a[0], unknown_pct_all_hours=round(100 * a[1] / a[0], 2),
                              unknown_pct_while_data_present=round(100 * a[2] / a[0], 2)) for n, a in rows.items()])


def figure(by_scope, chosen, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    scopes = [s for s in ("Mine A test [classQ90]", "Mine A test [tau49]", "Mine B last 30%") if s in set(by_scope.scope.astype(str))]
    cols = {"D": "#455a64", "EX ": "#000000", "EXe": "#1565c0", "EXb": "#2e7d32", "EXs": "#ef6c00", "EXf": "#c62828"}
    fig, ax = plt.subplots(1, len(scopes), figsize=(3.6 * len(scopes), 3.1))
    ax = np.atleast_1d(ax)
    for a_, sc in zip(ax, scopes):
        d = by_scope[by_scope.scope.astype(str) == sc]
        for _, r in d.iterrows():
            nm = str(r.policy)
            fam = "D" if nm.startswith("D") else ("EX " if nm.startswith("EX exact") else nm[:3])
            mk = "*" if chosen.get(sc) == nm else "o"
            a_.plot(r.unknown_h, r.wrong_h, mk, ms=8 if mk == "*" else 3.5, color=cols[fam], alpha=0.9)
            if nm.startswith("D") or nm.startswith("EX exact") or mk == "*":
                a_.annotate(nm.split()[0], (r.unknown_h, r.wrong_h), xytext=(3, 3), textcoords="offset points", fontsize=6)
        for fam, c in cols.items():
            a_.plot([], [], "o", color=c, label={"D": "existing (D2-D4R)", "EX ": "EX"}.get(fam, fam))
        a_.set_yscale("symlog", linthresh=1e-3)
        a_.set(xlabel="UNKNOWN h per outage (outage + 12 h)", ylabel="wrong h per outage", title=sc)
        a_.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "e2b_frontier.png", dpi=200)
    fig.savefig(out / "e2b_frontier.pdf")
    plt.close(fig)


# ============================================================================ main
def run(a_path, b_path, out, n_jobs=None, save_windows=False):
    t0 = time.time()
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)

    say(f"Observer: {OBSERVER_VERSION}")
    say("Reading data ...")
    a = r1.add_split(audit.read_mine_a(a_path))
    seg_all, seg_test, seg_train = r1.series_for(a, "all"), r1.series_for(a, "test"), r1.series_for(a, "train")
    ni = sr.native_intervals(a)
    grp_of = dict(zip(ni.entity_id, np.where(ni.native_interval_min == 60, "Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")))
    gname = lambda key: grp_of.get(key.split("#")[0], "Mine A sub-hourly (loc1-3)")
    classes = ("Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")
    dA = {g: e2.deltas_from([s_["pm25_value"].to_numpy(float) for k_, s_ in seg_train.items() if gname(k_) == g], TQS)
          for g in classes}
    thr_cls = {g: float(np.nanquantile(np.concatenate([s_["pm25_value"].to_numpy(float) for k_, s_ in seg_train.items()
                                                       if gname(k_) == g]), 0.9)) for g in classes}
    THR_SETS = {"tau49": {g: TAU for g in classes}, "classQ90": thr_cls}

    say(f"Spatial evidence: neighbour medians and per-sensor calibration ... ({time.time() - t0:.0f} s)")
    med, n_nb = neighbour_medians(a)
    cal, cal_t = calibrate_spatial(seg_train, med, gname)
    cal_t.to_csv(out / "e2b_spatial_calibration.csv", index=False)
    say("   sensor / neighbour-median ratio ranges (training hours):")
    say("   " + cal_t.to_string(index=False).replace("\n", "\n   "))
    rg = real_gap_neighbours(seg_all, n_nb, gname)
    rg.to_csv(out / "e2b_real_gap_neighbour_availability.csv", index=False)
    say("   are neighbours reporting during REAL gaps?")
    say("   " + rg.to_string(index=False).replace("\n", "\n   "))

    jobs = []
    for tn, ts in THR_SETS.items():
        for scope_name, seg in (("Mine A train", seg_train), ("Mine A test", seg_test), ("Mine A all", seg_all)):
            for k_, s_ in seg.items():
                e = k_.split("#")[0]
                jobs.append((k_, s_["pm25_value"].to_numpy(float), ext_arrays(s_, med, cal, e), e, gname(k_),
                             f"{scope_name} [{tn}]", ts[gname(k_)], dA[gname(k_)], K, LENGTHS, STRIDE))
    xb = e2.mine_b_series(b_path)
    cut = int(0.7 * len(xb))
    thr_b, thr_b70 = float(np.nanpercentile(xb, 90)), float(np.nanpercentile(xb[:cut], 90))
    dB = e2.deltas_from([xb[:cut]], TQS)
    Xb = {f"B{i}#0": xb[i * 720:(i + 1) * 720] for i in range(len(xb) // 720)}
    for k_, x in Xb.items():
        i = int(k_[1:].split("#")[0])
        if (i + 1) * 720 <= cut:
            jobs.append((k_, x, None, k_, "Mine B", "Mine B first 70%", thr_b70, dB, K, LENGTHS, STRIDE))
        if i * 720 >= cut:
            jobs.append((k_, x, None, k_, "Mine B", "Mine B last 30%", thr_b70, dB, K, LENGTHS, STRIDE))
        jobs.append((k_, x, None, k_, "Mine B", "Mine B all", thr_b, dB, K, LENGTHS, STRIDE))
    jobs.sort(key=lambda j: -len(j[1]))           # long series first: better load balance
    say(f"\nMatched windows: {len(jobs)} series, {n_jobs} workers ... ({time.time() - t0:.0f} s)  [slow part]")
    df, chk = run_jobs(jobs, n_jobs)
    if save_windows:
        df.to_csv(out / "e2b_windows.csv.gz", index=False)
    say(f"   {len(df):,} records ({time.time() - t0:.0f} s)")
    say("\nChecks (all must be 0):")
    say(f"   wrong VERIFIED (EX) hours:                                         {chk['verified_wrong']}")
    say(f"   windows with a wrong constrained state but no broken assumption:    {chk['wrong_without_violation']}")

    by_scope = e2.summarize(df, by=("scope", "policy"))
    by_band = e2.summarize(df, by=("scope", "L_band", "policy"))
    by_grp = e2.summarize(df[df.scope.astype(str).str.startswith("Mine A test")], by=("scope", "group", "policy"))
    pairs = [(f"Mine A train [{t}]", [f"Mine A test [{t}]", f"Mine A all [{t}]"]) for t in THR_SETS]
    pairs.append(("Mine B first 70%", ["Mine B last 30%"]))
    sel, chosen = select(by_scope, pairs)
    tiers, excl = tier_table(df, chosen), exclusion_table(df)
    sp = (df[df.policy.astype(str) == "EX exact"].groupby(["scope", "group"], observed=True)
          .agg(outage_hours=("L", "sum"), spatially_decided_hours=("spatial_decides_h", "sum")).reset_index())
    sp["spatially_decided_pct"] = (100 * sp.spatially_decided_hours / sp.outage_hours.clip(lower=1)).round(1)
    for nm, t in (("e2b_by_scope", by_scope), ("e2b_by_band", by_band), ("e2b_test_by_sensor_class", by_grp),
                  ("e2b_selection", sel), ("e2b_two_tier", tiers), ("e2b_theorem4_exclusion", excl),
                  ("e2b_spatial_informativeness", sp)):
        t.to_csv(out / f"{nm}.csv", index=False)

    say("\nSelection on TRAINING windows (rule: fewest wrong hours with UNKNOWN <= D4C), then held-out results:")
    say("   " + sel.to_string(index=False).replace("\n", "\n   "))
    say("\nTwo-tier output of the selected full method (VERIFIED by EX, otherwise CONDITIONAL, otherwise UNKNOWN):")
    say("   " + tiers.to_string(index=False).replace("\n", "\n   "))
    say("\nTheorem 4 check (true trajectory broke an assumption vs windows with a wrong state):")
    say("   " + excl.to_string(index=False).replace("\n", "\n   "))
    say("\nShare of masked hours where spatial evidence alone decides the side of the threshold:")
    say("   " + sp.to_string(index=False).replace("\n", "\n   "))
    cols = ["policy", "windows", "wrong_h", "wrong_lo", "wrong_hi", "unknown_h", "post_unknown_h", "first_wrong_pct",
            "withheld_alert_h", "bound_violation_pct"]
    for sc in [f"Mine A test [{t}]" for t in THR_SETS] + ["Mine B last 30%"]:
        say(f"\n{sc}: full ablation (per outage window, outage + 12 h)")
        say("   " + by_scope[by_scope.scope.astype(str) == sc][cols].to_string(index=False).replace("\n", "\n   "))

    say(f"\nOperator burden on the recorded series (real gaps) ... ({time.time() - t0:.0f} s)")
    Bd = []
    for tn, ts in THR_SETS.items():
        ser = {k_: (s_["pm25_value"].to_numpy(float), ext_arrays(s_, med, cal, k_.split("#")[0]), gname(k_))
               for k_, s_ in seg_all.items()}
        for g_ in classes:
            Bd.append(burden({k_: v for k_, v in ser.items() if v[2] == g_}, ts, dA, f"{g_} [{tn}]"))
    Bd.append(burden({"B#0": (xb, None, "Mine B")}, {"Mine B": thr_b}, {"Mine B": dB}, "Mine B"))
    Bd = pd.concat(Bd)
    Bd.to_csv(out / "e2b_operator_burden.csv", index=False)
    keep = Bd[Bd.policy.isin(["D4 hold", "D4C contradiction-only", "D4R re-confirm", "EX exact"] + list(set(chosen.values())))]
    say("   " + keep.to_string(index=False).replace("\n", "\n   "))

    figure(by_scope, chosen, out)
    (out / "r2b_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    say(f"\nDone in {time.time() - t0:.0f} s. Upload the folder: {out.resolve()}")
