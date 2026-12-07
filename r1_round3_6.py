#!/usr/bin/env python3
"""Revision 1 - Round 3.6: is the set-based observer what makes the difference?

Same matched windows and reference as Rounds 3 / 3.5 (24 h warm-up, outage L = 1..24, 12 h after), held-out
scopes Mine A test [classQ90] and Mine B last 30% (tau49 optional). Evidence sources give, for every missing hour,
an interval of admissible log1p(PM2.5) values; ARCHITECTURES turn that evidence into a displayed state.

Evidence (each with a coverage knob q; all calibrated on TRAINING data only)
  KF        Kalman local level, split-conformal radius per hours-since-reading (marginal, as Round 3)
  KF-W      same Kalman, radius calibrated so the WHOLE gap is covered with probability q (window-level conformal:
            q-quantile, per outage length, of max over the gap of |y - centre| / sd)
  SAITS     SAITS that sees only past readings (online), split-conformal radius per hour (as Round 3.5);
            fit on 80% of the training data, calibrated on the other 20%
  SAITS-W   same SAITS, window-level conformal radius (half of the calibration windows fix the per-hour scale,
            the other half the window quantile)
  Ours      calibrated hourly bound + envelope + endpoint + neighbour interval (Round 2b), q path at the
            pre-specified neighbour setting, now q = 0.5 ... 0.999 (pre-specified sensitivity grid, part E)

Architectures (Part A: does the observer matter, with IDENTICAL evidence?)
  Point      alarm on the point estimate (centre), never UNKNOWN                                   (B1)
  Instant    alarm on the point estimate; UNKNOWN at a missing hour whose interval straddles the threshold (B2)
  Freeze     persistence counters on the interval-classified sequence (HIGH if the whole interval is above,
             LOW if below); a straddling hour is UNKNOWN and leaves the counters unchanged         (B3)
  Reset      as Freeze, but a straddling hour resets the counters                                 (B4)
  Reconfirm  as Reset, and after a straddling hour the display stays UNKNOWN until k consecutive decisive hours
             agree (the D4R idea applied to the evidence)                                         (B4R)
  Sampling   KF only: N Gaussian trajectories from the Kalman predictive distribution of the gap, the alarm run
             on each; ALERT if >= 1-a of them alert, NORMAL if <= a, else UNKNOWN                 (B5)
  Observer   the exact set-based observer fed with the interval (Rounds 3 / 3.5)
  Fusion     Ours and Observer|SAITS at the same q, combined on the DISPLAY: AND = definite only if both show the
             same definite state (sound if EITHER evidence is valid); OR = definite if either is definite and they
             do not conflict (sound only if BOTH are valid)                                       (Part B, exploratory)

Part D  Coverage at four levels, per evidence and q: pointwise (hours), trajectory (all gap hours covered),
        threshold-sequence (every gap hour admits the true HIGH/LOW side), and the window state-error rate
        (share of windows with any wrong NORMAL/ALERT hour). Checks:
          - Observer: windows with a wrong hour although the evidence was valid (threshold sequence covered, or for
            Ours no broken assumption) must be 0 (Theorem: state soundness given valid evidence)
          - the same count for Instant / Freeze / Reset / Reconfirm shows the errors the ARCHITECTURE adds
          - window-level (-W) evidence: window state-error rate vs the nominal 1 - q
Part C  Case study: the window where the chosen Ours made most wrong hours, hour by hour (true value, neighbour
        median and interval, SAITS and KF intervals, displays, which assumption broke), csv + figure.
Part F  Leave-one-cluster-out (Mine A sensor, Mine B week) sensitivity of risk and coverage.

Jupyter (after the setup cell; restart the kernel first):
    import importlib, r1_round2b_evidence as e2b, r1_round3 as r3, r1_round3_5 as r35, r1_round3_6 as r36
    for m in (e2b, r3, r35, r36): importlib.reload(m)
    r36.run(MINE_A, MINE_B, OUT / "r36", n_jobs=8,
            selection_csv=OUT / "r2b_evidence_v3" / "e2b_selection.csv")
    # options: scopes=("classQ90", "MineB") (add "tau49"), dl_epochs=40, cpu_models=(), boot=1000, n_samples=200
Needs pypots + torch for the SAITS evidence (skipped with a message otherwise; KF and Ours still run).
"""
import math
import os
import re
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import r1_round2_e2 as e2
import r1_round2b_evidence as e2b
import r1_round3 as r3
import r1_round3_5 as r35
import r1_round1 as r1
import r1_data_audit as audit
from r1_round2_e2 import WARM, POST, K, TAU, LENGTHS, STRIDE

VERSION = "r3.6 v1 (2026-12-04)"
SEED = r3.SEED
INF = float("inf")
EPS = e2b.EPS
QS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)        # coverage knob for every evidence source (also Ours' q)
SQS = e2b.SPATIAL_QS
SAMPLE_A = (0.001, 0.01, 0.05, 0.1, 0.2, 0.3)       # Sampling: UNKNOWN unless the alert share is <= a or >= 1-a
ARCHS = ("Instant", "Freeze", "Reset", "Reconfirm")
EVID = ("KF", "KF-W", "SAITS", "SAITS-W")
T_IN = r35.T_IN
CAL_MAX, CAL_STRIDE = 6000, 12
KCAL_STRIDE, KCAL_CAP = 6, 6000
log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def family(nm):
    return re.sub(r" (q|a|sq)=[0-9.]+.*$", "", nm)


# ============================================================================ architectures
def timer_vec(X, thr, k=K):
    """The persistence (on/off-delay) alarm on complete rows of X (N, w): identical to the reference alarm."""
    N, w = X.shape
    h, up, dn = np.zeros(N, int), np.zeros(N, int), np.zeros(N, int)
    out = np.zeros((N, w), dtype=np.int8)
    for i in range(w):
        a = X[:, i] >= thr
        up = np.where(a, up + 1, 0)
        dn = np.where(a, 0, dn + 1)
        h = np.where((h == 0) & (up >= k), 1, np.where((h == 1) & (dn >= k), 0, h))
        out[:, i] = h
    return out


def classify(y, lo, hi, thr):
    """0 HIGH, 1 LOW, 2 straddles. Readings are decisive; missing hours use the interval (log1p)."""
    tA = math.log1p(thr)
    miss = np.isnan(y)
    c = np.where(~miss & (np.nan_to_num(y, nan=-1.0) >= thr), 0, 1)
    c = np.where(miss & (lo >= tA - EPS), 0, c)
    c = np.where(miss & (hi < tA - EPS), 1, c)
    c = np.where(miss & ~((lo >= tA - EPS) | (hi < tA - EPS)), 2, c)
    return c


def heuristic(cls, mode, k=K):
    h = up = dn = 0
    flag = False
    out = np.zeros(len(cls), dtype=int)
    for i, c in enumerate(cls):
        if c == 2:
            if mode != "Freeze":
                up = dn = 0
            if mode == "Reconfirm":
                flag = True
            out[i] = 2
            continue
        if c == 0:
            up, dn = up + 1, 0
        else:
            dn, up = dn + 1, 0
        if flag:
            if up >= k:
                h, flag = 1, False
            elif dn >= k:
                h, flag = 0, False
            out[i] = 2 if flag else h
        else:
            if h == 0 and up >= k:
                h = 1
            elif h == 1 and dn >= k:
                h = 0
            out[i] = h
    return out


def seq_ok(yc, lo, hi, g, tA):
    """Does every missing hour's interval admit the TRUE side of the threshold? (sufficient for state soundness)"""
    t = yc[g]
    above = t >= tA
    ok = np.where(above, hi[g] >= tA - EPS, lo[g] <= tA + EPS)
    return int(ok.all())


# ============================================================================ calibration (window level)
def _fs_quantile(v, q):
    v = np.asarray(v)
    if len(v) == 0:
        return np.nan
    return float(np.quantile(v, min(1.0, math.ceil((len(v) + 1) * q) / len(v)), method="higher"))


def kfw_calibrate(series_list, Q, R, qs, rng):
    """{q: {L: radius in sd units}} so that the whole missing stretch is covered with probability q."""
    sc = {L: [] for L in LENGTHS}
    for x in series_list:
        yl = np.log1p(np.clip(x, 0, None))
        cs = np.r_[0, np.cumsum(np.isfinite(yl))]
        for L in LENGTHS:
            w = WARM + L
            for t in range(0, len(yl) - w + 1, KCAL_STRIDE):
                if cs[t + w] - cs[t] == w:
                    sc[L].append((x, t))
    out = {q: {} for q in qs}
    for L in LENGTHS:
        items = sc[L]
        if len(items) > KCAL_CAP:
            items = [items[i] for i in rng.choice(len(items), KCAL_CAP, replace=False)]
        s = []
        for x, t in items:
            yy = np.log1p(np.clip(x[t:t + WARM + L], 0, None))
            tru = yy[WARM:].copy()
            yy = yy.copy(); yy[WARM:] = np.nan
            cen, sd, _ = r3.kf_gap(yy, Q, R)
            s.append(float(np.max(np.abs(tru - cen[WARM:]) / sd[WARM:])))
        for q in qs:
            out[q][L] = _fs_quantile(s, q) if s else 5.0
    for q in qs:                       # never narrower for a longer gap
        acc = 0.0
        for L in LENGTHS:
            acc = max(acc, out[q][L]); out[q][L] = acc
    return out


# ============================================================================ SAITS evidence (online)
def saits_evidence(label, train_feats, eval_feats, eval_keys, epochs, cpu_models, rng):
    import torch
    gpu = "cuda" if torch.cuda.is_available() else "cpu"
    F = train_feats[0].shape[1]
    fit_p, cal_p = [], []
    for f in train_feats:
        c = int(len(f) * (1 - r35.CAL_FRAC))
        if c >= T_IN:
            fit_p.append(f[:c])
        if len(f) - c >= WARM + 24 + POST:
            cal_p.append(f[c:])
    if not fit_p or not cal_p:
        say(f"   SAITS {label}: not enough training data for a fit / calibration split; skipped")
        return None
    t1 = time.time()
    dev = "cpu" if "SAITS" in cpu_models else gpu
    say(f"   SAITS {label}: fit on {len(fit_p)} part(s), calibrate on {len(cal_p)} part(s) ({dev}) ...")
    model, mu, sd, ntr = r35.fit_imputer("SAITS", fit_p, SEED, epochs, dev)
    cfe = {i: f for i, f in enumerate(cal_p)}
    ckeys = [(i, t, L) for i, f in cfe.items() for t, L in r35.full_windows(f, LENGTHS, CAL_STRIDE)]
    if len(ckeys) > CAL_MAX:
        ckeys = [ckeys[i] for i in sorted(rng.choice(len(ckeys), CAL_MAX, replace=False))]
    onl = r35.online_values(model, ckeys, cfe, mu, sd, F)
    res = [np.abs(cfe[sk][t + WARM:t + WARM + L, 0] - onl[i]) for i, (sk, t, L) in enumerate(ckeys)]
    # marginal radius per hours-since-reading (as Round 3.5)
    ro = {}
    for r_ in res:
        for m, v in enumerate(r_, 1):
            ro.setdefault(m, []).append(v)
    cpq = r35.conformal_scale({k_: np.array(v) for k_, v in ro.items()}, QS, 24)
    # window-level: half A fixes the per-hour scale, half B the window quantile per outage length
    perm = rng.permutation(len(ckeys))
    A, B = perm[: len(perm) // 2], perm[len(perm) // 2:]
    sa = {}
    for i in A:
        for m, v in enumerate(res[i], 1):
            sa.setdefault(m, []).append(v)
    scale = np.ones(25)
    for m in range(1, 25):
        scale[m] = max(np.median(sa[m]) if len(sa.get(m, [])) >= 20 else scale[m - 1], 1e-3)
    scale = np.maximum.accumulate(scale)
    scale[0] = scale[1]
    wsc = {L: [] for L in LENGTHS}
    for i in B:
        L = ckeys[i][2]
        wsc[L].append(float(np.max(res[i] / scale[1:L + 1])))
    cpw = {q: {} for q in QS}
    for q in QS:
        acc = 0.0
        for L in LENGTHS:
            v = _fs_quantile(wsc[L], q) if len(wsc[L]) >= 20 else np.nan
            if np.isfinite(v):
                acc = max(acc, v)
            elif acc == 0.0:
                acc = _fs_quantile(np.concatenate([np.asarray(u) for u in wsc.values() if len(u)]), q)
            cpw[q][L] = acc
    say(f"      calibration: {len(ckeys):,} windows; marginal radius q=0.9 at 1 h {cpq[0.9][1]:.2f}, 12 h "
        f"{cpq[0.9][12]:.2f}; window radius q=0.9 (scale units) L=3 {cpw[0.9][3]:.2f}, L=12 {cpw[0.9][12]:.2f}")
    onl_e = r35.online_values(model, eval_keys, eval_feats, mu, sd, F)
    vals = {kk: onl_e[i] for i, kk in enumerate(eval_keys)}
    say(f"      SAITS done ({time.time() - t1:.0f} s)")
    return dict(vals=vals, cpq=cpq, cpw=cpw, scale=scale)


# ============================================================================ worker
def worker(J):
    thr, x = J["thr"], J["x"]
    tA = math.log1p(thr)
    base = e2.policies(thr, K, {})
    Q, R, cq = J["kf"]
    kfw = J["kfw"]
    rec, resid = [], []
    chk = dict(ex_wrong=0, obs_wrong_valid=0, ours_unexplained=0)
    rng = np.random.default_rng(SEED + zlib.crc32(J["skey"].encode()) + (J.get("t_rng") or (0,))[0])
    N = J["n_samples"]
    for t, L in r3.iter_windows(J):
        w = WARM + L + POST
        xc = x[t:t + w]
        yc = np.log1p(np.clip(xc, 0, None))
        ref = r3.alarm(xc, thr)
        s0 = int(ref[WARM - 1])
        hd = int(s0 == 1 or bool((xc[WARM:WARM + L] >= thr).any()))
        cl = J["cluster"] if not J.get("block_h") else f"{J['cluster']}-w{t // J['block_h']}"
        y = xc.copy()
        y[WARM:WARM + L] = np.nan
        g = slice(WARM, WARM + L)
        disp = {}                                                  # name -> (display, violations, ok, traj, miss)
        disp["D4C contradiction-only"] = (base["D4C contradiction-only"](y)[0], 0, -1, -1, -1)
        d, v = e2b.observe(y, thr, K)
        disp["EX exact"] = (d, v, 1, -1, -1)
        xi = y.copy(); xi[g] = y[WARM - 1]
        disp[r3.LOCF] = (r3.alarm(xi, thr), 0, -1, -1, -1)
        # ---- Ours (pre-specified path) and spatial-only
        ours_disp = {}
        for nm, kw in J["grid"]:
            ext_w = None
            if kw.get("sq") is not None and J["ext"] is not None:
                lo_, hi_ = J["ext"][kw["sq"]]
                ext_w = (lo_[t:t + w], hi_[t:t + w])
            d1, env = J["dq"][kw["q"]] if kw.get("q") is not None else (None, None)
            d, v = e2b.observe(y, thr, K, d1, env, ext_w, kw.get("endpoint", False))
            f = r35.broken_parts(yc, L, d1, env, ext_w, kw.get("endpoint", False))
            ok = int(not any(f.values()))
            disp[nm] = (d, v, ok, -1, -1)
            ours_disp[kw.get("q")] = (d, ok) if nm.startswith("Ours") else ours_disp.get(kw.get("q"))
            wr = int(((d[WARM:] != 2) & (d[WARM:] != ref[WARM:])).sum())
            if wr and ok:
                chk["ours_unexplained"] += wr
            if nm == J["sel_name"] and wr:
                cause = "+".join(k_ for k_, b in f.items() if b) or "none"
                resid.append(dict(scope=J["scope"], cluster=cl, key=J["skey"], t=t, L=L, s0=s0, wrong=wr, cause=cause))
        # ---- evidence intervals
        cen, sd, jj = r3.kf_gap(np.log1p(np.clip(y, 0, None)), Q, R)
        ev = {}
        for q in QS:
            c = cq[q][np.clip(jj, 0, len(cq[q]) - 1)]
            ev[("KF", q)] = (cen - c * sd, cen + c * sd)
            cw = kfw[q][L]
            ev[("KF-W", q)] = (cen - cw * sd, cen + cw * sd)
        pts = {"KF": cen}
        sv = (J.get("sa") or {}).get((t, L))
        if sv is not None:
            yh = np.full(w, np.nan); yh[g] = sv
            pts["SAITS"] = yh
            m = np.clip(np.arange(1, L + 1), 0, 24)
            for q in QS:
                lo_, hi_ = np.full(w, np.nan), np.full(w, np.nan)
                c = J["cpq"][q][m]
                lo_[g], hi_[g] = sv - c, sv + c
                ev[("SAITS", q)] = (lo_, hi_)
                lo_, hi_ = np.full(w, np.nan), np.full(w, np.nan)
                c = J["cpw"][q][L] * J["scale"][m]
                lo_[g], hi_[g] = sv - c, sv + c
                ev[("SAITS-W", q)] = (lo_, hi_)
        # point estimates (B1) and instant rule (B2 uses the point estimate of the same evidence)
        point_alarm = {}
        for nm_, p in pts.items():
            xi = y.copy(); xi[g] = np.expm1(p[g])
            point_alarm[nm_] = r3.alarm(xi, thr)
            disp[f"Point | {nm_}"] = (point_alarm[nm_], 0, -1, -1, -1)
        for (en, q), (lo_, hi_) in ev.items():
            miss = np.isnan(y)
            lo = np.where(miss & np.isfinite(lo_), lo_, -INF)
            hi = np.where(miss & np.isfinite(hi_), hi_, INF)
            ok = seq_ok(yc, lo, hi, g, tA)
            traj = int(((yc[g] >= lo[g] - 1e-12) & (yc[g] <= hi[g] + 1e-12)).all())
            nmiss = int(((yc[g] < lo[g]) | (yc[g] > hi[g])).sum())
            d, v = e2b.observe(y, thr, K, ext=(lo, hi))
            disp[f"Observer | {en} q={q:g}"] = (d, v, ok, traj, nmiss)
            if ok and int(((d[WARM:] != 2) & (d[WARM:] != ref[WARM:])).sum()):
                chk["obs_wrong_valid"] += 1
            cls = classify(y, lo, hi, thr)
            pa = point_alarm["KF" if en.startswith("KF") else "SAITS"].copy()
            pa[g] = np.where(cls[g] == 2, 2, pa[g])
            disp[f"Instant | {en} q={q:g}"] = (pa, 0, ok, traj, nmiss)
            for arch in ("Freeze", "Reset", "Reconfirm"):
                disp[f"{arch} | {en} q={q:g}"] = (heuristic(cls, arch), 0, ok, traj, nmiss)
        # ---- Sampling (KF): Gaussian trajectories of the local level over the gap
        if N:
            P0 = max(sd[WARM] ** 2 - Q - R, 0.0)
            mu = cen[WARM] + math.sqrt(P0) * rng.standard_normal((N, 1)) \
                + np.cumsum(math.sqrt(Q) * rng.standard_normal((N, L)), axis=1)
            Z = mu + math.sqrt(R) * rng.standard_normal((N, L))
            X = np.tile(xc, (N, 1))
            X[:, WARM:WARM + L] = np.expm1(Z)
            p = timer_vec(X, thr).mean(axis=0)
            for a in SAMPLE_A:
                disp[f"Sampling | KF a={a:g}"] = (np.where(p >= 1 - a, 1, np.where(p <= a, 0, 2)), 0, -1, -1, -1)
        # ---- Fusion (Part B): Ours and Observer|SAITS at the same q
        if sv is not None:
            for q in QS:
                o = ours_disp.get(q)
                s_ = disp.get(f"Observer | SAITS q={q:g}")
                if o is None or s_ is None:
                    continue
                da, db = o[0], s_[0]
                both = (da == db) & (da != 2)
                disp[f"Fusion AND q={q:g}"] = (np.where(both, da, 2), 0, int(o[1] or s_[2]), -1, -1)
                orr = np.where(da == 2, db, np.where(db == 2, da, np.where(da == db, da, 2)))
                disp[f"Fusion OR q={q:g}"] = (orr, 0, int(o[1] and s_[2]), -1, -1)
        rr = ref[WARM:]
        for nm, (d, v, ok, traj, nmiss) in disp.items():
            dd = d[WARM:]
            wg = int(((d[g] != 2) & (d[g] != ref[g])).sum())
            wp = int(((dd[L:] != 2) & (dd[L:] != rr[L:])).sum())
            rec.append((J["scope"], J["group"], cl, L, nm, s0, hd, wg, wp, int((d[g] == 2).sum()),
                        int((dd[L:] == 2).sum()), L + POST,
                        int(((rr == 1) & (dd == 0)).sum()), int(((rr == 0) & (dd == 1)).sum()),
                        int(((rr == 1) & (dd == 2)).sum()), int(v), ok, traj, nmiss))
            if nm == "EX exact":
                chk["ex_wrong"] += wg + wp
    cols = ["scope", "group", "cluster", "L", "policy", "s0", "high_dust", "gap_wrong", "post_wrong", "gap_unknown",
            "post_unknown", "n_h", "missed_alert", "false_alert", "withheld_alert", "violations", "evidence_ok",
            "traj_cov", "interval_miss"]
    df = pd.DataFrame(rec, columns=cols)
    for c in ("scope", "group", "cluster", "policy"):
        df[c] = df[c].astype("category")
    for c in cols[3:]:
        if c != "policy":
            df[c] = pd.to_numeric(df[c], downcast="integer")
    return df, pd.DataFrame(resid), chk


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
    chk = {k_: sum(c[k_] for _, _, c in res) for k_ in ("ex_wrong", "obs_wrong_valid", "ours_unexplained")}
    df = pd.concat([r for r, _, _ in res if len(r)], ignore_index=True)
    for c in ("scope", "group", "cluster", "policy"):
        df[c] = df[c].astype(str).astype("category")
    rs = [r for _, r, _ in res if len(r)]
    return df, (pd.concat(rs, ignore_index=True) if rs else pd.DataFrame()), chk


# ============================================================================ summaries
def per_policy(df):
    d = df.assign(wrong=df.gap_wrong + df.post_wrong, unknown=df.gap_unknown + df.post_unknown)
    g = d.groupby(["scope", "policy"], observed=True)
    out = g.agg(windows=("wrong", "size"), wrong_h=("wrong", "mean"), unknown_h=("unknown", "mean"),
                hours=("n_h", "mean"), missed_alert_h=("missed_alert", "mean"), false_alert_h=("false_alert", "mean"),
                withheld_alert_h=("withheld_alert", "mean")).reset_index()
    out["coverage_pct"] = (100 * (1 - out.unknown_h / out.hours)).round(3)
    out["risk_pct"] = (100 * out.wrong_h / (out.hours - out.unknown_h).clip(lower=1e-9)).round(5)
    w = d.assign(any_wrong=(d.wrong > 0).astype(int))
    e = w.groupby(["scope", "policy"], observed=True).agg(
        window_error_pct=("any_wrong", lambda v: 100 * v.mean()),
        evidence_fail_pct=("evidence_ok", lambda v: 100 * (v == 0).sum() / max((v >= 0).sum(), 1) if (v >= 0).any() else np.nan),
        traj_cover_pct=("traj_cov", lambda v: 100 * (v == 1).sum() / max((v >= 0).sum(), 1) if (v >= 0).any() else np.nan),
    ).reset_index()
    wv = w[(w.evidence_ok == 1) & (w.any_wrong == 1)].groupby(["scope", "policy"], observed=True).agg(
        wrong_windows_with_valid_evidence=("any_wrong", "size"), wrong_h_with_valid_evidence=("wrong", "sum")).reset_index()
    pm = d[d.interval_miss >= 0].groupby(["scope", "policy"], observed=True).agg(
        miss=("interval_miss", "sum"), gh=("L", "sum")).reset_index()
    pm["pointwise_miss_pct"] = 100 * pm.miss / pm.gh.clip(lower=1)
    for t_ in (e, wv, pm):
        t_[["scope", "policy"]] = t_[["scope", "policy"]].astype(str)
    out[["scope", "policy"]] = out[["scope", "policy"]].astype(str)
    out = out.merge(e, on=["scope", "policy"], how="left").merge(wv, on=["scope", "policy"], how="left") \
        .merge(pm[["scope", "policy", "pointwise_miss_pct"]], on=["scope", "policy"], how="left")
    out[["wrong_windows_with_valid_evidence", "wrong_h_with_valid_evidence"]] = \
        out[["wrong_windows_with_valid_evidence", "wrong_h_with_valid_evidence"]].fillna(0).astype(int)
    out["family"] = out.policy.map(family)
    out["knob"] = out.policy.str.extract(r"(?:q|a)=([0-9.]+)$")[0].astype(float)
    out["nominal_window_error_pct"] = np.where(out.family.str.endswith("-W") & out.family.str.startswith("Observer"),
                                               100 * (1 - out.knob), np.nan)
    return out.round(5)


def loo(df, pols):
    d = df[df.policy.isin(pols)].assign(wrong=df.gap_wrong + df.post_wrong, unknown=df.gap_unknown + df.post_unknown)
    g = d.groupby(["scope", "cluster", "policy"], observed=True)[["wrong", "unknown", "n_h"]].sum().reset_index()
    rows = []
    for (sc, p), gg in g.groupby(["scope", "policy"], observed=True):
        W, U, H = gg.wrong.sum(), gg.unknown.sum(), gg.n_h.sum()
        for _, r in gg.iterrows():
            w_, u_, h_ = W - r.wrong, U - r.unknown, H - r.n_h
            rows.append(dict(scope=sc, policy=p, left_out=r.cluster, coverage_pct=100 * (1 - u_ / h_),
                             risk_pct=100 * w_ / max(h_ - u_, 1e-9)))
    t = pd.DataFrame(rows)
    s = t.groupby(["scope", "policy"]).agg(clusters=("left_out", "size"), risk_min=("risk_pct", "min"),
                                           risk_median=("risk_pct", "median"), risk_max=("risk_pct", "max"),
                                           coverage_min=("coverage_pct", "min"), coverage_max=("coverage_pct", "max"))
    worst = t.loc[t.groupby(["scope", "policy"]).risk_pct.idxmin(), ["scope", "policy", "left_out"]]
    s = s.reset_index().merge(worst.rename(columns={"left_out": "removing_this_lowers_risk_most"}), on=["scope", "policy"])
    return t.round(5), s.round(5)


def figure(pp, sel_names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    scopes = [s for s in sel_names if s in set(pp.scope)]
    evs = [e for e in ("KF", "SAITS") if (pp.family == f"Observer | {e}").any()]
    fig, ax = plt.subplots(len(scopes), len(evs), figsize=(3.7 * len(evs), 3.1 * len(scopes)), squeeze=False)
    sty = {"Observer": ("#c62828", "-", "o"), "Instant": ("#9e9e9e", ":", "x"), "Freeze": ("#1565c0", "--", "s"),
           "Reset": ("#2e7d32", "--", "^"), "Reconfirm": ("#6a1b9a", "-", "v"), "Sampling": ("#ef6c00", "-.", "D")}
    for i, sc in enumerate(scopes):
        d = pp[pp.scope == sc]
        for j, ev in enumerate(evs):
            a_ = ax[i, j]
            for arch, (c, ls, mk) in sty.items():
                fam = f"{arch} | {ev}" if arch != "Sampling" else "Sampling | KF"
                if arch == "Sampling" and ev != "KF":
                    continue
                p = d[d.family == fam].sort_values("coverage_pct")
                if len(p) >= 2:
                    a_.plot(p.coverage_pct, p.risk_pct, ls=ls, marker=mk, color=c, ms=3, lw=1, label=arch)
            p = d[d.policy == f"Point | {ev}"]
            if len(p):
                a_.plot(p.coverage_pct, p.risk_pct, "*", color="k", ms=7, label="Point")
            o = d[d.family == "Ours"].sort_values("coverage_pct")
            if len(o) >= 2:
                a_.plot(o.coverage_pct, o.risk_pct, "-", color="#c62828", alpha=0.35, lw=2, label="Ours evidence (Observer)")
            a_.set_yscale("symlog", linthresh=0.01)
            a_.set_ylim(bottom=0)
            a_.set(title=f"{sc}: {ev} evidence", xlabel="coverage (%)", ylabel="selective risk (%)")
            a_.legend(frameon=False, fontsize=5.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "e36_architectures.png", dpi=200)
    fig.savefig(out / "e36_architectures.pdf")
    plt.close(fig)


def case_study(J, t, L, thr, out, sa_vals, kq):
    """Hour-by-hour record of one window: true series, neighbour evidence, intervals, displays, broken assumptions."""
    w = WARM + L + POST
    xc = J["x"][t:t + w]
    yc = np.log1p(np.clip(xc, 0, None))
    y = xc.copy(); y[WARM:WARM + L] = np.nan
    ref = r3.alarm(xc, thr)
    sel = dict(J["grid"])[J["sel_name"]]
    lo_s = hi_s = None
    ext_w = None
    if sel.get("sq") is not None and J["ext"] is not None:
        lo_a, hi_a = J["ext"][sel["sq"]]
        ext_w = (lo_a[t:t + w], hi_a[t:t + w])
        lo_s, hi_s = ext_w
    d1, env = J["dq"][sel["q"]]
    ours, _ = e2b.observe(y, thr, K, d1, env, ext_w, sel.get("endpoint", False))
    ex, _ = e2b.observe(y, thr, K)
    Q, R, cq = J["kf"]
    cen, sd, jj = r3.kf_gap(np.log1p(np.clip(y, 0, None)), Q, R)
    c = cq[kq][np.clip(jj, 0, len(cq[kq]) - 1)]
    miss = np.isnan(y)
    lo_k = np.where(miss, cen - c * sd, -INF); hi_k = np.where(miss, cen + c * sd, INF)
    kfd, _ = e2b.observe(y, thr, K, ext=(lo_k, hi_k))
    gap_only = lambda v: np.where(miss, v, np.nan)
    rows = dict(hour=np.arange(w) - WARM, true_ug=xc, shown_ug=y, threshold=thr, reference=ref, EX=ex, Ours=ours,
                KF_lo_ug=gap_only(np.expm1(lo_k)), KF_hi_ug=gap_only(np.expm1(hi_k)), Observer_KF=kfd)
    if ext_w is not None:
        rows.update(neighbour_lo_ug=gap_only(np.expm1(lo_s)), neighbour_hi_ug=gap_only(np.expm1(hi_s)))
        rows["neighbour_violated"] = (miss & ((yc < lo_s - 1e-12) | (yc > hi_s + 1e-12))).astype(int)
    if J.get("nbmed") is not None:
        rows["neighbour_median_ug"] = J["nbmed"][t:t + w]
    if sa_vals is not None:
        yh = np.full(w, np.nan); yh[WARM:WARM + L] = sa_vals
        cs = J["cpq"][kq][np.clip(np.arange(w) - WARM + 1, 0, 24)]
        lo_v = np.where(miss, yh - cs, -INF); hi_v = np.where(miss, yh + cs, INF)
        sad, _ = e2b.observe(y, thr, K, ext=(lo_v, hi_v))
        rows.update(SAITS_ug=np.expm1(yh), SAITS_lo_ug=gap_only(np.expm1(lo_v)), SAITS_hi_ug=gap_only(np.expm1(hi_v)),
                    Observer_SAITS=sad)
    if d1 is not None:
        dl = np.r_[0, np.abs(np.diff(yc))]
        rows["hourly_bound_violated"] = (np.r_[np.zeros(WARM), np.ones(L + 1), np.zeros(POST - 1)].astype(bool)
                                         & (dl > d1 + 1e-12)).astype(int)
    cs_ = pd.DataFrame(rows)
    cs_.to_csv(out / "e36_case.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True, gridspec_kw=dict(height_ratios=(3, 1.6)))
    h = cs_.hour
    a1.axvspan(-0.5, L - 0.5, color="0.92", label="outage")
    a1.plot(h, cs_.true_ug, "k-", lw=1.2, label="true PM2.5 (hidden in outage)")
    if "neighbour_lo_ug" in cs_:
        a1.fill_between(h, cs_.neighbour_lo_ug.clip(upper=1e4), cs_.neighbour_hi_ug.clip(upper=1e4),
                        where=miss, color="#2e7d32", alpha=0.25, step="mid", label="neighbour interval (Ours)")
    if "SAITS_lo_ug" in cs_:
        a1.fill_between(h, cs_.SAITS_lo_ug.clip(upper=1e4), cs_.SAITS_hi_ug.clip(upper=1e4), where=miss,
                        color="#6a1b9a", alpha=0.18, step="mid", label=f"SAITS interval q={kq:g}")
    if "neighbour_median_ug" in cs_:
        a1.plot(h, cs_.neighbour_median_ug, color="#2e7d32", lw=0.8, ls="--", label="neighbour median")
    a1.axhline(thr, color="#c62828", lw=0.8, ls=":", label=f"threshold {thr:.0f}")
    a1.set(ylabel="PM2.5 (ug/m3)", title=f"{J['skey']}, window start {t}, outage {L} h")
    a1.legend(frameon=False, fontsize=5.5, ncol=2)
    lab = ["reference", "EX", "Ours", "Observer_KF"] + (["Observer_SAITS"] if "Observer_SAITS" in cs_ else [])
    col = {0: "#a5d6a7", 1: "#ef9a9a", 2: "#e0e0e0"}
    for r_, nm in enumerate(lab):
        for hh, v in zip(h, cs_[nm]):
            a2.add_patch(plt.Rectangle((hh - 0.5, r_ - 0.4), 1, 0.8, color=col[int(v)], lw=0))
            if nm != "reference" and int(v) != 2 and int(v) != int(cs_.reference[hh + WARM]):
                a2.plot(hh, r_, "kx", ms=4)
    a2.set_yticks(range(len(lab))); a2.set_yticklabels(lab); a2.set_ylim(-0.6, len(lab) - 0.4)
    a2.set(xlabel="hours from outage start (x = wrong state; green NORMAL, red ALERT, grey UNKNOWN)")
    fig.tight_layout()
    fig.savefig(out / "e36_case.png", dpi=200)
    fig.savefig(out / "e36_case.pdf")
    plt.close(fig)
    return cs_


# ============================================================================ main
def run(a_path, b_path, out, n_jobs=None, selection_csv=None, scopes=("classQ90", "MineB"), dl_epochs=r3.BRITS_EPOCHS,
        cpu_models=(), learned=True, boot=1000, n_samples=200):
    t0 = time.time()
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(SEED)
    SEL = dict(r3.SELECTED)
    if selection_csv is not None and Path(selection_csv).exists():
        SEL.update(r3.load_selection(selection_csv))
    say(f"Round 3.6 {VERSION}; observer: {getattr(e2b, 'OBSERVER_VERSION', 'OLD: reload r1_round2b_evidence')}")
    say("   Ours (pre-specified, Round 2b) = " + "; ".join(
        f"{k_}: q={v['q']:g}" + (f" sq={v['sq']:g}" if v['sq'] else "") for k_, v in SEL.items()))

    a = r1.add_split(audit.read_mine_a(a_path))
    seg_test, seg_train = r1.series_for(a, "test"), r1.series_for(a, "train")
    ni = r3.sr.native_intervals(a)
    grp_of = dict(zip(ni.entity_id, np.where(ni.native_interval_min == 60, "Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")))
    gname = lambda key: grp_of.get(key.split("#")[0], "Mine A sub-hourly (loc1-3)")
    classes = ("Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")
    tr_by = {g: [s_["pm25_value"].to_numpy(float) for k_, s_ in seg_train.items() if gname(k_) == g] for g in classes}
    dA = {g: e2.deltas_from(tr_by[g], QS) for g in classes}
    thr_cls = {g: float(np.nanquantile(np.concatenate(tr_by[g]), 0.9)) for g in classes}
    kfA, kfwA = {}, {}
    for g in classes:
        Q, R = r3.kf_params(tr_by[g])
        kfA[g] = (Q, R, r3.kf_calibrate(tr_by[g], Q, R, qs=QS))
        kfwA[g] = kfw_calibrate(tr_by[g], Q, R, QS, rng)
    med, _ = e2b.neighbour_medians(a)
    cal, _ = e2b.calibrate_spatial(seg_train, med, gname)
    xb = e2.mine_b_series(b_path)
    nB = len(xb)
    cut = int(0.7 * nB)
    thr_b70 = float(np.nanpercentile(xb[:cut], 90))
    dB = e2.deltas_from([xb[:cut]], QS)
    Qb, Rb = r3.kf_params([xb[:cut]])
    kfB = (Qb, Rb, r3.kf_calibrate([xb[:cut]], Qb, Rb, qs=QS))
    kfwB = kfw_calibrate([xb[:cut]], Qb, Rb, QS, rng)
    _, _, weather_cols = r3._mine_b_extra(b_path)
    say(f"   KF window-level radius (sd units), q=0.9, L=3 / 12 / 24: "
        + "; ".join(f"{g}: {kfwA[g][0.9][3]:.2f}/{kfwA[g][0.9][12]:.2f}/{kfwA[g][0.9][24]:.2f}" for g in classes)
        + f"; Mine B: {kfwB[0.9][3]:.2f}/{kfwB[0.9][12]:.2f}/{kfwB[0.9][24]:.2f}  (marginal q=0.9 at 1 h: "
        + f"{kfA[classes[0]][2][0.9][1]:.2f})")

    sel_names, jobs = {}, []
    if "classQ90" in scopes or "tau49" in scopes:
        for tn in ("classQ90", "tau49"):
            if tn not in scopes:
                continue
            sc = f"Mine A test [{tn}]"
            sel = SEL[tn]
            sq_ = sel["sq"]
            sel_names[sc] = f"Ours q={sel['q']:g} sq={sq_:g}"
            grid = ([(f"Ours q={q:g} sq={sq_:g}", dict(q=q, sq=sq_, endpoint=True)) for q in QS]
                    + [(f"Spatial only sq={s:g}", dict(sq=s)) for s in SQS])
            for k_, s_ in seg_test.items():
                e = k_.split("#")[0]
                g = gname(k_)
                jobs.append(dict(skey=k_, x=s_["pm25_value"].to_numpy(float), ext=e2b.ext_arrays(s_, med, cal, e),
                                 nbmed=med[e].reindex(s_.index).to_numpy(float),
                                 cluster=e, group=g, scope=sc, thr=thr_cls[g] if tn == "classQ90" else TAU, dq=dA[g],
                                 kf=kfA[g], kfw=kfwA[g], grid=grid, sel_name=sel_names[sc], lengths=LENGTHS,
                                 stride=STRIDE, mine="A", n_samples=n_samples))
    if "MineB" in scopes:
        sc = "Mine B last 30%"
        sel_names[sc] = f"Ours q={SEL['MineB']['q']:g}"
        grid = [(f"Ours q={q:g}", dict(q=q, endpoint=True)) for q in QS]
        for c0 in range(cut, nB, 720):
            jobs.append(dict(skey="B", x=xb, ext=None, nbmed=None, cluster="B", block_h=r3.BLOCK_B, group="Mine B",
                             scope=sc, thr=thr_b70, dq=dB, kf=kfB, kfw=kfwB, grid=grid, sel_name=sel_names[sc],
                             lengths=LENGTHS, stride=STRIDE, t_rng=(c0, min(c0 + 720, nB), nB), mine="B",
                             n_samples=n_samples))

    # ------------------------------------------------------------------ SAITS evidence
    if learned:
        try:
            import pypots.imputation  # noqa: F401
            import torch
            have = True
            say(f"\nSAITS evidence: torch {torch.__version__}, GPU {torch.cuda.is_available()} ... ({time.time() - t0:.0f} s)")
        except Exception as e:
            have = False
            say(f"\nSAITS evidence skipped: pypots/torch not available ({type(e).__name__})")
        if have:
            for mine in ("A", "B"):
                jm = [j for j in jobs if j["mine"] == mine]
                if not jm:
                    continue
                if mine == "A":
                    feat = lambda k_, s_: np.c_[np.log1p(np.clip(s_["pm25_value"].to_numpy(float), 0, None)),
                                                np.log1p(np.clip(med[k_.split("#")[0]].reindex(s_.index).to_numpy(float), 0, None))]
                    trf = [feat(k_, s_) for k_, s_ in seg_train.items()]
                    evf = {k_: feat(k_, s_) for k_, s_ in seg_test.items()}
                    label = "Mine A (PM2.5 + neighbour median)"
                else:
                    wB = (pd.read_csv(b_path, usecols=weather_cols).apply(pd.to_numeric, errors="coerce").to_numpy(float)
                          if weather_cols else np.zeros((nB, 0)))
                    fB = np.c_[np.log1p(np.clip(xb, 0, None)), wB]
                    trf, evf = [fB[:cut]], {"B": fB}
                    label = f"Mine B (PM2.5 + {weather_cols})"
                keys, seen = [], set()
                for J in jm:
                    for t, L in r3.iter_windows(J):
                        kk = (J["skey"], t, L)
                        if kk not in seen:
                            seen.add(kk); keys.append(kk)
                say(f"  {label}: {len(keys):,} held-out windows")
                try:
                    S_ = saits_evidence(label, trf, evf, keys, dl_epochs, cpu_models, rng)
                except Exception as e:
                    say(f"      SAITS failed ({type(e).__name__}: {e}); SAITS evidence left out for this mine")
                    S_ = None
                if S_ is None:
                    continue
                for J in jm:
                    J["sa"] = {(t, L): S_["vals"][(J["skey"], t, L)] for t, L in r3.iter_windows(J)}
                    J["cpq"], J["cpw"], J["scale"] = S_["cpq"], S_["cpw"], S_["scale"]

    # ------------------------------------------------------------------ windows
    jobs.sort(key=lambda j: -len(j["x"]) if "t_rng" not in j else -(j["t_rng"][1] - j["t_rng"][0]))
    say(f"\nMatched windows: {len(jobs)} jobs, {n_jobs} workers ... ({time.time() - t0:.0f} s)  [slow part]")
    df, resid, chk = run_jobs(jobs, n_jobs)
    df.to_csv(out / "r36_windows.csv.gz", index=False)
    say(f"   {len(df):,} records ({time.time() - t0:.0f} s)")
    say(f"\nCheck (must be 0): EX wrong hours: {chk['ex_wrong']}")
    say(f"Check (must be 0): Observer windows with a wrong hour although the evidence admitted the true HIGH/LOW "
        f"sequence: {chk['obs_wrong_valid']}")
    say(f"Check (must be 0): Ours wrong hours with no broken assumption: {chk['ours_unexplained']}")

    pp = per_policy(df)
    pp["chosen"] = [sel_names.get(s_) == p for s_, p in zip(pp.scope, pp.policy)]
    pp.to_csv(out / "e36_by_policy.csv", index=False)

    # ------------------------------------------------------------------ Part A: architectures
    say("\nPart A. Same evidence, different architectures: coverage (%) / selective risk (%) at each q")
    for sc in sel_names:
        d = pp[pp.scope == sc]
        for ev in EVID:
            rows = []
            for arch in ("Observer",) + ARCHS:
                fam = f"{arch} | {ev}"
                p = d[d.family == fam].set_index("knob").sort_index()
                if len(p):
                    rows.append(pd.Series({f"q={q:g}": f"{p.loc[q, 'coverage_pct']:.1f}/{p.loc[q, 'risk_pct']:.4f}"
                                           for q in p.index}, name=arch))
            if rows:
                say(f"\n{sc}, {ev} evidence")
                pt = d[d.policy == f"Point | {ev}"]
                if len(pt):
                    say(f"   Point (never UNKNOWN): risk {pt.risk_pct.iloc[0]:.4f}%")
                say("   " + pd.DataFrame(rows).to_string().replace("\n", "\n   "))
        s_ = d[d.family == "Sampling | KF"].sort_values("knob")
        if len(s_):
            say(f"\n{sc}, KF trajectory sampling (B5): " + "; ".join(
                f"a={r.knob:g}: {r.coverage_pct:.1f}/{r.risk_pct:.4f}" for r in s_.itertuples()))

    M = []
    targets = {"Observer q=0.9": None, "80%": 0.80, "85%": 0.85, "90%": 0.90, "95%": 0.95}
    for sc in sel_names:
        dsc = df[df.scope == sc]
        have_p = set(dsc.policy.astype(str).unique())
        for ev in EVID:
            ref = [f"Observer | {ev} q={q:g}" for q in QS]
            if ref[3] not in have_p:
                continue
            paths = {"Ours": ref}
            for arch in ARCHS:
                paths[f"{arch} | {ev}"] = [f"{arch} | {ev} q={q:g}" for q in QS]
            if ev == "KF":
                paths["Sampling | KF"] = [f"Sampling | KF a={a_:g}" for a_ in SAMPLE_A]
            m = r35.matched(dsc, paths, ref[3], targets, boot, rng)
            if len(m):
                m["family"] = m.family.replace({"Ours": f"Observer | {ev}"})
                m.insert(0, "reference", f"Observer | {ev}")
                m.insert(0, "scope", sc)
                M.append(m)
        # Ours evidence vs other evidence (all through the observer), and fusion
        ref = [f"Ours q={q:g}" + (f" sq={sel_names[sc].split('sq=')[1]}" if "sq=" in sel_names[sc] else "") for q in QS]
        paths = {"Ours": ref}
        for ev in EVID:
            paths[f"Observer | {ev}"] = [f"Observer | {ev} q={q:g}" for q in QS]
        paths["Fusion AND"] = [f"Fusion AND q={q:g}" for q in QS]
        paths["Fusion OR"] = [f"Fusion OR q={q:g}" for q in QS]
        m = r35.matched(dsc, paths, sel_names[sc], {"Ours chosen": None, "80%": .8, "85%": .85, "90%": .9, "95%": .95},
                        boot, rng)
        if len(m):
            m.insert(0, "reference", "Ours (evidence) through the observer")
            m.insert(0, "scope", sc)
            M.append(m)
    M = pd.concat(M, ignore_index=True) if M else pd.DataFrame()
    M.to_csv(out / "e36_matched.csv", index=False)
    if len(M):
        say("\nMatched coverage: reference / other selective risk (paired cluster-bootstrap 95% interval); "
            "< 1 means the reference makes fewer errors at the same coverage")
        mc = M[(M.match == "coverage") & (M.family != M.reference) & (M.family != "Ours")
               & M.target.isin(["Observer q=0.9", "Ours chosen", "90%"])][
            ["scope", "reference", "target", "target_value", "family", "selective_risk_pct", "ours_over_family",
             "ratio_lo", "ratio_hi", "boot_defined_pct"]]
        say("   " + mc.to_string(index=False).replace("\n", "\n   "))
        say("\nMatched risk: coverage each family reaches at the reference's risk (reference minus family, 95% interval)")
        mr = M[M.match == "risk"][["scope", "reference", "target_value", "family", "coverage_pct",
                                   "ours_minus_family_cov_pct", "diff_lo", "diff_hi"]]
        say("   " + mr.to_string(index=False).replace("\n", "\n   "))

    # ------------------------------------------------------------------ Part D: coverage levels and guarantees
    cols = ["policy", "pointwise_miss_pct", "traj_cover_pct", "evidence_fail_pct", "window_error_pct",
            "nominal_window_error_pct", "wrong_windows_with_valid_evidence", "coverage_pct", "risk_pct"]
    say("\nPart D. Coverage at four levels (%); evidence_fail = the interval sequence excluded the true HIGH/LOW side "
        "somewhere (for Ours: an assumption broke); window_error = windows with any wrong NORMAL/ALERT hour")
    for sc in sel_names:
        d = pp[(pp.scope == sc) & (pp.family.str.match(r"^Observer \| ") | pp.family.isin(["Ours", "Fusion AND", "Fusion OR"]))]
        d = d[d.knob.isin([0.8, 0.9, 0.95, 0.99])].sort_values(["family", "knob"])
        say(f"\n{sc}")
        say("   " + d[cols].to_string(index=False).replace("\n", "\n   "))
    say("\nErrors the ARCHITECTURE adds: windows with a wrong hour although the evidence admitted the true HIGH/LOW "
        "sequence (summed over q = 0.5 ... 0.999; the Observer must be 0)")
    ar = pp[pp.family.str.match(r"^(Observer|Instant|Freeze|Reset|Reconfirm) \| ")].copy()
    ar["architecture"] = ar.family.str.split(" | ", regex=False).str[0]
    ar["evidence"] = ar.family.str.split(" | ", regex=False).str[1]
    ar["wrong_windows"] = (ar.window_error_pct / 100 * ar.windows).round().astype(int)
    at = ar.groupby(["scope", "evidence", "architecture"]).agg(
        wrong_windows=("wrong_windows", "sum"), with_valid_evidence=("wrong_windows_with_valid_evidence", "sum"),
        wrong_h_valid_evidence=("wrong_h_with_valid_evidence", "sum")).reset_index()
    at.to_csv(out / "e36_architecture_errors.csv", index=False)
    say("   " + at.to_string(index=False).replace("\n", "\n   "))
    say("\nGuarantee check, window-level evidence through the observer: window_error_pct should be <= nominal "
        "(= 100(1-q)) if calibration and test windows are exchangeable")
    g_ = pp[pp.nominal_window_error_pct.notna()][["scope", "policy", "window_error_pct", "nominal_window_error_pct",
                                                  "coverage_pct", "risk_pct"]]
    say("   " + g_.to_string(index=False).replace("\n", "\n   "))

    # ------------------------------------------------------------------ Part C: case study
    if len(resid):
        resid.to_csv(out / "e36_residual_windows.csv", index=False)
        r0 = resid.sort_values(["wrong", "L"], ascending=False).iloc[0]
    else:                         # no wrong hour of Ours: show the first Mine A window instead (layout check)
        jA = next((j for j in jobs if j["mine"] == "A"), jobs[0])
        t_, L_ = next(r3.iter_windows(jA))
        r0 = pd.Series(dict(scope=jA["scope"], key=jA["skey"], t=t_, L=L_, wrong=0, cause="none"))
    if True:
        J = next((j for j in jobs if j["skey"] == r0.key and j["scope"] == r0.scope), None)
        if J is not None:
            sv = (J.get("sa") or {}).get((int(r0.t), int(r0.L)))
            cs_ = case_study(J, int(r0.t), int(r0.L), J["thr"], out, sv, 0.9)
            say(f"\nPart C. Case study: {r0.scope}, {r0.key}, start {int(r0.t)}, outage {int(r0.L)} h, "
                f"{int(r0.wrong)} wrong hours of Ours; broke: {r0.cause}")
            show = [c for c in ("hour", "true_ug", "neighbour_median_ug", "neighbour_lo_ug", "neighbour_hi_ug",
                                "neighbour_violated", "hourly_bound_violated", "SAITS_lo_ug", "SAITS_hi_ug",
                                "reference", "EX", "Ours", "Observer_SAITS", "Observer_KF") if c in cs_]
            say("   " + cs_[(cs_.hour >= -3) & (cs_.hour < int(r0.L) + 6)][show].round(1).to_string(index=False)
                .replace("\n", "\n   "))
    if len(resid):
        say("\n   Wrong windows of the chosen Ours by cluster and cause:")
        say("   " + resid.groupby(["scope", "cluster", "cause"]).wrong.agg(["size", "sum"]).to_string()
            .replace("\n", "\n   "))

    # ------------------------------------------------------------------ Part F: leave one cluster out
    main = set(sel_names.values()) | {f"Observer | {e} q=0.9" for e in EVID} | {f"Reconfirm | {e} q=0.9" for e in EVID} \
        | {"Fusion AND q=0.9", "Fusion OR q=0.9", "Point | SAITS", "Point | KF"}
    lt, ls = loo(df, main)
    lt.to_csv(out / "e36_loo_all.csv", index=False)
    ls.to_csv(out / "e36_loo_summary.csv", index=False)
    say("\nPart F. Leave one cluster out (Mine A: sensor; Mine B: week): range of selective risk (%) and coverage (%)")
    say("   " + ls.to_string(index=False).replace("\n", "\n   "))

    figure(pp, sel_names, out)
    (out / "r36_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    say(f"\nDone in {time.time() - t0:.0f} s. Upload r36_summary.txt, e36_*.csv (not e36_loo_all.csv) and the e36_*.png "
        f"figures (r36_windows.csv.gz can stay local): {out.resolve()}")
