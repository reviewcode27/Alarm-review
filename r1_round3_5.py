#!/usr/bin/env python3
"""Revision 1 - Round 3.5: is state-aware abstention better than uncertainty-aware abstention?

Same matched windows, reference and held-out scopes as Round 3 (Mine A test [classQ90], Mine A test [tau49],
Mine B last 30%; random outages; 24 h warm-up, outage L = 1..24, 12 h after). Four parts:

Part A  Matched-coverage comparison (risk-coverage curves).
          coverage       = hours shown NORMAL or ALERT / evaluated hours (outage + 12 h after)
          selective risk = wrong NORMAL/ALERT hours / hours shown NORMAL or ALERT
        Families, each with one knob, all fed through the SAME exact set-based alert observer, so the
        uncertainty is propagated through the whole missing trajectory, not one hour at a time:
          Ours              q (temporal-bound quantile) at the spatial setting chosen on TRAINING data in Round 2b
                            (Mine B: q only, no neighbours). The full q x sq grid is also reported.
          Temporal only     Mine A, q path, no spatial evidence          (evidence ablation)
          Spatial only      Mine A, sq path, no temporal evidence        (evidence ablation)
          KF-CP             Kalman local level + split-conformal interval, coverage level q
          SAITS-CP online   SAITS imputation that sees only readings up to the current hour, + split-conformal
                            interval per hours-since-last-reading; trained on 80% of the training data, calibrated
                            on the other 20% (never on held-out data)
          SAITS-CP hindsight same, but SAITS sees the whole 60-h window (also the hours after the return) and the
                            interval is calibrated per distance to the nearest reading (favours SAITS)
        Single points: EX (exact, no assumption), D4C, D4R, LOCF, linear interpolation (hindsight), point
        imputers (hindsight). Matched comparisons with paired cluster-bootstrap intervals:
          at matched coverage : selective risk of each family at the coverage of the selected Ours point and at
                                80 / 85 / 90 / 95 %, interpolated along each family's knob (no extrapolation)
          at matched risk     : coverage each family needs to reach the risk of the selected Ours point
Part B  Three-output table: reference NORMAL / ALERT x displayed NORMAL / ALERT / UNKNOWN (missed alert, false
        alert, withheld alert, withheld normal), all windows and the high-dust subset.
Part C  Residual errors of the selected Ours: for every window with a wrong hour, which assumption the TRUE hidden
        trajectory broke (hourly bound, envelope, endpoint, spatial interval). Conditional soundness predicts that
        every wrong hour has at least one: "wrong hours with no broken assumption" must be 0.
        Also: empirical miss rate of the KF-CP and SAITS-CP intervals on held-out gap hours vs the nominal 1 - q.
Part D  Learned point imputers over seeds (default SAITS and ImputeFormer, 3 seeds; hindsight, as in Round 3), and
        SAITS with PM2.5 only on Mine A (does the neighbour channel explain the Mine A gain?).

Jupyter (after the setup cell; restart the kernel first):
    import importlib, r1_round2b_evidence as e2b, r1_round3 as r3, r1_round3_5 as r35
    importlib.reload(e2b); importlib.reload(r3); importlib.reload(r35)
    r35.run(MINE_A, MINE_B, OUT / "r35", n_jobs=8,
            selection_csv=OUT / "r2b_evidence_v3" / "e2b_selection.csv")
    # options: point_models=("SAITS", "ImputeFormer"), n_seeds=3, dl_epochs=40, cpu_models=() ,
    #          scopes=("classQ90", "tau49", "MineB"), boot=1000
Needs pypots + torch for the learned parts (skipped with a message otherwise; Parts A-C still run).
"""
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import r1_round2_e2 as e2
import r1_round2b_evidence as e2b
import r1_round3 as r3
import r1_round1 as r1
import r1_data_audit as audit
from r1_round2_e2 import WARM, POST, K, TAU, LENGTHS, STRIDE

VERSION = "r3.5 v1 (2026-12-04)"
SEED = r3.SEED
INF = float("inf")
TQS, SQS = e2b.TQS, e2b.SPATIAL_QS
KQ = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)          # KF-CP and SAITS-CP coverage levels
T_IN = r3.BRITS_STEPS                                 # 60 h input, as in Round 3
CAL_FRAC, CAL_STRIDE, CAL_MAX, CHUNK = 0.2, 12, 4000, 20000
KF_SEL = {"Mine A test [classQ90]": "KF-CP q=0.9", "Mine A test [tau49]": "KF-CP q=0.95",
          "Mine B last 30%": "KF-CP q=0.8"}            # chosen on training windows in Round 3 v4
D4C, D4R, LOCF, LIN = "D4C contradiction-only", "D4R re-confirm", r3.LOCF, r3.LIN
log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def family(nm):
    for f in ("Ours", "Temporal only", "Spatial only", "KF-CP", "SAITS-CP online", "SAITS-CP hindsight"):
        if nm.startswith(f + " "):
            return f
    return nm


# ============================================================================ worker
def broken_parts(yc, L, delta, env, ext_w, endpoint):
    """Which constraints does the TRUE hidden trajectory break? (log1p, window coordinates)"""
    y0, yr = yc[WARM - 1], yc[WARM + L]
    f = dict(delta=False, envelope=False, endpoint=False, spatial=False)
    for m in range(1, L + 2):
        t = WARM - 1 + m
        if delta is not None and abs(yc[t] - yc[t - 1]) > delta + 1e-12:
            f["delta"] = True
        if env is not None and abs(yc[t] - y0) > env[min(m, len(env) - 1)] + 1e-12:
            f["envelope"] = True
        if m <= L:
            if endpoint and env is not None and abs(yc[t] - yr) > env[min(L + 1 - m, len(env) - 1)] + 1e-12:
                f["endpoint"] = True
            if ext_w is not None and not (ext_w[0][t] - 1e-12 <= yc[t] <= ext_w[1][t] + 1e-12):
                f["spatial"] = True
    return f


def worker(J):
    thr, x = J["thr"], J["x"]
    base = e2.policies(thr, K, {})
    rec, resid = [], []
    chk = dict(ex_wrong=0, unexplained_wrong_h=0)
    Q, R, cq = J["kf"]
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
        disp = {D4C: (base[D4C](y)[0], 0, -1), D4R: (base[D4R](y)[0], 0, -1)}
        d, v = e2b.observe(y, thr, K)
        disp["EX exact"] = (d, v, -1)
        # evidence-constrained observers (Ours grid and the ablation paths)
        for nm, kw in J["grid"]:
            ext_w = None
            if kw.get("sq") is not None and J["ext"] is not None:
                lo, hi = J["ext"][kw["sq"]]
                ext_w = (lo[t:t + w], hi[t:t + w])
            d1, env = J["dq"][kw["q"]] if kw.get("q") is not None else (None, None)
            d, v = e2b.observe(y, thr, K, d1, env, ext_w, kw.get("endpoint", False))
            disp[nm] = (d, v, -1)
            if nm == J["sel_name"]:
                wr = int(((d[WARM:] != 2) & (d[WARM:] != ref[WARM:])).sum())
                if wr:
                    f = broken_parts(yc, L, d1, env, ext_w, kw.get("endpoint", False))
                    cause = "+".join(k_ for k_, b in f.items() if b) or "none"
                    if cause == "none":
                        chk["unexplained_wrong_h"] += wr
                    resid.append(dict(scope=J["scope"], group=J["group"], cluster=cl, key=J["skey"], t=t, L=L, s0=s0,
                                      gap_wrong=int(((d[g] != 2) & (d[g] != ref[g])).sum()),
                                      post_wrong=int(((d[WARM + L:] != 2) & (d[WARM + L:] != ref[WARM + L:])).sum()),
                                      detected_violations=int(v), cause=cause, **{f"broken_{k_}": int(b) for k_, b in f.items()}))
        # KF-CP grid
        cen, sd, jj = r3.kf_gap(np.log1p(np.clip(y, 0, None)), Q, R)
        for q in KQ:
            c = cq[q][np.clip(jj, 0, len(cq[q]) - 1)]
            miss = np.isnan(y)
            lo = np.where(miss & ~np.isnan(cen), cen - c * sd, -INF)
            hi = np.where(miss & ~np.isnan(cen), cen + c * sd, INF)
            d, v = e2b.observe(y, thr, K, ext=(lo, hi))
            disp[f"KF-CP q={q:g}"] = (d, v, int(((yc[g] < lo[g]) | (yc[g] > hi[g])).sum()))
        # point fills
        xi = y.copy(); xi[g] = y[WARM - 1]
        disp[LOCF] = (r3.alarm(xi, thr), 0, -1)
        xi = y.copy()
        xi[g] = np.expm1(yc[WARM - 1] + (yc[WARM + L] - yc[WARM - 1]) * np.arange(1, L + 1) / (L + 1))
        disp[LIN] = (r3.alarm(xi, thr), 0, -1)
        for nm, vals in (J.get("dl") or {}).get((t, L), {}).items():
            xi = y.copy(); xi[g] = np.clip(vals, 0, None)
            disp[nm] = (r3.alarm(xi, thr), 0, -1)
        # SAITS-CP
        cpv = (J.get("cp") or {}).get((t, L))
        if cpv is not None:
            m = np.arange(1, L + 1)
            for mode, key in (("online", m), ("hindsight", np.minimum(m, L + 1 - m))):
                yhat = cpv.get(mode)
                if yhat is None:
                    continue
                for q in KQ:
                    carr = J["cpq"][mode][q]
                    c = carr[np.clip(key, 0, len(carr) - 1)]
                    lo, hi = np.full(w, -INF), np.full(w, INF)
                    lo[g], hi[g] = yhat - c, yhat + c
                    d, v = e2b.observe(y, thr, K, ext=(lo, hi))
                    disp[f"SAITS-CP {mode} q={q:g}"] = (d, v, int(((yc[g] < lo[g]) | (yc[g] > hi[g])).sum()))
        rr = ref[WARM:]
        for nm, (d, v, miss) in disp.items():
            dd = d[WARM:]
            wg = int(((d[g] != 2) & (d[g] != ref[g])).sum())
            wp = int(((dd[L:] != 2) & (dd[L:] != rr[L:])).sum())
            nonu = np.where(dd[L:] != 2)[0]
            rec.append((J["scope"], J["group"], cl, L, nm, s0, hd,
                        int(d[WARM + L] != 2 and d[WARM + L] != ref[WARM + L]), wg, wp,
                        int((d[g] == 2).sum()), int((dd[L:] == 2).sum()), L + POST,
                        int(((rr == 1) & (dd == 1)).sum()), int(((rr == 0) & (dd == 0)).sum()),
                        int(((rr == 1) & (dd == 0)).sum()), int(((rr == 0) & (dd == 1)).sum()),
                        int(((rr == 1) & (dd == 2)).sum()), int(((rr == 0) & (dd == 2)).sum()),
                        int(nonu[0]) if len(nonu) else POST, int(v), miss))
            if nm == "EX exact":
                chk["ex_wrong"] += wg + wp
    cols = ["scope", "group", "cluster", "L", "policy", "s0", "high_dust", "first_wrong", "gap_wrong", "post_wrong",
            "gap_unknown", "post_unknown", "n_h", "correct_alert", "correct_normal", "missed_alert", "false_alert",
            "withheld_alert", "withheld_normal", "wait", "violations", "interval_miss"]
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
    chk = {k_: sum(c[k_] for _, _, c in res) for k_ in ("ex_wrong", "unexplained_wrong_h")}
    df = pd.concat([r for r, _, _ in res if len(r)], ignore_index=True)
    for c in ("scope", "group", "cluster", "policy"):
        df[c] = df[c].astype(str).astype("category")
    rs = [r for _, r, _ in res if len(r)]
    return df, (pd.concat(rs, ignore_index=True) if rs else pd.DataFrame()), chk


# ============================================================================ learned imputers
def _norm(feats_list):
    allv = np.concatenate(feats_list, axis=0)
    return np.nanmean(allv, 0), np.nanstd(allv, 0) + 1e-6


def fit_imputer(name, feats_list, seed, epochs, dev):
    import torch
    mu, sd = _norm(feats_list)
    win = []
    for f in feats_list:
        for t in range(0, len(f) - T_IN + 1, 6):
            z = (f[t:t + T_IN] - mu) / sd
            if np.isfinite(z[:, 0]).mean() >= 0.8:
                win.append(z)
    Xtr = np.stack(win).astype("float32")
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    model = r3._dl_model(name, T_IN, Xtr.shape[2], epochs, dev)
    model.fit({"X": Xtr})
    return model, mu, sd, len(Xtr)


def impute(model, X):
    outs = []
    for i in range(0, len(X), CHUNK):
        Xi = X[i:i + CHUNK]
        res = model.predict({"X": Xi}) if hasattr(model, "predict") else model.impute({"X": Xi})
        imp = np.asarray(res["imputation"] if isinstance(res, dict) else res)
        while imp.ndim > 3:
            imp = imp.mean(axis=1)
        outs.append(imp.astype("float32"))
    return np.concatenate(outs) if outs else np.zeros((0, T_IN, X.shape[2]), "float32")


def build_hind(keys, feats, mu, sd, F):
    X = np.full((len(keys), T_IN, F), np.nan, dtype="float32")
    for i, (sk, t, L) in enumerate(keys):
        seg = feats[sk][t:t + T_IN, :F]
        X[i, :len(seg)] = (seg - mu[:F]) / sd[:F]
        X[i, WARM:WARM + L, 0] = np.nan
    return X


def online_values(model, keys, feats, mu, sd, F):
    """For every gap hour m: impute with PM2.5 hidden from the outage start and every channel hidden after hour m.
    Returns {i: log1p values (L,)}."""
    out = {i: np.zeros(L, dtype="float32") for i, (_, _, L) in enumerate(keys)}
    buf, idx = [], []

    def flush():
        if not buf:
            return
        imp = impute(model, np.stack(buf))
        for (i, m), row in zip(idx, imp):
            out[i][m - 1] = row[WARM + m - 1, 0] * sd[0] + mu[0]
        buf.clear(); idx.clear()

    for i, (sk, t, L) in enumerate(keys):
        z = np.full((T_IN, F), np.nan, dtype="float32")
        seg = feats[sk][t:t + T_IN, :F]
        z[:len(seg)] = (seg - mu[:F]) / sd[:F]
        z[WARM:, 0] = np.nan
        for m in range(1, L + 1):
            zz = z.copy()
            zz[WARM + m:, :] = np.nan
            buf.append(zz); idx.append((i, m))
        if len(buf) >= CHUNK:
            flush()
    flush()
    return out


def conformal_scale(res_by_key, qs, kmax):
    """Split-conformal radius per key (finite-sample level), made non-decreasing in the key."""
    allr = np.concatenate([v for v in res_by_key.values() if len(v)]) if res_by_key else np.array([3.0])
    out = {}
    for q in qs:
        c = np.full(kmax + 1, np.nan)
        for k_ in range(1, kmax + 1):
            v = res_by_key.get(k_, np.array([]))
            if len(v) >= 20:
                c[k_] = np.quantile(v, min(1.0, math.ceil((len(v) + 1) * q) / len(v)), method="higher")
        first = np.quantile(allr, q)
        c[0] = 0.0
        for k_ in range(1, kmax + 1):
            if np.isnan(c[k_]):
                c[k_] = c[k_ - 1] if k_ > 1 else first
        out[q] = np.maximum.accumulate(c)
    return out


def full_windows(f, lengths, stride):
    ok = np.isfinite(f[:, 0])
    cs = np.r_[0, np.cumsum(ok)]
    for L in lengths:
        w = WARM + L + POST
        for t in range(0, len(f) - w + 1, stride):
            if cs[t + w] - cs[t] == w:
                yield t, L


def dl_mine(label, train_feats, eval_feats, eval_keys, point_models, n_seeds, epochs, cpu_models, ablation_pm_only, rng):
    """train_feats: list of (n, F) log1p arrays; eval_feats: {skey: array}; eval_keys: [(skey, t, L)].
    Returns point {(skey,t,L): {name: ug values}}, cp {(skey,t,L): {mode: log1p values}}, cpq {mode: {q: radius}}, info."""
    import torch
    gpu = "cuda" if torch.cuda.is_available() else "cpu"
    F = train_feats[0].shape[1]
    point, cp, cpq, info = {}, {}, {}, []
    # --- point imputers over seeds (trained on all training data, hindsight inputs as in Round 3)
    runs = [(m, s) for m in point_models for s in range(n_seeds)]
    if ablation_pm_only and F > 1:
        runs.append(("SAITS PM2.5-only", 0))
    for name, s in runs:
        arch = "SAITS" if name == "SAITS PM2.5-only" else name
        Fm = 1 if name == "SAITS PM2.5-only" else F
        dev = "cpu" if arch in cpu_models else gpu
        t1 = time.time()
        say(f"   {name} seed {s} {label}: {Fm} feature(s), {epochs} epochs on {dev} ...")
        try:
            model, mu, sd, ntr = fit_imputer(arch, [f[:, :Fm] for f in train_feats], SEED + s, epochs, dev)
        except Exception as e:
            say(f"      {name} failed ({type(e).__name__}: {e}); left out")
            continue
        imp = impute(model, build_hind(eval_keys, eval_feats, mu, sd, Fm))
        nm = f"{name} + alert (hindsight) s{s}"
        for i, kk in enumerate(eval_keys):
            L = kk[2]
            point.setdefault(kk, {})[nm] = np.expm1(imp[i, WARM:WARM + L, 0] * sd[0] + mu[0])
        say(f"      done ({time.time() - t1:.0f} s, {ntr:,} training windows)")
        info.append(dict(mine=label, model=name, seed=s, train_windows=ntr, seconds=round(time.time() - t1)))
    # --- SAITS-CP: fit on 80 % of the training data, calibrate on the other 20 %
    fit_p, cal_p = [], []
    for f in train_feats:
        c = int(len(f) * (1 - CAL_FRAC))
        if c >= T_IN:
            fit_p.append(f[:c])
        if len(f) - c >= WARM + 24 + POST:
            cal_p.append(f[c:])
    if not fit_p or not cal_p:
        say(f"   SAITS-CP {label}: not enough training data for a fit / calibration split; skipped")
        return point, cp, cpq, info
    t1 = time.time()
    dev = "cpu" if "SAITS" in cpu_models else gpu
    say(f"   SAITS-CP {label}: fit on {len(fit_p)} part(s), calibrate on {len(cal_p)} part(s) ({dev}) ...")
    try:
        model, mu, sd, ntr = fit_imputer("SAITS", fit_p, SEED, epochs, dev)
    except Exception as e:
        say(f"      SAITS-CP failed ({type(e).__name__}: {e}); left out")
        return point, cp, cpq, info
    cfe = {i: f for i, f in enumerate(cal_p)}
    ckeys = [(i, t, L) for i, f in cfe.items() for t, L in full_windows(f, LENGTHS, CAL_STRIDE)]
    if len(ckeys) > CAL_MAX:
        ckeys = [ckeys[i] for i in sorted(rng.choice(len(ckeys), CAL_MAX, replace=False))]
    imp = impute(model, build_hind(ckeys, cfe, mu, sd, F))
    onl = online_values(model, ckeys, cfe, mu, sd, F)
    rh, ro = {}, {}
    for i, (sk, t, L) in enumerate(ckeys):
        tru = cfe[sk][t + WARM:t + WARM + L, 0]
        yh = imp[i, WARM:WARM + L, 0] * sd[0] + mu[0]
        for m in range(1, L + 1):
            rh.setdefault(min(m, L + 1 - m), []).append(abs(tru[m - 1] - yh[m - 1]))
            ro.setdefault(m, []).append(abs(tru[m - 1] - onl[i][m - 1]))
    rh = {k_: np.array(v) for k_, v in rh.items()}
    ro = {k_: np.array(v) for k_, v in ro.items()}
    cpq = {"hindsight": conformal_scale(rh, KQ, 12), "online": conformal_scale(ro, KQ, 24)}
    say(f"      calibration: {len(ckeys):,} windows, {sum(map(len, ro.values())):,} gap hours; radius (log1p) at "
        f"q=0.9: online 1 h {cpq['online'][0.9][1]:.2f} / 12 h {cpq['online'][0.9][12]:.2f}; "
        f"hindsight d=1 {cpq['hindsight'][0.9][1]:.2f} / d=6 {cpq['hindsight'][0.9][6]:.2f}")
    imp = impute(model, build_hind(eval_keys, eval_feats, mu, sd, F))
    onl = online_values(model, eval_keys, eval_feats, mu, sd, F)
    for i, kk in enumerate(eval_keys):
        L = kk[2]
        cp[kk] = {"hindsight": imp[i, WARM:WARM + L, 0] * sd[0] + mu[0], "online": onl[i]}
    say(f"      SAITS-CP done ({time.time() - t1:.0f} s)")
    info.append(dict(mine=label, model="SAITS-CP", seed=0, train_windows=ntr, seconds=round(time.time() - t1),
                     calibration_windows=len(ckeys)))
    return point, cp, cpq, info


# ============================================================================ matched comparisons
def _cov_risk(W, U, H):
    cov = 1 - U / np.maximum(H, 1)
    risk = W / np.maximum(H - U, 1e-9)
    return cov, risk


def risk_at(cov, risk, c):
    o = np.argsort(cov)
    cv, rk = cov[o], risk[o]
    if not np.isfinite(c) or c < cv[0] - 1e-12 or c > cv[-1] + 1e-12:
        return np.nan
    return float(np.interp(c, cv, rk))


def cov_at(cov, risk, r):
    """Largest coverage at which the family's risk (made non-decreasing in coverage) stays <= r."""
    o = np.argsort(cov)
    cv, rk = cov[o], np.maximum.accumulate(risk[o])
    if not np.isfinite(r) or rk[0] > r + 1e-15:
        return np.nan
    i = int(np.searchsorted(rk, r + 1e-15, side="right")) - 1
    if i >= len(cv) - 1 or rk[i + 1] <= rk[i]:
        return float(cv[i])
    return float(cv[i] + (cv[i + 1] - cv[i]) * (r - rk[i]) / (rk[i + 1] - rk[i]))


def matched(d, paths, sel_name, targets, B, rng):
    """d: one scope. paths: {family: [policy names along its knob]}. Paired cluster bootstrap."""
    d = d.assign(wrong=d.gap_wrong + d.post_wrong, unknown=d.gap_unknown + d.post_unknown)
    pols = sorted({p for v in paths.values() for p in v} | {sel_name})
    d = d[d.policy.isin(pols)]
    g = d.groupby(["cluster", "policy"], observed=True)[["wrong", "unknown", "n_h"]].sum().unstack("policy").fillna(0)
    pols = [p for p in pols if ("wrong", p) in g.columns]
    paths = {f: [p for p in v if p in pols] for f, v in paths.items()}
    paths = {f: v for f, v in paths.items() if len(v) >= 2}
    if sel_name not in pols or "Ours" not in paths:
        return pd.DataFrame()
    W = np.stack([g[("wrong", p)].to_numpy(float) for p in pols], 1)
    U = np.stack([g[("unknown", p)].to_numpy(float) for p in pols], 1)
    H = np.stack([g[("n_h", p)].to_numpy(float) for p in pols], 1)
    col = {p: i for i, p in enumerate(pols)}
    C = W.shape[0]

    def evaluate(Ws, Us, Hs):
        cov, risk = _cov_risk(Ws, Us, Hs)
        s = col[sel_name]
        out = {}
        for f, v in paths.items():
            ix = [col[p] for p in v]
            for lab, c in targets.items():
                cc = cov[s] if c is None else c
                out[(f, "coverage", lab)] = risk_at(cov[ix], risk[ix], cc)
            out[(f, "risk", "Ours risk")] = cov_at(cov[ix], risk[ix], risk[s])
        return out, cov[s], risk[s]

    est, c_sel, r_sel = evaluate(W.sum(0), U.sum(0), H.sum(0))
    bs = []
    for _ in range(B):
        ix = rng.integers(0, C, C)
        bs.append(evaluate(W[ix].sum(0), U[ix].sum(0), H[ix].sum(0))[0])
    rows = []
    for (f, kind, lab), val in est.items():
        b = np.array([x[(f, kind, lab)] for x in bs])
        bo = np.array([x[("Ours", kind, lab)] for x in bs])
        if kind == "coverage":
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = bo / b
            diff = bo - b
            ours = est[("Ours", kind, lab)]
            rows.append(dict(match="coverage", target=lab,
                             target_value=round(100 * (c_sel if targets[lab] is None else targets[lab]), 2),
                             family=f, selective_risk_pct=round(100 * val, 4) if np.isfinite(val) else np.nan,
                             ours_over_family=round(ours / val, 3) if (np.isfinite(val) and val > 0) else np.nan,
                             ratio_lo=round(np.nanpercentile(ratio, 2.5), 3) if np.isfinite(ratio).any() else np.nan,
                             ratio_hi=round(np.nanpercentile(ratio, 97.5), 3) if np.isfinite(ratio).any() else np.nan,
                             risk_diff_pct_lo=round(100 * np.nanpercentile(diff, 2.5), 4) if np.isfinite(diff).any() else np.nan,
                             risk_diff_pct_hi=round(100 * np.nanpercentile(diff, 97.5), 4) if np.isfinite(diff).any() else np.nan,
                             boot_defined_pct=round(100 * np.isfinite(b).mean(), 1)))
        else:
            diff = bo - b
            rows.append(dict(match="risk", target=lab, target_value=round(100 * r_sel, 4), family=f,
                             coverage_pct=round(100 * val, 2) if np.isfinite(val) else np.nan,
                             ours_minus_family_cov_pct=round(100 * (est[("Ours", kind, lab)] - val), 2) if np.isfinite(val) else np.nan,
                             diff_lo=round(100 * np.nanpercentile(diff, 2.5), 2) if np.isfinite(diff).any() else np.nan,
                             diff_hi=round(100 * np.nanpercentile(diff, 97.5), 2) if np.isfinite(diff).any() else np.nan,
                             boot_defined_pct=round(100 * np.isfinite(b).mean(), 1)))
    return pd.DataFrame(rows)


# ============================================================================ figure
def figure(by_scope, sel_names, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    scopes = [s for s in sel_names if s in set(by_scope.scope)]
    fig, ax = plt.subplots(1, len(scopes), figsize=(3.6 * len(scopes), 3.3), squeeze=False)
    sty = {"Ours": ("#c62828", "-", "o"), "KF-CP": ("#1565c0", "-", "o"), "SAITS-CP online": ("#6a1b9a", "-", "^"),
           "SAITS-CP hindsight": ("#6a1b9a", "--", "v"), "Temporal only": ("#ef6c00", ":", "."),
           "Spatial only": ("#2e7d32", ":", ".")}
    for a_, sc in zip(ax[0], scopes):
        d = by_scope[by_scope.scope == sc].copy()
        sel = sel_names[sc]
        sel_sq = d.loc[d.policy == sel, "policy"].str.extract(r"sq=([0-9.]+)")[0]
        sel_sq = sel_sq.iloc[0] if len(sel_sq) else None
        grid = d[d.family == "Ours"]
        path = grid[grid.policy.str.contains("sq=" + re.escape(sel_sq) + "$")] if isinstance(sel_sq, str) else grid
        a_.plot(100 * grid.coverage, 100 * grid.selective_risk, "o", color="#c62828", alpha=0.25, ms=3)
        for f, (c, ls, mk) in sty.items():
            p = path if f == "Ours" else d[d.family == f]
            if len(p) < 2:
                continue
            p = p.sort_values("coverage")
            a_.plot(100 * p.coverage, 100 * p.selective_risk, ls=ls, marker=mk, color=c, ms=3, lw=1,
                    label=f + (" (q path)" if f == "Ours" else ""))
        r = d[d.policy == sel]
        if len(r):
            a_.plot(100 * r.coverage, 100 * r.selective_risk, "*", color="#c62828", ms=11, label="Ours (chosen on training)")
        pts = {"EX exact": ("s", "k"), D4C: ("o", "#455a64"), D4R: ("D", "#455a64"), LOCF: ("^", "#ef6c00"),
               LIN: ("v", "#ef6c00")}
        for nm, (mk, c) in pts.items():
            r = d[d.policy == nm]
            if len(r):
                a_.plot(100 * r.coverage, 100 * r.selective_risk, mk, color=c, ms=4,
                        label=nm.replace(" contradiction-only", "").replace(" re-confirm", "").replace(" + alert", ""))
        imp = d[d.policy.str.contains(r"\+ alert \(hindsight\) s0")]
        if len(imp):
            a_.plot(100 * imp.coverage, 100 * imp.selective_risk, "x", color="#6a1b9a", ms=5,
                    label="learned imputers* (seed 0)")
        a_.set_yscale("symlog", linthresh=0.01)
        a_.set_ylim(bottom=0)
        a_.set(xlabel="coverage: hours shown NORMAL/ALERT (%)", ylabel="selective risk: wrong / shown (%)", title=sc)
        a_.legend(frameon=False, fontsize=5.5, loc="upper left")
    fig.text(0.01, 0.005, "* hindsight: sees readings after the outage (linear interp.: the first one; learned imputers "
             "and SAITS-CP hindsight: the whole 60-h window)", fontsize=5.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "e35_risk_coverage.png", dpi=200)
    fig.savefig(out / "e35_risk_coverage.pdf")
    plt.close(fig)


# ============================================================================ main
def run(a_path, b_path, out, n_jobs=None, selection_csv=None, point_models=("SAITS", "ImputeFormer"), n_seeds=3,
        dl_epochs=r3.BRITS_EPOCHS, cpu_models=(), learned=True, ablation_pm_only=True,
        scopes=("classQ90", "tau49", "MineB"), boot=1000):
    t0 = time.time()
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(SEED)
    SEL = dict(r3.SELECTED)
    if selection_csv is not None and Path(selection_csv).exists():
        SEL.update(r3.load_selection(selection_csv))
    say(f"Round 3.5 {VERSION}; observer: {getattr(e2b, 'OBSERVER_VERSION', 'OLD: reload r1_round2b_evidence')}")
    say("   Ours (chosen on TRAINING windows, Round 2b) = " + "; ".join(
        f"{k_}: q={v['q']:g}" + (f" sq={v['sq']:g}" if v['sq'] else "") for k_, v in SEL.items()))

    # ------------------------------------------------------------------ set-up (as Round 3)
    a = r1.add_split(audit.read_mine_a(a_path))
    seg_test, seg_train = r1.series_for(a, "test"), r1.series_for(a, "train")
    ni = r3.sr.native_intervals(a)
    grp_of = dict(zip(ni.entity_id, np.where(ni.native_interval_min == 60, "Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")))
    gname = lambda key: grp_of.get(key.split("#")[0], "Mine A sub-hourly (loc1-3)")
    classes = ("Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")
    tr_by = {g: [s_["pm25_value"].to_numpy(float) for k_, s_ in seg_train.items() if gname(k_) == g] for g in classes}
    dA = {g: e2.deltas_from(tr_by[g], TQS) for g in classes}
    thr_cls = {g: float(np.nanquantile(np.concatenate(tr_by[g]), 0.9)) for g in classes}
    kfA = {}
    for g in classes:
        Q, R = r3.kf_params(tr_by[g])
        kfA[g] = (Q, R, r3.kf_calibrate(tr_by[g], Q, R, qs=KQ))
    med, _ = e2b.neighbour_medians(a)
    cal, _ = e2b.calibrate_spatial(seg_train, med, gname)
    xb = e2.mine_b_series(b_path)
    nB = len(xb)
    cut = int(0.7 * nB)
    thr_b70 = float(np.nanpercentile(xb[:cut], 90))
    dB = e2.deltas_from([xb[:cut]], TQS)
    Qb, Rb = r3.kf_params([xb[:cut]])
    kfB = (Qb, Rb, r3.kf_calibrate([xb[:cut]], Qb, Rb, qs=KQ))
    _, _, weather_cols = r3._mine_b_extra(b_path)
    say(f"   thresholds: classQ90 {', '.join(f'{g}: {v:.1f}' for g, v in thr_cls.items())}; tau49 {TAU:g}; "
        f"Mine B {thr_b70:.1f}")

    gridA = ([(f"Ours q={q:g} sq={sq:g}", dict(q=q, sq=sq, endpoint=True)) for sq in SQS for q in TQS]
             + [(f"Temporal only q={q:g}", dict(q=q, endpoint=True)) for q in TQS]
             + [(f"Spatial only sq={sq:g}", dict(sq=sq)) for sq in SQS])
    gridB = [(f"Ours q={q:g}", dict(q=q, endpoint=True)) for q in TQS]
    sel_names, paths = {}, {}

    def nameA(sel):
        return f"Ours q={sel['q']:g} sq={sel['sq']:g}" if sel["sq"] else f"Temporal only q={sel['q']:g}"

    jobs = []
    for tn in ("classQ90", "tau49"):
        if tn not in scopes:
            continue
        sc = f"Mine A test [{tn}]"
        sel = SEL[tn]
        sel_names[sc] = nameA(sel)
        sq_ = sel["sq"]
        paths[sc] = {"Ours": [f"Ours q={q:g} sq={sq_:g}" for q in TQS] if sq_ else [f"Temporal only q={q:g}" for q in TQS],
                     "Temporal only": [f"Temporal only q={q:g}" for q in TQS],
                     "Spatial only": [f"Spatial only sq={s:g}" for s in SQS],
                     "KF-CP": [f"KF-CP q={q:g}" for q in KQ],
                     "SAITS-CP online": [f"SAITS-CP online q={q:g}" for q in KQ],
                     "SAITS-CP hindsight": [f"SAITS-CP hindsight q={q:g}" for q in KQ]}
        for k_, s_ in seg_test.items():
            e = k_.split("#")[0]
            g = gname(k_)
            jobs.append(dict(skey=k_, x=s_["pm25_value"].to_numpy(float), ext=e2b.ext_arrays(s_, med, cal, e),
                             cluster=e, group=g, scope=sc, thr=thr_cls[g] if tn == "classQ90" else TAU, dq=dA[g],
                             kf=kfA[g], grid=gridA, sel_name=sel_names[sc], lengths=LENGTHS, stride=STRIDE, mine="A"))
    if "MineB" in scopes:
        sc = "Mine B last 30%"
        sel_names[sc] = f"Ours q={SEL['MineB']['q']:g}"
        paths[sc] = {"Ours": [n for n, _ in gridB], "KF-CP": [f"KF-CP q={q:g}" for q in KQ],
                     "SAITS-CP online": [f"SAITS-CP online q={q:g}" for q in KQ],
                     "SAITS-CP hindsight": [f"SAITS-CP hindsight q={q:g}" for q in KQ]}
        for c0 in range(cut, nB, 720):
            jobs.append(dict(skey="B", x=xb, ext=None, cluster="B", block_h=r3.BLOCK_B, group="Mine B", scope=sc,
                             thr=thr_b70, dq=dB, kf=kfB, grid=gridB, sel_name=sel_names[sc], lengths=LENGTHS,
                             stride=STRIDE, t_rng=(c0, min(c0 + 720, nB), nB), mine="B"))

    # ------------------------------------------------------------------ learned parts
    info = []
    if learned:
        try:
            import pypots.imputation  # noqa: F401
            import torch
            have = True
            say(f"\nLearned imputers: torch {torch.__version__}, GPU {torch.cuda.is_available()} ... ({time.time() - t0:.0f} s)")
        except Exception as e:
            have = False
            say(f"\nLearned parts skipped: pypots/torch not available ({type(e).__name__})")
        if have:
            for mine in ("A", "B"):
                jm = [j for j in jobs if j["mine"] == mine]
                if not jm:
                    continue
                if mine == "A":
                    trf = [np.c_[np.log1p(np.clip(s_["pm25_value"].to_numpy(float), 0, None)),
                                 np.log1p(np.clip(med[k_.split("#")[0]].reindex(s_.index).to_numpy(float), 0, None))]
                           for k_, s_ in seg_train.items()]
                    evf = {k_: np.c_[np.log1p(np.clip(s_["pm25_value"].to_numpy(float), 0, None)),
                                     np.log1p(np.clip(med[k_.split("#")[0]].reindex(s_.index).to_numpy(float), 0, None))]
                           for k_, s_ in seg_test.items()}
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
                point, cp, cpq, inf_ = dl_mine(label, trf, evf, keys, point_models, n_seeds, dl_epochs, cpu_models,
                                              ablation_pm_only and mine == "A", rng)
                info += inf_
                for J in jm:
                    J["dl"] = {(t, L): point[(J["skey"], t, L)] for t, L in r3.iter_windows(J) if (J["skey"], t, L) in point}
                    J["cp"] = {(t, L): cp[(J["skey"], t, L)] for t, L in r3.iter_windows(J) if (J["skey"], t, L) in cp}
                    J["cpq"] = cpq
        if info:
            pd.DataFrame(info).to_csv(out / "e35_learned_info.csv", index=False)

    # ------------------------------------------------------------------ windows
    jobs.sort(key=lambda j: -len(j["x"]) if "t_rng" not in j else -(j["t_rng"][1] - j["t_rng"][0]))
    say(f"\nMatched windows: {len(jobs)} jobs, {n_jobs} workers ... ({time.time() - t0:.0f} s)  [slow part]")
    df, resid, chk = run_jobs(jobs, n_jobs)
    df.to_csv(out / "r35_windows.csv.gz", index=False)
    say(f"   {len(df):,} records ({time.time() - t0:.0f} s)")
    say(f"\nCheck (must be 0): EX wrong hours: {chk['ex_wrong']}")
    say(f"Check (must be 0): wrong hours of the chosen Ours with NO broken assumption (conditional soundness): "
        f"{chk['unexplained_wrong_h']}")

    # ------------------------------------------------------------------ Part A
    by = e2.summarize(df, by=("scope", "policy"))
    for c in ("scope", "policy"):
        by[c] = by[c].astype(str)
    nh = df.groupby(["scope", "policy"], observed=True).n_h.mean().rename("hours_per_window").reset_index()
    nh[["scope", "policy"]] = nh[["scope", "policy"]].astype(str)
    by = by.merge(nh, on=["scope", "policy"])
    by["coverage"] = (1 - by.unknown_h / by.hours_per_window).round(5)
    by["selective_risk"] = (by.wrong_h / (by.hours_per_window - by.unknown_h).clip(lower=1e-9)).round(7)
    by["family"] = by.policy.map(family)
    by["chosen"] = [sel_names.get(s_) == p or KF_SEL.get(s_) == p for s_, p in zip(by.scope, by.policy)]
    by.to_csv(out / "e35_by_scope.csv", index=False)
    say("\nPart A. Coverage and selective risk per policy (held-out; % of outage + 12 h hours)")
    for sc in sel_names:
        d = by[by.scope == sc].sort_values(["family", "coverage"])
        say(f"\n{sc}  (Ours chosen on training: {sel_names[sc]}; KF-CP chosen on training: {KF_SEL.get(sc)})")
        t_ = d.assign(coverage_pct=(100 * d.coverage).round(2), risk_pct=(100 * d.selective_risk).round(4))[
            ["policy", "coverage_pct", "risk_pct", "wrong_h", "unknown_h", "withheld_alert_h", "chosen"]]
        say("   " + t_.to_string(index=False).replace("\n", "\n   "))

    M = []
    targets = {"Ours chosen": None, "80%": 0.80, "85%": 0.85, "90%": 0.90, "95%": 0.95}
    for sc in sel_names:
        m = matched(df[df.scope == sc], paths[sc], sel_names[sc], targets, boot, rng)
        if len(m):
            m.insert(0, "scope", sc)
            M.append(m)
    M = pd.concat(M, ignore_index=True) if M else pd.DataFrame()
    M.to_csv(out / "e35_matched.csv", index=False)
    if len(M):
        say("\nMatched COVERAGE: selective risk (%) of each family at the same coverage; Ours / family with paired "
            "cluster-bootstrap 95% interval")
        mc = M[M.match == "coverage"][["scope", "target", "target_value", "family", "selective_risk_pct",
                                       "ours_over_family", "ratio_lo", "ratio_hi", "boot_defined_pct"]]
        say("   " + mc.to_string(index=False).replace("\n", "\n   "))
        say("\nMatched RISK: coverage (%) each family reaches at the selective risk of the chosen Ours; "
            "Ours minus family, paired 95% interval")
        mr = M[M.match == "risk"][["scope", "target_value", "family", "coverage_pct", "ours_minus_family_cov_pct",
                                   "diff_lo", "diff_hi", "boot_defined_pct"]]
        say("   " + mr.to_string(index=False).replace("\n", "\n   "))

    # ------------------------------------------------------------------ Part B
    cells = ["correct_alert", "correct_normal", "missed_alert", "false_alert", "withheld_alert", "withheld_normal"]
    show = set(sel_names.values()) | set(KF_SEL.values()) | {"EX exact", D4C, D4R, LOCF, LIN,
                                                              "SAITS-CP online q=0.9", "SAITS + alert (hindsight) s0",
                                                              "ImputeFormer + alert (hindsight) s0"}
    CF = []
    for sub, dd in (("all windows", df), ("high dust", df[df.high_dust == 1])):
        c = dd.groupby(["scope", "policy"], observed=True)[cells + ["n_h"]].mean().reset_index()
        c.insert(1, "subset", sub)
        CF.append(c)
    CF = pd.concat(CF, ignore_index=True)
    for c in ("scope", "policy"):
        CF[c] = CF[c].astype(str)
    CF[cells + ["n_h"]] = CF[cells + ["n_h"]].round(4)
    CF.to_csv(out / "e35_confusion.csv", index=False)
    say("\nPart B. Three-output table, hours per window (reference x display); chosen settings only")
    for sc in sel_names:
        keep = show | {sel_names[sc]}
        t_ = CF[(CF.scope == sc) & CF.policy.isin(keep)].drop(columns="scope")
        say(f"\n{sc}")
        say("   " + t_.to_string(index=False).replace("\n", "\n   "))

    # ------------------------------------------------------------------ Part C
    if len(resid):
        resid.to_csv(out / "e35_residual_windows.csv", index=False)
        rs = resid.assign(wrong=resid.gap_wrong + resid.post_wrong).groupby(["scope", "cause"]).agg(
            windows=("wrong", "size"), wrong_h=("wrong", "sum"), gap_wrong_h=("gap_wrong", "sum"),
            post_wrong_h=("post_wrong", "sum"), detected_by_observer=("detected_violations", lambda v: int((v > 0).sum()))
        ).reset_index()
        rs.to_csv(out / "e35_residual_summary.csv", index=False)
        say("\nPart C. Every wrong hour of the chosen Ours, by the assumption the TRUE trajectory broke")
        say("   " + rs.to_string(index=False).replace("\n", "\n   "))
    else:
        say("\nPart C. The chosen Ours has no wrong hour in these windows.")
    iv = df[df.interval_miss >= 0].assign(gapL=lambda d: d.L)
    iv = iv.groupby(["scope", "policy"], observed=True).agg(miss=("interval_miss", "sum"), gap_h=("gapL", "sum")).reset_index()
    iv["miss_rate_pct"] = (100 * iv.miss / iv.gap_h.clip(lower=1)).round(2)
    iv["nominal_pct"] = iv.policy.astype(str).str.extract(r"q=([0-9.]+)")[0].astype(float).map(lambda q: round(100 * (1 - q), 2))
    iv.to_csv(out / "e35_interval_coverage.csv", index=False)
    say("\nInterval miss rate on held-out gap hours (true value outside the interval) vs nominal 1 - q:")
    say("   " + iv.pivot_table(index="policy", columns="scope", values="miss_rate_pct", observed=True)
        .to_string().replace("\n", "\n   "))

    # ------------------------------------------------------------------ Part D
    pi_ = by[by.policy.str.contains(r"\+ alert \(hindsight\) s\d")].copy()
    if len(pi_):
        pi_["model"] = pi_.policy.str.replace(r" \+ alert \(hindsight\) s\d+", "", regex=True)
        sd_ = pi_.groupby(["scope", "model"]).agg(seeds=("wrong_h", "size"), wrong_h_mean=("wrong_h", "mean"),
                                                  wrong_h_min=("wrong_h", "min"), wrong_h_max=("wrong_h", "max")).round(4).reset_index()
        sd_.to_csv(out / "e35_imputer_seeds.csv", index=False)
        say("\nPart D. Learned point imputers (hindsight) over seeds: wrong h per window")
        say("   " + sd_.to_string(index=False).replace("\n", "\n   "))

    figure(by, sel_names, out)
    (out / "r35_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    say(f"\nDone in {time.time() - t0:.0f} s. Upload r35_summary.txt, e35_*.csv and e35_risk_coverage.png "
        f"(r35_windows.csv.gz can stay local): {out.resolve()}")
