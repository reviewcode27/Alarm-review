#!/usr/bin/env python3
"""Revision 1 - Round 3: baselines (E3), outage scenarios (E6), fixed concentration thresholds (E9),
the hourly-averaging test (Round 1b), plus the fixes promised after Rounds 2a/2b.

"Ours (no return check)" is the same observer without return confirmation (ablation, random and scenario runs).
"Ours" is the setting chosen on TRAINING windows in Round 2b (pre-specified rule), not re-tuned here:
    Mine A, classQ90 threshold : EXf q=0.999 sq=0.99   (temporal + endpoint + spatial)
    Mine A, tau = 49           : EXf q=0.99  sq=0.95
    Mine B                     : EXb q=0.9             (no neighbours: temporal + endpoint)

Part A  E3 baselines, same matched windows as Round 2 (24 h warm-up, outage L = 1..24, 12 h after):
          online  : LOCF + alert, Kalman (local level on log1p) mean + alert, neighbour regression + alert
          online, can say UNKNOWN : KF-CP q = Kalman prediction interval with split-conformal coverage q per
                    horizon (calibrated on training data), fed into the same exact observer; q chosen on
                    TRAINING windows with the Round 2b rule (fewest wrong hours with UNKNOWN <= D4C)
          hindsight (uses the reading after the outage): linear interpolation + alert, and learned imputers
                    from PyPOTS + alert: BRITS (NeurIPS 2018), SAITS (ESWA 2023), ImputeFormer (KDD 2024)
                    (optional - skipped with a message if pypots is not installed)
          existing: D2, D4, D4C, D4R; and EX (exact, no assumption)
Part B  E6 outage scenarios on held-out data:
          random            the standard masked windows
          high dust         subset: outage starts in ALERT or the true series reaches the threshold in the gap
          correlated        every sensor at the location is out at the same hours (no spatial evidence;
                            neighbour regression falls back to LOCF)                      [Mine A]
          spike_return      first reading after the outage is a transient spike (4x, at least +40 ug/m3)
          stuck_return      first reading after the outage repeats the last pre-outage value (buffer flush)
          wind              Mine B subset by wind-speed tercile at the outage start (if a wind column exists)
Part C  E9 fixed concentration thresholds 25 / 50 / 75 ug/m3 applied as HOURLY operational thresholds
        (GB 3095-2026 24-h PM2.5 limits: class I 25, class II 50; GB 3095-2012 class II, in force when the
        data were recorded: 75). Settings are NOT re-tuned: the classQ90 / Mine B choices are reused.
Part D  Fixes: Mine B clusters are 168-h weeks (window start), so held-out intervals no longer rest on 6 blocks;
        paired cluster-bootstrap intervals (ratio of wrong hours, difference in UNKNOWN hours) for Ours vs every
        baseline; real-gap audit with no ground truth needed:
          unsupported definite  = a baseline shows NORMAL/ALERT while EX proves both are possible
          provably wrong        = EX is certain and the baseline shows the other state
          (for Ours, "unsupported" hours are its CONDITIONAL tier: definite because of calibrated evidence)
        and the "possible alert" share = true-alert hours among UNKNOWN hours.
Part E  Round 1b, hourly averaging: for sub-hourly sensors the hourly MEAN is replaced by the top-of-hour reading
        or by one random reading per hour (n_seeds seeds), same valid hours. Reported: ACF fingerprint (loc4 for
        comparison), E1 state change, and D4C vs EX vs EXe q=0.95, at the fixed 49.8 and at each variant's own Q90.

Jupyter (after the setup cell; restart the kernel first):
    import importlib, r1_round3 as r3
    importlib.reload(r3)
    r3.run(MINE_A, MINE_B, OUT / "r3", n_jobs=8)                       # Parts A-D (+E)
    # options: dl_models=("BRITS", "SAITS", "ImputeFormer") (empty tuple or brits=False skips them),
    #          dl_epochs=40, dl_cpu_models=("BRITS",) trains BRITS on the CPU and the others on the GPU,
    #          aggregation=False to skip Part E, n_seeds=20
Learned imputers need:  pip install pypots   (they use the GPU if torch sees one)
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
import r1_round1 as r1
import r1_data_audit as audit
import r0b_sampling_rate as sr
from r1_round2_e2 import WARM, POST, K, S, TAU, LENGTHS, STRIDE

SEED = 20241130
INF = float("inf")
SELECTED = {"classQ90": dict(q=0.999, sq=0.99), "tau49": dict(q=0.99, sq=0.95), "MineB": dict(q=0.9, sq=None)}
KF_QS = (0.8, 0.9, 0.95, 0.99)
KF_J = 48
FIXED = (25.0, 50.0, 75.0)
BLOCK_B = 168
BOOT_PAIRED = 2000
BRITS_STEPS = WARM + 24 + POST            # one fixed input length covers every outage length
BRITS_EPOCHS, BRITS_HIDDEN, BRITS_BATCH = 40, 64, 64
DL_MODELS = ("BRITS", "SAITS", "ImputeFormer")
DL_NAME = {m: f"{m} + alert (hindsight)" for m in DL_MODELS}
BASE4 = ("D2 timer", "D4 hold", "D4C contradiction-only", "D4R re-confirm")
LOCF, KFM, SPR, LIN, BRI = ("LOCF + alert", "KF mean + alert", "Neighbour regression + alert",
                            "Linear interp + alert (hindsight)", DL_NAME["BRITS"])
KFCP = [f"KF-CP q={q:g}" for q in KF_QS]
NOCONF = "Ours (no return check)"      # ablation: the return reading is used as gap evidence at once (Round 3 v1)
PSETS = {
    "full": set(BASE4) | {"EX exact", "Ours", NOCONF, LOCF, KFM, SPR, LIN} | set(DL_NAME.values()) | set(KFCP),
    "train": {"D4C contradiction-only"} | set(KFCP),
    "scen": {"D4C contradiction-only", "D4R re-confirm", "EX exact", "Ours", NOCONF, LOCF, KFM, SPR} | set(KFCP),
    "fixed": {"D4C contradiction-only", "D4R re-confirm", "EX exact", "Ours", LOCF, LIN} | set(KFCP),
}
log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def alarm(x, thr):
    return e2.alarm_with_quality(x, thr, 0.0, K, S, gap="reset", flag=None)


# ============================================================================ Kalman local level (log1p scale)
def kf_params(series_list):
    """Local level y_t = mu_t + eps (var R), mu_t = mu_{t-1} + eta (var Q), from the first-difference
    variogram on training data: Var(dy) = 2R + Q, Cov(dy_t, dy_{t-1}) = -R."""
    a_, b_ = [], []
    for x in series_list:
        dy = np.diff(np.log1p(np.clip(x, 0, None)))
        a, b = dy[1:], dy[:-1]
        ok = ~np.isnan(a) & ~np.isnan(b)
        a_.append(a[ok]); b_.append(b[ok])
    a, b = np.concatenate(a_), np.concatenate(b_)
    g0 = float(np.var(np.r_[a, b]))
    g1 = float(np.mean((a - a.mean()) * (b - b.mean())))
    R = max(-g1, 1e-4)
    Q = max(g0 - 2 * R, 1e-4)
    return Q, R


def kf_posterior(yl, Q, R):
    """Posterior mean / variance at every observed hour (NaN elsewhere)."""
    n = len(yl)
    pm, pP = np.full(n, np.nan), np.full(n, np.nan)
    m = P = np.nan
    for i in range(n):
        v = yl[i]
        if np.isnan(m):
            if not np.isnan(v):
                m, P = v, R
                pm[i], pP[i] = m, P
            continue
        Pp = P + Q
        if np.isnan(v):
            P = Pp
        else:
            g = Pp / (Pp + R)
            m, P = m + g * (v - m), (1 - g) * Pp
            pm[i], pP[i] = m, P
    return pm, pP


def kf_calibrate(series_list, Q, R, qs=KF_QS, J=KF_J, stride=2):
    """Split-conformal scale per horizon j: q-quantile of |y_{t+j} - m_t| / sqrt(P_t + jQ + R) on TRAINING
    series (t = last observed hour). Made non-decreasing in j (conservative)."""
    sc = {j: [] for j in range(1, J + 1)}
    for x in series_list:
        yl = np.log1p(np.clip(x, 0, None))
        pm, pP = kf_posterior(yl, Q, R)
        idx = np.where(~np.isnan(pm))[0][::stride]
        for j in range(1, J + 1):
            t = idx[idx + j < len(yl)]
            yy = yl[t + j]
            ok = ~np.isnan(yy)
            if ok.any():
                sc[j].append(np.abs(yy[ok] - pm[t][ok]) / np.sqrt(pP[t][ok] + j * Q + R))
    sc = {j: (np.concatenate(v) if v else np.array([3.0])) for j, v in sc.items()}
    return {q: np.maximum.accumulate(np.array([0.0] + [float(np.quantile(sc[j], q)) for j in range(1, J + 1)]))
            for q in qs}


def kf_gap(yl, Q, R):
    """Forward filter on a window: for missing hours, centre (last posterior mean), sd and hours since data."""
    n = len(yl)
    cen, sd, jj = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=int)
    m = P = np.nan
    j = 0
    for i in range(n):
        v = yl[i]
        if np.isnan(m):
            if not np.isnan(v):
                m, P = v, R
            continue
        Pp = P + Q
        if np.isnan(v):
            j += 1
            cen[i], sd[i], jj[i] = m, math.sqrt(Pp + R), j
            P = Pp
        else:
            g = Pp / (Pp + R)
            m, P, j = m + g * (v - m), (1 - g) * Pp, 0
    return cen, sd, jj


# ============================================================================ windows
def iter_windows(J):
    x = J["x"]
    n = len(x)
    cs = np.r_[0, np.cumsum(~np.isnan(x))]
    t_lo, t_hi, end_max = J.get("t_rng") or (0, n, n)
    for L in J["lengths"]:
        w = WARM + L + POST
        for t in range(t_lo, min(t_hi, n - w + 1), J["stride"]):
            if t + w > end_max:
                break
            if cs[t + w] - cs[t] == w:
                yield t, L


def eval_policies(y, thr, J, pset, ext_w, nb_w, dl_vals, L):
    want = PSETS[pset]
    out = {}
    base = J["_base"]
    for nm in BASE4:
        if nm in want:
            out[nm] = (base[nm](y)[0], 0)
    if "EX exact" in want:
        out["EX exact"] = e2b.observe(y, thr, K)
    sel = J["sel"]
    if "Ours" in want:
        d1, env = J["dq"][sel["q"]]
        out["Ours"] = e2b.observe(y, thr, K, d1, env, ext_w if sel["sq"] else None, True)
    if NOCONF in want:
        d1, env = J["dq"][sel["q"]]
        out[NOCONF] = e2b.observe(y, thr, K, d1, env, ext_w if sel["sq"] else None, True, confirm=False)
    g = slice(WARM, WARM + L)
    yl = np.log1p(np.clip(y, 0, None))
    need_kf = bool(want & ({KFM} | set(KFCP)))
    if need_kf:
        Q, R, cq = J["kf"]
        cen, sd, jj = kf_gap(yl, Q, R)
    if LOCF in want:
        xi = y.copy(); xi[g] = y[WARM - 1]
        out[LOCF] = (alarm(xi, thr), 0)
    if KFM in want:
        xi = y.copy(); xi[g] = np.expm1(cen[g])
        out[KFM] = (alarm(xi, thr), 0)
    if SPR in want:
        xi = y.copy()
        fill = np.full(L, y[WARM - 1])
        if nb_w is not None and J["rmed"] is not None:
            est = np.expm1(nb_w[g] + J["rmed"])
            fill = np.where(np.isnan(est), fill, np.clip(est, 0, None))
        xi[g] = fill
        out[SPR] = (alarm(xi, thr), 0)
    if LIN in want:
        xi = y.copy()
        y0, y1 = yl[WARM - 1], yl[WARM + L]
        xi[g] = np.expm1(y0 + (y1 - y0) * np.arange(1, L + 1) / (L + 1))
        out[LIN] = (alarm(xi, thr), 0)
    for m, vals in (dl_vals or {}).items():          # learned imputers (hindsight)
        nm = DL_NAME[m]
        if nm in want and vals is not None:
            xi = y.copy(); xi[g] = np.clip(vals, 0, None)
            out[nm] = (alarm(xi, thr), 0)
    for q, nm in zip(KF_QS, KFCP):
        if nm in want:
            c = cq[q][np.clip(jj, 0, len(cq[q]) - 1)]
            miss = np.isnan(y)
            lo = np.where(miss & ~np.isnan(cen), cen - c * sd, -INF)
            hi = np.where(miss & ~np.isnan(cen), cen + c * sd, INF)
            out[nm] = e2b.observe(y, thr, K, ext=(lo, hi))
    return out


def worker(J):
    J = dict(J)
    thr = J["thr"]
    J["_base"] = e2.policies(thr, K, {})
    x = J["x"]
    rec, chk = [], dict(ex_wrong=0)
    cov = J.get("cov")
    for t, L in iter_windows(J):
        w = WARM + L + POST
        xc = x[t:t + w]
        ref = alarm(xc, thr)
        s0 = int(ref[WARM - 1])
        contra = int((xc[WARM + L] >= thr) != (s0 == 1))
        hd = int(s0 == 1 or bool((xc[WARM:WARM + L] >= thr).any()))
        cl = J["cluster"] if not J.get("block_h") else f"{J['cluster']}-w{t // J['block_h']}"
        cb = "n/a" if cov is None else str(cov[t + WARM - 1])
        for scen in J["scenarios"]:
            y = xc.copy()
            y[WARM:WARM + L] = np.nan
            if scen == "spike_return":
                y[WARM + L] = max(4 * xc[WARM + L], xc[WARM + L] + 40)
            elif scen == "stuck_return":
                y[WARM + L] = xc[WARM - 1]
            ext_w = None
            if J["ext"] is not None and J["sel"]["sq"]:
                lo, hi = J["ext"][J["sel"]["sq"]]
                ext_w = (lo[t:t + w].copy(), hi[t:t + w].copy())
                if scen == "correlated":
                    ext_w[0][WARM:WARM + L], ext_w[1][WARM:WARM + L] = -INF, INF
            nb_w = None
            if J["nb"] is not None:
                nb_w = J["nb"][t:t + w].copy()
                if scen == "correlated":
                    nb_w[WARM:WARM + L] = np.nan
            bv = J["dl"].get((t, L)) if (J.get("dl") and scen == "random") else None
            disp = eval_policies(y, thr, J, J["pset"], ext_w, nb_w, bv, L)
            g, q_ = slice(WARM, WARM + L), slice(WARM + L, w)
            for nm, (d, viol) in disp.items():
                wg = int(((d[g] != 2) & (d[g] != ref[g])).sum())
                wp = int(((d[q_] != 2) & (d[q_] != ref[q_])).sum())
                nonu = np.where(d[q_] != 2)[0]
                rec.append((J["scope"], scen, J["group"], cl, L, nm, s0, contra, hd, cb,
                            int(d[WARM + L] != 2 and d[WARM + L] != ref[WARM + L]), wg, wp,
                            int((d[g] == 2).sum()), int((d[q_] == 2).sum()),
                            int(((ref[WARM:] == 1) & (d[WARM:] == 2)).sum()),
                            int(nonu[0]) if len(nonu) else POST, int(viol)))
                if nm == "EX exact" and scen in ("random", "correlated"):
                    chk["ex_wrong"] += wg + wp
    cols = ["scope", "scenario", "group", "cluster", "L", "policy", "s0", "contradicts", "high_dust", "cov_band",
            "first_wrong", "gap_wrong", "post_wrong", "gap_unknown", "post_unknown", "withheld_alert", "wait",
            "violations"]
    df = pd.DataFrame(rec, columns=cols)
    for c in ("scope", "scenario", "group", "cluster", "policy", "cov_band"):
        df[c] = df[c].astype("category")
    for c in cols[4:]:
        if c not in ("policy", "cov_band"):
            df[c] = pd.to_numeric(df[c], downcast="integer")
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
    chk = dict(ex_wrong=sum(c["ex_wrong"] for _, c in res))
    df = pd.concat([r for r, _ in res if len(r)], ignore_index=True)
    for c in ("scope", "scenario", "group", "cluster", "policy", "cov_band"):
        df[c] = df[c].astype(str).astype("category")
    return df, chk


# ============================================================================ spatial helpers
def neighbour_offsets(seg_train, med, gname, min_h=e2b.MIN_CAL_H):
    """Median log offset sensor - neighbour median per sensor (class median if < min_h training hours)."""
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
    pooled = {g: float(np.median(np.concatenate(v))) for g, v in pooled.items() if sum(map(len, v))}
    return {e: (float(np.median(res[e])) if len(res.get(e, [])) >= min_h else pooled.get(gname(e))) for e in med}


# ============================================================================ learned imputers (optional)
def _dl_model(name, T, F, epochs, dev):
    import pypots.imputation as pi
    common = dict(n_steps=T, n_features=F, batch_size=BRITS_BATCH, epochs=epochs, device=dev, verbose=True)
    if name == "BRITS":
        return pi.BRITS(rnn_hidden_size=BRITS_HIDDEN, **common)
    if name == "SAITS":
        return pi.SAITS(n_layers=2, d_model=64, n_heads=4, d_k=16, d_v=16, d_ffn=128, dropout=0.1, **common)
    if name == "ImputeFormer":
        return pi.ImputeFormer(n_layers=2, d_input_embed=32, d_learnable_embed=32, d_proj=8, d_ffn=64,
                               n_temporal_heads=4, dropout=0.1, **common)
    raise ValueError(name)


def dl_stage(train_feats, eval_jobs, feat_fn, label, models=DL_MODELS, epochs=BRITS_EPOCHS, cpu_models=()):
    """Train each PyPOTS imputer on training series, impute every held-out masked window.
    train_feats: list of (T, F) arrays (log1p scale); eval_jobs: job dicts (random scenario).
    Returns {model: {job_index: {(t, L): gap values (ug/m3)}}}. Same inputs, length and epochs for all models;
    library-default training (no tuning on held-out data)."""
    try:
        import pypots.imputation  # noqa: F401
        import torch
    except Exception as e:
        say(f"   learned imputers skipped for {label}: pypots not available ({type(e).__name__}). pip install pypots")
        return {}
    allv = np.concatenate([f for f in train_feats], axis=0)
    mu, sdv = np.nanmean(allv, 0), np.nanstd(allv, 0) + 1e-6
    T = BRITS_STEPS
    win = []
    for f in train_feats:
        for t in range(0, len(f) - T + 1, 6):
            z = (f[t:t + T] - mu) / sdv
            if np.isfinite(z[:, 0]).mean() >= 0.8:
                win.append(z)
    if not win:
        say(f"   learned imputers skipped for {label}: no training windows")
        return {}
    Xtr = np.stack(win).astype("float32")
    F = Xtr.shape[2]
    gpu = "cuda" if torch.cuda.is_available() else "cpu"
    # the held-out inputs are the same for every model: build them once
    batches = []
    for ji, J in enumerate(eval_jobs):
        feats = feat_fn(J)
        items, X = [], []
        for t, L in iter_windows(J):
            z = np.full((T, F), np.nan, dtype="float32")
            seg = feats[t:t + T]
            z[:len(seg)] = (seg - mu) / sdv
            z[WARM:WARM + L, 0] = np.nan
            items.append((t, L)); X.append(z)
        if X:
            batches.append((ji, items, np.stack(X)))
    res_all = {}
    for name in models:
        t1 = time.time()
        dev = "cpu" if name in cpu_models else gpu
        say(f"   {name} {label}: {len(Xtr):,} training windows x {T} h x {F} features, {epochs} epochs on {dev} ...")
        try:
            torch.manual_seed(SEED)
            model = _dl_model(name, T, F, epochs, dev)
            model.fit({"X": Xtr})
        except Exception as e:
            say(f"      {name} failed to train ({type(e).__name__}: {e}); row left out")
            continue
        out = {}
        for ji, items, X in batches:
            res = model.predict({"X": X}) if hasattr(model, "predict") else model.impute({"X": X})
            imp = np.asarray(res["imputation"] if isinstance(res, dict) else res)
            while imp.ndim > 3:                      # some models add a sampling axis
                imp = imp.mean(axis=1)
            y0 = imp[:, :, 0] * sdv[0] + mu[0]
            out[ji] = {it: np.expm1(y0[i, WARM:WARM + it[1]]) for i, it in enumerate(items)}
        res_all[name] = out
        say(f"      {name} done ({time.time() - t1:.0f} s)")
    return res_all


def _attach_dl(jobs_, res):
    for m, per_job in res.items():
        for ji, d in per_job.items():
            J = jobs_[ji]
            J.setdefault("dl", {})
            for key, vals in d.items():
                J["dl"].setdefault(key, {})[m] = vals


# ============================================================================ summaries
def paired(d, base, meth, rng, B=BOOT_PAIRED):
    d = d[d.policy.isin([base, meth])]
    if d.empty or d.policy.nunique() < 2:
        return None
    d = d.assign(wrong=d.gap_wrong + d.post_wrong, unknown=d.gap_unknown + d.post_unknown)
    g = d.groupby(["cluster", "policy"], observed=True)[["wrong", "unknown"]].sum().unstack("policy").fillna(0)
    n = d[d.policy == base].groupby("cluster", observed=True).size().reindex(g.index).fillna(0).to_numpy(float)
    wa, wb = g[("wrong", base)].to_numpy(float), g[("wrong", meth)].to_numpy(float)
    ua, ub = g[("unknown", base)].to_numpy(float), g[("unknown", meth)].to_numpy(float)
    C = len(n)
    ix = rng.integers(0, C, size=(B, C))
    N = np.maximum(n[ix].sum(1), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = wb[ix].sum(1) / wa[ix].sum(1)
    du = (ub[ix].sum(1) - ua[ix].sum(1)) / N
    pc = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if np.isfinite(v).any() else (np.nan, np.nan)
    return dict(baseline=base, method=meth, clusters=C, windows=int(n.sum()),
                baseline_wrong_h=round(wa.sum() / n.sum(), 4), method_wrong_h=round(wb.sum() / n.sum(), 4),
                wrong_ratio=round(wb.sum() / wa.sum(), 4) if wa.sum() else np.nan,
                ratio_lo=round(pc(ratio)[0], 4), ratio_hi=round(pc(ratio)[1], 4),
                baseline_unknown_h=round(ua.sum() / n.sum(), 3), method_unknown_h=round(ub.sum() / n.sum(), 3),
                unknown_diff_h=round((ub.sum() - ua.sum()) / n.sum(), 3),
                diff_lo=round(pc(du)[0], 3), diff_hi=round(pc(du)[1], 3))


def kfcp_select(by_scope, pairs):
    """Round 2b rule for the KF-CP coverage level, on TRAINING windows."""
    chosen, rows = {}, []
    for tr, evs in pairs:
        d = by_scope[by_scope.scope == tr].set_index("policy")
        if "D4C contradiction-only" not in d.index:
            continue
        u0 = d.loc["D4C contradiction-only", "unknown_h"]
        c = d[d.index.isin(KFCP)]
        ok = c[c.unknown_h <= u0]
        pick = (ok.sort_values(["wrong_h", "unknown_h"]) if len(ok) else c.sort_values("unknown_h")).index[0]
        for ev in evs:
            chosen[ev] = pick
        rows.append(dict(selected_on=tr, selected=pick, D4C_unknown_h=u0,
                         **{f"{p}: wrong/unknown": f"{d.loc[p, 'wrong_h']}/{d.loc[p, 'unknown_h']}" for p in c.index}))
    return chosen, pd.DataFrame(rows)


def real_gap_audit(series, thr, dq, sel, scope):
    """Recorded series, no masking. For each recorded gap (internal), hours of the gap and POST h after."""
    base = e2.policies(thr, K, {})
    rows = []
    for key, (x, ext) in series.items():
        ex = e2b.observe(x, thr, K)[0]
        d1, env = dq[sel["q"]]
        ours = e2b.observe(x, thr, K, d1, env, ext[sel["sq"]] if (ext and sel["sq"]) else None, True)[0]
        disp = {nm: base[nm](x)[0] for nm in ("D4 hold", "D4C contradiction-only", "D4R re-confirm")}
        disp["Ours"] = ours
        st, en = audit.runs(np.isnan(x))
        for a_, b_ in zip(st, en):
            if a_ == 0 or b_ >= len(x):
                continue
            L = b_ - a_
            span = slice(a_, min(b_ + POST, len(x)))
            e_ = ex[span]
            for nm, d in disp.items():
                dd = d[span]
                rows.append(dict(scope=scope, policy=nm, gap_class="1-2 h" if L <= 2 else (f"3-{S} h" if L <= S else f">{S} h"),
                                 hours=len(dd), definite=int((dd != 2).sum()),
                                 unsupported=int(((dd != 2) & (e_ == 2)).sum()),
                                 provably_wrong=int(((dd != 2) & (e_ != 2) & (dd != e_)).sum()),
                                 unsupported_at_return=int(d[b_] != 2 and ex[b_] == 2),
                                 provably_wrong_at_return=int(d[b_] != 2 and ex[b_] != 2 and d[b_] != ex[b_])))
    g = pd.DataFrame(rows)
    t = g.groupby(["scope", "gap_class", "policy"]).agg(
        gaps=("hours", "size"), hours=("hours", "sum"), definite=("definite", "sum"), unsupported=("unsupported", "sum"),
        provably_wrong=("provably_wrong", "sum"), unsupported_at_return=("unsupported_at_return", "sum"),
        provably_wrong_at_return=("provably_wrong_at_return", "sum")).reset_index()
    t["unsupported_pct_of_definite"] = (100 * t.unsupported / t.definite.clip(lower=1)).round(2)
    t["meaning_of_unsupported"] = np.where(t.policy == "Ours", "CONDITIONAL (calibrated evidence)",
                                           "definite state with no evidence")
    return t


# ============================================================================ Part E: hourly averaging (Round 1b)
def _hourly_variant(s, variant, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for ent, g in s.groupby("entity_id"):
        g = g.set_index("recording_time").sort_index()
        pm10 = g["pm10_value"].resample("1h").mean()
        v = g["pm25_value"].dropna()
        if variant == "hourly mean":
            pm25 = v.resample("1h").mean()
        elif variant == "top-of-hour snapshot":
            pm25 = v.resample("1h").first()
        else:
            hr = v.index.floor("h")
            r = pd.Series(rng.random(len(v)))
            pick = r.groupby(np.asarray(hr)).idxmin()
            pm25 = pd.Series(v.to_numpy()[pick.to_numpy()], index=pd.DatetimeIndex(pick.index))
        idx = pm10.index.union(pm25.index)
        h = pd.DataFrame({"pm25_value": pm25.reindex(idx), "pm10_value": pm10.reindex(idx)}).asfreq("1h")
        out[ent] = h
    return out


def _acf(arrs, lags=(1, 2, 3)):
    res = {}
    for lag in lags:
        num = den = 0.0
        for x in arrs:
            xd = x - np.nanmean(x)
            a, b = xd[:-lag], xd[lag:]
            ok = ~np.isnan(a) & ~np.isnan(b)
            num += (a[ok] * b[ok]).sum()
            den += math.sqrt((a[ok] ** 2).sum() * (b[ok] ** 2).sum())
        res[f"acf_lag{lag}"] = round(num / max(den, 1e-12), 3)
    return res


def agg_worker(args):
    variant, seed, s, thr_fixed, lengths = args
    seg_all = audit.segments(_hourly_variant(s, variant, seed))
    seg_tr = audit.segments(_hourly_variant(s[s["split"] == "train"], variant, seed))
    X = {k: v["pm25_value"].to_numpy(float) for k, v in seg_all.items()}
    Xtr = [v["pm25_value"].to_numpy(float) for v in seg_tr.values()]
    thr_own = float(np.nanquantile(np.concatenate(Xtr), 0.9))
    d1, env = e2.deltas_from(Xtr, (0.95,))[0.95]
    row = dict(variant=variant, seed=seed, segments=len(X), hours_valid=int(sum((~np.isnan(x)).sum() for x in X.values())),
               threshold_own_q90=round(thr_own, 1), **_acf(list(X.values())))
    rows = []
    for tn, thr in ((f"fixed {thr_fixed:.1f}", thr_fixed), ("own Q90", thr_own)):
        acc = {}
        base = e2.policies(thr, K, {})
        for key, x in X.items():
            cs = np.r_[0, np.cumsum(~np.isnan(x))]
            for L in lengths:
                w = WARM + L + POST
                for t in range(0, len(x) - w + 1, STRIDE):
                    if cs[t + w] - cs[t] != w:
                        continue
                    xc = x[t:t + w]
                    ref = alarm(xc, thr)
                    y = xc.copy(); y[WARM:WARM + L] = np.nan
                    a = acc.setdefault(L, dict(n=0, changed=0, d4c_w=0, d4c_u=0, ex_u=0, exe_w=0, exe_u=0))
                    a["n"] += 1
                    a["changed"] += int(ref[WARM + L] != ref[WARM - 1])
                    for nm, d in (("d4c", base["D4C contradiction-only"](y)[0]), ("ex", e2b.observe(y, thr, K)[0]),
                                  ("exe", e2b.observe(y, thr, K, d1, env)[0])):
                        a[f"{nm}_u"] += int((d[WARM:] == 2).sum())
                        if nm != "ex":
                            a[f"{nm}_w"] += int(((d[WARM:] != 2) & (d[WARM:] != ref[WARM:])).sum())
        for L, a in acc.items():
            n = max(a["n"], 1)
            rows.append(dict(row, threshold=tn, L=L, windows=a["n"], p_changed_pct=round(100 * a["changed"] / n, 2),
                             D4C_wrong_h=round(a["d4c_w"] / n, 4), D4C_unknown_h=round(a["d4c_u"] / n, 3),
                             EX_unknown_h=round(a["ex_u"] / n, 3), EXe95_wrong_h=round(a["exe_w"] / n, 4),
                             EXe95_unknown_h=round(a["exe_u"] / n, 3)))
    return rows


def aggregation_test(a, ni, thr_fixed, n_seeds, n_jobs, out):
    sub = set(ni.entity_id[ni.native_interval_min < 60])
    s = a[a.entity_id.isin(sub)][["entity_id", "recording_time", "pm25_value", "pm10_value", "split"]]
    lengths = (1, 3, 6, 12, 24)
    jobs = [("hourly mean", 0, s, thr_fixed, lengths), ("top-of-hour snapshot", 0, s, thr_fixed, lengths)]
    jobs += [("random snapshot", sd, s, thr_fixed, lengths) for sd in range(n_seeds)]
    res = None
    if n_jobs and n_jobs > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                res = list(ex.map(agg_worker, jobs, chunksize=1))
        except Exception as e:
            say(f"   parallel run failed ({type(e).__name__}: {e}); running serially")
    if res is None:
        res = [agg_worker(j) for j in jobs]
    d = pd.DataFrame([r for rr in res for r in rr])
    d.to_csv(out / "r1b_aggregation_all_seeds.csv", index=False)
    num = [c for c in d.columns if c not in ("variant", "seed", "threshold", "L")]
    g = d.groupby(["variant", "threshold", "L"])[num]
    summ = g.mean().round(4)
    sdv = g.std().round(4).add_suffix("_sd_over_seeds")
    t = pd.concat([summ, sdv[[c + "_sd_over_seeds" for c in ("p_changed_pct", "D4C_wrong_h", "EXe95_wrong_h", "acf_lag1")]]],
                  axis=1).reset_index()
    t.to_csv(out / "r1b_aggregation_summary.csv", index=False)
    return t


# ============================================================================ figure
def figure(by_scope, kf_sel, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    scopes = [s for s in ("Mine A test [classQ90]", "Mine B last 30%") if s in set(by_scope.scope)]
    fig, ax = plt.subplots(1, len(scopes), figsize=(3.8 * len(scopes), 3.2))
    ax = np.atleast_1d(ax)
    sty = {"D": ("#455a64", "o"), "EX exact": ("#000000", "s"), "Ours": ("#c62828", "*"), "KF-CP": ("#1565c0", "o"),
           "imp": ("#ef6c00", "^"), "hind": ("#6a1b9a", "v")}
    for a_, sc in zip(ax, scopes):
        d = by_scope[by_scope.scope == sc]
        kc = d[d.policy.isin(KFCP)].sort_values("unknown_h")
        a_.plot(kc.unknown_h, kc.wrong_h, "-o", color=sty["KF-CP"][0], ms=3, lw=1, label="KF-CP (q grid)")
        short = lambda nm: (nm.replace(" + alert", "").replace(" (hindsight)", "*").replace(" contradiction-only", "")
                            .replace(" re-confirm", "").replace(" timer", "").replace(" hold", ""))
        zero = {}
        for _, r in d.iterrows():
            nm = r.policy
            if nm == NOCONF:
                continue
            if nm in KFCP:
                if kf_sel.get(sc) == nm:
                    a_.plot(r.unknown_h, r.wrong_h, "o", mfc="none", mec=sty["KF-CP"][0], ms=8)
                continue
            k_ = ("D" if nm in BASE4 else nm if nm in ("EX exact", "Ours") else "hind" if "hindsight" in nm else "imp")
            c, m = sty[k_]
            a_.plot(r.unknown_h, r.wrong_h, m, color=c, ms=9 if nm == "Ours" else 4)
            if r.unknown_h == 0 and nm not in ("EX exact", "Ours"):
                zero.setdefault(round(float(r.wrong_h), 4), []).append(short(nm))   # identical points share a label
            else:
                a_.annotate(short(nm), (r.unknown_h, r.wrong_h), xytext=(3, 2), textcoords="offset points", fontsize=6)
        # policies that never say UNKNOWN sit on the y axis; list them in one column, highest error first
        for i, (wv, names) in enumerate(sorted(zero.items(), reverse=True)):
            a_.annotate(" = ".join(names), (0, wv), xytext=(0.30, 0.97 - 0.07 * i), textcoords="axes fraction",
                        fontsize=6, va="top", arrowprops=dict(arrowstyle="-", lw=0.4, color="0.6"))
        a_.set_yscale("symlog", linthresh=1e-3)
        a_.set(xlabel="UNKNOWN h per outage (outage + 12 h)", ylabel="wrong h per outage (symlog)", title=sc)
        a_.legend(frameon=False, fontsize=6)
    fig.text(0.01, 0.01, "* hindsight: sees readings after the outage (linear interp.: the first one; learned imputers: the whole 60-h window)", fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "e3_frontier.png", dpi=200)
    fig.savefig(out / "e3_frontier.pdf")
    plt.close(fig)


# ============================================================================ main
def _mine_b_extra(b_path):
    hdr = list(pd.read_csv(b_path, nrows=0).columns)
    wind = [c for c in hdr if re.search(r"wind", c, re.I) and not re.search(r"dir", c, re.I)]
    weather = [c for c in hdr if re.search(r"temp|humid|\brh\b|wind|press|rain|precip", c, re.I)
               and not re.search(r"dir", c, re.I)][:4]
    return hdr, (wind[0] if wind else None), weather


def load_selection(path):
    """Read the settings chosen on TRAINING windows by Round 2b (e2b_selection.csv)."""
    t = pd.read_csv(path)
    out = {}
    for tr, key, fam in (("Mine A train [classQ90]", "classQ90", "EXf"), ("Mine A train [tau49]", "tau49", "EXf"),
                         ("Mine B first 70%", "MineB", "EXb")):
        r = t[(t.selected_on == tr) & (t.family == fam)]
        if len(r):
            nm = str(r.selected.iloc[0])
            q = re.search(r"q=([0-9.]+)", nm)
            sq = re.search(r"sq=([0-9.]+)", nm)
            out[key] = dict(q=float(q.group(1)), sq=float(sq.group(1)) if sq else None)
    return out


def run(a_path, b_path, out, n_jobs=None, brits=True, aggregation=True, n_seeds=20, selection_csv=None,
        dl_models=DL_MODELS, dl_epochs=BRITS_EPOCHS, dl_cpu_models=()):
    """selection_csv: e2b_selection.csv from the latest Round 2b run; if given, "Ours" uses those settings."""
    t0 = time.time()
    if selection_csv is not None and Path(selection_csv).exists():
        SELECTED.update(load_selection(selection_csv))
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(SEED)
    say(f"Observer: {getattr(e2b, 'OBSERVER_VERSION', 'OLD (no version tag): reload r1_round2b_evidence')}")

    say("Reading data and rebuilding the Round 2b set-up ...")
    say("   Ours = " + "; ".join(f"{k}: q={v['q']:g}" + (f" sq={v['sq']:g}" if v['sq'] else "") for k, v in SELECTED.items()))
    a = r1.add_split(audit.read_mine_a(a_path))
    seg_all, seg_test, seg_train = r1.series_for(a, "all"), r1.series_for(a, "test"), r1.series_for(a, "train")
    ni = sr.native_intervals(a)
    grp_of = dict(zip(ni.entity_id, np.where(ni.native_interval_min == 60, "Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")))
    gname = lambda key: grp_of.get(key.split("#")[0], "Mine A sub-hourly (loc1-3)")
    classes = ("Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")
    tr_by = {g: [s_["pm25_value"].to_numpy(float) for k_, s_ in seg_train.items() if gname(k_) == g] for g in classes}
    dA = {g: e2.deltas_from(tr_by[g], e2b.TQS) for g in classes}
    thr_cls = {g: float(np.nanquantile(np.concatenate(tr_by[g]), 0.9)) for g in classes}
    kfA = {}
    for g in classes:
        Q, R = kf_params(tr_by[g])
        kfA[g] = (Q, R, kf_calibrate(tr_by[g], Q, R))
    med, n_nb = e2b.neighbour_medians(a)
    cal, _ = e2b.calibrate_spatial(seg_train, med, gname)
    roff = neighbour_offsets(seg_train, med, gname)

    xb = e2.mine_b_series(b_path)
    cut = int(0.7 * len(xb))
    thr_b70 = float(np.nanpercentile(xb[:cut], 90))
    dB = e2.deltas_from([xb[:cut]], e2b.TQS)
    Qb, Rb = kf_params([xb[:cut]])
    kfB = (Qb, Rb, kf_calibrate([xb[:cut]], Qb, Rb))
    hdr, wind_col, weather_cols = _mine_b_extra(b_path)
    cov_b = None
    if wind_col:
        wv = pd.to_numeric(pd.read_csv(b_path, usecols=[wind_col])[wind_col], errors="coerce").to_numpy(float)
        cuts_ = np.nanquantile(wv[:cut], [1 / 3, 2 / 3])
        cov_b = np.where(np.isnan(wv), "n/a", np.where(wv <= cuts_[0], "low wind", np.where(wv <= cuts_[1], "mid wind", "high wind")))
        say(f"   Mine B wind column: '{wind_col}' (tercile cut points from first 70%: {cuts_[0]:.2f}, {cuts_[1]:.2f})")
    else:
        say(f"   Mine B: no wind column found (columns: {hdr}); wind subset skipped")
    say("   Kalman local level (log1p): " + ", ".join(f"{g}: Q={kfA[g][0]:.4f} R={kfA[g][1]:.4f}" for g in classes)
        + f", Mine B: Q={Qb:.4f} R={Rb:.4f}")
    for g in classes:
        say(f"   KF conformal scale {g} (1 h / 6 h / 24 h): " + "; ".join(
            f"q={q:g}: {kfA[g][2][q][1]:.2f}/{kfA[g][2][q][6]:.2f}/{kfA[g][2][q][24]:.2f}" for q in KF_QS))
    say(f"   thresholds: classQ90 {', '.join(f'{g}: {v:.1f}' for g, v in thr_cls.items())}; Mine B (from first 70%) {thr_b70:.1f}")

    # ------------------------------------------------------------------ jobs
    def jobA(k_, s_, scope, thr, tn, scen, pset):
        e = k_.split("#")[0]
        m = med[e].reindex(s_.index).to_numpy(float)
        return dict(key=k_, x=s_["pm25_value"].to_numpy(float), ext=e2b.ext_arrays(s_, med, cal, e),
                    nb=np.log1p(np.clip(m, 0, None)), rmed=roff.get(e), cluster=e, group=gname(k_), scope=scope,
                    thr=thr, dq=dA[gname(k_)], kf=kfA[gname(k_)], sel=SELECTED[tn], lengths=LENGTHS, stride=STRIDE,
                    scenarios=scen, pset=pset)

    def jobsB(scope, thr, scen, pset, t_lo, t_hi, end_max):
        js = []
        for c0 in range(t_lo, t_hi, 720):
            js.append(dict(key=f"B@{c0}", x=xb, ext=None, nb=None, rmed=None, cluster="B", block_h=BLOCK_B,
                           group="Mine B", scope=scope, thr=thr, dq=dB, kf=kfB, sel=SELECTED["MineB"], lengths=LENGTHS,
                           stride=STRIDE, scenarios=scen, pset=pset, t_rng=(c0, min(c0 + 720, t_hi), end_max), cov=cov_b))
        return js

    jobs = []
    for tn in ("classQ90", "tau49"):
        thr_of = thr_cls if tn == "classQ90" else {g: TAU for g in classes}
        for k_, s_ in seg_train.items():
            jobs.append(jobA(k_, s_, f"Mine A train [{tn}]", thr_of[gname(k_)], tn, ("random",), "train"))
        scen = ("random", "correlated", "spike_return", "stuck_return") if tn == "classQ90" else ("random",)
        for k_, s_ in seg_test.items():
            jobs.append(jobA(k_, s_, f"Mine A test [{tn}]", thr_of[gname(k_)], tn, scen, "full"))
    for fx in FIXED:
        for k_, s_ in seg_test.items():
            jobs.append(jobA(k_, s_, f"Mine A test [fixed {fx:g}]", fx, "classQ90", ("random",), "fixed"))
    nB = len(xb)
    jobs += jobsB("Mine B first 70%", thr_b70, ("random",), "train", 0, cut, cut)
    jobs += jobsB("Mine B last 30%", thr_b70, ("random", "spike_return", "stuck_return"), "full", cut, nB, nB)
    for fx in FIXED:
        jobs += jobsB(f"Mine B last 30% [fixed {fx:g}]", fx, ("random",), "fixed", cut, nB, nB)

    # learned imputers (hindsight) for the random scenario of the main held-out scopes
    dl_models = tuple(dl_models) if brits else ()
    if dl_models:
        say(f"\nLearned imputers (hindsight): {', '.join(dl_models)} ... ({time.time() - t0:.0f} s)")
        trA = []
        for k_, s_ in seg_train.items():
            e = k_.split("#")[0]
            m = med[e].reindex(s_.index).to_numpy(float)
            trA.append(np.c_[np.log1p(np.clip(s_["pm25_value"].to_numpy(float), 0, None)), np.log1p(np.clip(m, 0, None))])
        evA = [j for j in jobs if j["scope"].startswith("Mine A test [") and j["pset"] == "full"]
        fA = lambda J: np.c_[np.log1p(np.clip(J["x"], 0, None)), J["nb"]]
        _attach_dl(evA, dl_stage(trA, evA, fA, "Mine A (PM2.5 + neighbour median)", dl_models, dl_epochs,
                                 dl_cpu_models))
        wcols = [c for c in weather_cols]
        wB = (pd.read_csv(b_path, usecols=wcols).apply(pd.to_numeric, errors="coerce").to_numpy(float)
              if wcols else np.zeros((nB, 0)))
        featB = np.c_[np.log1p(np.clip(xb, 0, None)), wB]
        evB = [j for j in jobs if j["scope"] == "Mine B last 30%"]
        _attach_dl(evB, dl_stage([featB[:cut]], evB, lambda J: featB, f"Mine B (PM2.5 + {wcols})",
                                 dl_models, dl_epochs, dl_cpu_models))

    # the 'full' policy set for the random scenario, the reduced set for the other scenarios
    split_jobs = []
    for j in jobs:
        if j["pset"] == "full" and len(j["scenarios"]) > 1:
            j1, j2 = dict(j), dict(j)
            j1["scenarios"] = ("random",)
            j2["scenarios"] = tuple(s for s in j["scenarios"] if s != "random")
            j2["pset"], j2["dl"] = "scen", None
            split_jobs += [j1, j2]
        else:
            split_jobs.append(j)
    split_jobs.sort(key=lambda j: -len(j["x"]) if "t_rng" not in j else -(j["t_rng"][1] - j["t_rng"][0]))
    say(f"\nMatched windows: {len(split_jobs)} jobs, {n_jobs} workers ... ({time.time() - t0:.0f} s)  [slow part]")
    df, chk = run_jobs(split_jobs, n_jobs)
    df.to_csv(out / "r3_windows.csv.gz", index=False)
    say(f"   {len(df):,} records ({time.time() - t0:.0f} s)")
    say(f"\nCheck (must be 0): EX wrong hours in random/correlated windows: {chk['ex_wrong']}")

    # ------------------------------------------------------------------ summaries
    rnd = df[df.scenario == "random"]
    by_scope = e2.summarize(rnd, by=("scope", "policy"))
    for c in ("scope", "policy"):
        by_scope[c] = by_scope[c].astype(str)
    pairs = [("Mine A train [classQ90]", ["Mine A test [classQ90]"] + [f"Mine A test [fixed {fx:g}]" for fx in FIXED]),
             ("Mine A train [tau49]", ["Mine A test [tau49]"]),
             ("Mine B first 70%", ["Mine B last 30%"] + [f"Mine B last 30% [fixed {fx:g}]" for fx in FIXED])]
    kf_sel, kf_t = kfcp_select(by_scope, pairs)
    kf_t.to_csv(out / "e3_kfcp_selection.csv", index=False)
    by_scope["selected_kfcp"] = [kf_sel.get(s_) == p for s_, p in zip(by_scope.scope, by_scope.policy)]
    by_scope.to_csv(out / "e3_by_scope.csv", index=False)
    e2.summarize(rnd, by=("scope", "L_band", "policy")).to_csv(out / "e3_by_band.csv", index=False)
    e2.summarize(rnd[rnd.scope.astype(str).str.startswith("Mine A test")], by=("scope", "group", "policy")).to_csv(
        out / "e3_test_by_sensor_class.csv", index=False)

    say("\nKF-CP coverage level chosen on TRAINING windows (same rule as Round 2b):")
    say("   " + kf_t.to_string(index=False).replace("\n", "\n   "))
    cols = ["policy", "windows", "clusters", "wrong_h", "wrong_lo", "wrong_hi", "unknown_h", "first_wrong_pct",
            "withheld_alert_h"]
    main_scopes = ["Mine A test [classQ90]", "Mine A test [tau49]", "Mine B last 30%"]
    for sc in main_scopes + [f"Mine A test [fixed {fx:g}]" for fx in FIXED] + [f"Mine B last 30% [fixed {fx:g}]" for fx in FIXED]:
        d = by_scope[by_scope.scope == sc]
        if len(d):
            say(f"\n{sc}: per outage window (outage + 12 h), all lengths 1-24 h")
            say("   " + d[cols].to_string(index=False).replace("\n", "\n   "))

    # scenarios
    scen = e2.summarize(df[df.scope.isin(["Mine A test [classQ90]", "Mine B last 30%"])], by=("scope", "scenario", "policy"))
    hd = e2.summarize(rnd[(rnd.high_dust == 1) & rnd.scope.isin(main_scopes)], by=("scope", "policy"))
    hd.insert(1, "scenario", "high dust (subset)")
    scen = pd.concat([scen, hd], ignore_index=True)
    scen.to_csv(out / "e6_scenarios.csv", index=False)
    say("\nE6 scenarios (held-out data): wrong h / UNKNOWN h per outage")
    pv = scen.pivot_table(index=["scope", "policy"], columns="scenario", values=["wrong_h", "unknown_h"], observed=True)
    say("   " + pv.round(4).to_string().replace("\n", "\n   "))
    if cov_b is not None:
        wb_ = e2.summarize(rnd[rnd.scope == "Mine B last 30%"].assign(scope=lambda d: d.cov_band.astype(str)),
                           by=("scope", "policy"))
        wb_ = wb_.rename(columns={"scope": "wind_band"})
        wb_.to_csv(out / "e6_mine_b_wind.csv", index=False)
        say("\nE6 Mine B last 30% by wind tercile at the outage start:")
        say("   " + wb_.pivot_table(index="policy", columns="wind_band", values="wrong_h", observed=True).round(4)
            .to_string().replace("\n", "\n   "))

    # paired intervals
    P = []
    for sc in main_scopes + [f"Mine A test [fixed {fx:g}]" for fx in FIXED] + [f"Mine B last 30% [fixed {fx:g}]" for fx in FIXED]:
        for sn in sorted(df[df.scope == sc].scenario.unique()):
            d = df[(df.scope == sc) & (df.scenario == sn)]
            for base in (list(BASE4[2:]) + [LOCF, KFM, SPR, LIN] + [DL_NAME[m] for m in DL_MODELS] + [NOCONF]
                         + ([kf_sel[sc]] if sc in kf_sel else [])):
                r = paired(d, base, "Ours", rng)
                if r:
                    P.append(dict(scope=sc, scenario=sn, **r))
        d = rnd[(rnd.scope == sc) & (rnd.high_dust == 1)]
        for base in ("D4C contradiction-only", "D4R re-confirm"):
            r = paired(d, base, "Ours", rng)
            if r:
                P.append(dict(scope=sc, scenario="high dust (subset)", **r))
    P = pd.DataFrame(P)
    P.to_csv(out / "e3_paired_vs_ours.csv", index=False)
    say("\nPaired cluster bootstrap, Ours vs each baseline (ratio of wrong hours; difference in UNKNOWN hours):")
    keepc = ["scope", "scenario", "baseline", "clusters", "baseline_wrong_h", "method_wrong_h", "wrong_ratio", "ratio_lo",
             "ratio_hi", "unknown_diff_h", "diff_lo", "diff_hi"]
    say("   " + P[P.scenario.isin(["random", "high dust (subset)"])][keepc].to_string(index=False).replace("\n", "\n   "))

    # possible-alert share
    pa = rnd[rnd.scope.isin(main_scopes) & rnd.policy.isin(["Ours", "EX exact"])]
    pa = pa.assign(unknown=pa.gap_unknown + pa.post_unknown).groupby(["scope", "policy"], observed=True)[
        ["unknown", "withheld_alert"]].sum().reset_index()
    pa["true_alert_share_of_unknown_pct"] = (100 * pa.withheld_alert / pa.unknown.clip(lower=1)).round(2)
    pa.to_csv(out / "e3_possible_alert_share.csv", index=False)
    say("\n'Possible alert': share of UNKNOWN hours in which the true state was ALERT:")
    say("   " + pa.to_string(index=False).replace("\n", "\n   "))

    # real-gap audit
    say(f"\nReal-gap audit on the recorded series (no ground truth needed) ... ({time.time() - t0:.0f} s)")
    RG = []
    for tn in ("classQ90", "tau49"):
        thr_of = thr_cls if tn == "classQ90" else {g: TAU for g in classes}
        for g in classes:
            ser = {k_: (s_["pm25_value"].to_numpy(float), e2b.ext_arrays(s_, med, cal, k_.split("#")[0]))
                   for k_, s_ in seg_all.items() if gname(k_) == g}
            RG.append(real_gap_audit(ser, thr_of[g], dA[g], SELECTED[tn], f"{g} [{tn}]"))
    RG.append(real_gap_audit({"B": (xb, None)}, float(np.nanpercentile(xb, 90)), dB, SELECTED["MineB"], "Mine B"))
    RG = pd.concat(RG)
    RG.to_csv(out / "e3_real_gap_audit.csv", index=False)
    say("   " + RG.to_string(index=False).replace("\n", "\n   "))

    figure(by_scope, kf_sel, out)

    if aggregation:
        say(f"\nPart E (Round 1b): hourly mean vs single readings, sub-hourly sensors, {n_seeds} random seeds ... "
            f"({time.time() - t0:.0f} s)")
        ag = aggregation_test(a, ni, thr_cls["Mine A sub-hourly (loc1-3)"], n_seeds, n_jobs, out)
        loc4 = [s_["pm25_value"].to_numpy(float) for k_, s_ in seg_all.items() if gname(k_) == "Mine A hourly (loc4)"]
        say(f"   loc4 (hourly loggers) ACF fingerprint for comparison: {_acf(loc4)}")
        show = ["variant", "threshold", "L", "windows", "acf_lag1", "threshold_own_q90", "p_changed_pct",
                "D4C_wrong_h", "D4C_unknown_h", "EX_unknown_h", "EXe95_wrong_h", "EXe95_unknown_h"]
        say("   " + ag[show].to_string(index=False).replace("\n", "\n   "))

    (out / "r3_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    say(f"\nDone in {time.time() - t0:.0f} s. Upload the folder (r3_windows.csv.gz can stay local): {out.resolve()}")
