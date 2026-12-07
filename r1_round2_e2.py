#!/usr/bin/env python3
"""Revision 1 - Round 2 (E2 + E8): exact feasible-state reconstruction of the persistence alert after outages.

Idea. The persistence alert is a finite automaton: state z = (h, up, down), h = held state, up/down = counters
(capped at k, which does not change behaviour). Each hourly reading only enters through its SIDE of the threshold
(above >= thr+u, below < thr-u, middle otherwise). During an outage the side of each missing hour is unknown, so
the twin tracks the SET of states the uninterrupted alert could be in:

    missing hour:   S_t = { F(z, s) : z in S_{t-1}, s admissible }
    valid reading:  S_t = { F(z, side(x_t)) : z in S_{t-1}, z consistent with x_t }
    display:        NORMAL / ALERT if every state in S_t has that h, otherwise UNKNOWN.

EX     all sides admissible (no assumption). Never shows a wrong state (soundness), and shows UNKNOWN only when two
       admissible histories disagree (no sound rule can show less UNKNOWN with the same information).
       There is no outage-tolerance parameter S: the guarantee depends on k and the pre-outage counters.
EXd_q  hourly rate bound: |log(1+x_t) - log(1+x_{t-1})| <= delta_q, with delta_q the q-quantile of hourly
       log-changes in TRAINING data, per sensor class (calibration, E8). Each state carries the interval of
       concentrations it is compatible with; sides that cannot be reached are excluded, and the first reading
       after the outage prunes states it cannot follow from. Sound whenever the outage respects the bound; if a
       return reading is impossible under the bound, the rule falls back to EX for that step (counted).
EXe_q  EXd plus a total-change envelope: after j hours without data, |log(1+x) - log(1+x_last)| <= env_q(j), with
       env_q(j) the q-quantile of j-hour log-changes in TRAINING data (much tighter than j * delta for long outages).

Thresholds: Mine A is run twice, with the frozen tau = 49 ug/m3 (Q90 of raw training rows, dominated by 1-min
sensors) and with the Q90 of hourly training values per sensor class ("classQ90"); Mine B uses its own P90.
Evaluation: fully valid windows (24 h warm-up, outage L = 1..24 masked, 12 h after), reference = the same alert on
the unmasked data, on Mine A test rows (delta from train rows), Mine A all rows, Mine B last 30% (threshold and
delta from the first 70%) and Mine B all. Compared with D2, D4, D4C, D4R, D4F from your code (utils.alerts,
dq_experiment_n). Plus: k sensitivity, recorded gaps, operator burden on the recorded series, guarantee checks.

Jupyter (after the setup cell; needs r1_round1.py, r1_data_audit.py, r0b_sampling_rate.py in revision1):
    import importlib, r1_round2_e2 as e2
    importlib.reload(e2)
    e2.run(MINE_A, MINE_B, OUT / "r2_e2", n_jobs=8)
"""
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from utils.alerts import alarm_with_quality
import dq_experiment_n as expN
from dq_experiment_l import WARM, POST, K, S, TAU, mine_b_series
import r1_data_audit as audit
import r0b_sampling_rate as sr
import r1_round1 as r1

SEED = 20241130
LENGTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 24)
STRIDE = 6
QS = (0.9, 0.95, 0.99, 0.999, 1.0)
Q_MAIN = 0.999
K_GRID = (2, 3, 4, 6)
ABOVE, BELOW, MIDDLE = 0, 1, 2
EPS = 1e-9   # log-scale tolerance (see Round 2b): keeps both sides admissible for readings that round to the threshold
log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


# ============================================================================ the reconstruction
def step(z, side, k):
    h, up, dn = z
    if side == ABOVE:
        up, dn = min(up + 1, k), 0
    elif side == BELOW:
        dn, up = min(dn + 1, k), 0
    else:
        up = dn = 0
    if h == 0 and up >= k:
        h = 1
    elif h == 1 and dn >= k:
        h = 0
    return (h, up, dn)


def exact_display(x, thr, u=0.0, k=K, delta=None, env=None):
    """Feasible-state display (0 normal, 1 alert, 2 UNKNOWN) and number of bound violations.
    delta=None -> EX (no assumption); delta=float -> EXd (hourly log-change bound);
    env=array -> EXe: additionally |log1p(x_{t0+j}) - log1p(x_{t0})| <= env[j] after j hours without data,
    where x_{t0} is the last valid reading (total-change envelope, tighter than j * delta)."""
    x = np.asarray(x, float)
    tA, tB = math.log1p(thr + u), math.log1p(max(thr - u, 0.0))
    inf = float("inf")
    feas = {(0, 0, 0): (-inf, inf)}
    out = np.zeros(len(x), dtype=int)
    viol, prev_missing = 0, False
    y0, j = None, 0
    for i, v in enumerate(x):
        new = {}
        if np.isnan(v):
            j += 1
            for z, (lo, hi) in feas.items():
                a, b = (-inf, inf) if delta is None else (max(lo - delta - EPS, 0.0), hi + delta + EPS)
                if env is not None and y0 is not None:
                    e = env[min(j, len(env) - 1)]
                    a, b = max(a, y0 - e - EPS, 0.0), min(b, y0 + e + EPS)
                    if a > b:
                        continue
                cand = []
                if b >= tA - EPS:
                    cand.append((ABOVE, max(a, tA - EPS), b))
                if a <= tB + EPS:
                    cand.append((BELOW, a, min(b, tB + EPS)))
                if u > 0 and a < tA and b >= tB:
                    cand.append((MIDDLE, max(a, tB), min(b, tA)))
                for side, l2, h2 in cand:
                    z2 = step(z, side, k)
                    if z2 in new:
                        l0, h0 = new[z2]
                        new[z2] = (min(l0, l2), max(h0, h2))
                    else:
                        new[z2] = (l2, h2)
            prev_missing = True
        else:
            y = math.log1p(max(v, 0.0))
            side = ABOVE if v >= thr + u else (BELOW if v < thr - u else MIDDLE)
            keep = feas
            if delta is not None and prev_missing:
                keep = {z: iv for z, iv in feas.items() if iv[0] - delta - EPS <= y <= iv[1] + delta + EPS}
                if env is not None and y0 is not None and abs(y - y0) > env[min(j + 1, len(env) - 1)] + EPS:
                    keep = {}
                if not keep:
                    viol += 1
                    keep = feas
            for z in keep:
                new[step(z, side, k)] = (y, y)
            prev_missing = False
            y0, j = y, 0
        if not new:  # every continuation excluded by the envelope: fall back (sound), count it
            viol += 1
            new = {}
            for z in feas:
                for side_ in (ABOVE, BELOW) + ((MIDDLE,) if u > 0 else ()):
                    new[step(z, side_, k)] = (-inf, inf)
        feas = new
        hs = {z[0] for z in feas}
        out[i] = hs.pop() if len(hs) == 1 else 2
    return out, viol


# ============================================================================ windows
def policies(thr, k, deltas):
    p = {
        "D2 timer": lambda y: (alarm_with_quality(y, thr, 0.0, k, S, gap="reset", flag=None), 0),
        "D4 hold": lambda y: (alarm_with_quality(y, thr, 0.0, k, S, gap="hold", flag="after_S"), 0),
        "D4C contradiction-only": lambda y: (expN.variant(y, thr, k=k, mode="contra"), 0),
        "D4R re-confirm": lambda y: (expN.variant(y, thr, k=k, mode="full"), 0),
        "D4F fast-alert": lambda y: (expN.variant(y, thr, k=k, mode="fast"), 0),
        "EX exact": lambda y: exact_display(y, thr, 0.0, k, None),
    }
    for q, (d1, env) in deltas.items():
        p[f"EXd q={q:g}"] = (lambda dd: (lambda y: exact_display(y, thr, 0.0, k, dd)))(d1)
        p[f"EXe q={q:g}"] = (lambda dd, ee: (lambda y: exact_display(y, thr, 0.0, k, dd, ee)))(d1, env)
    return p


def window_worker(args):
    key, x, cluster, group, scope, thr, deltas, k, lengths, stride, only = args
    pols = policies(thr, k, deltas)
    if only:
        pols = {n: f for n, f in pols.items() if n in only}
    n = len(x)
    cs = np.r_[0, np.cumsum(~np.isnan(x))]
    rec, chk = [], dict(clean_mismatch=0, ex_wrong=0, ex_post_unknown_gt_d4r=0)
    for L in lengths:
        w = WARM + L + POST
        for t in range(0, n - w + 1, stride):
            if cs[t + w] - cs[t] != w:
                continue
            xc = x[t:t + w]
            ref = alarm_with_quality(xc, thr, 0.0, k, S, gap="reset", flag=None)
            if L == lengths[0]:
                chk["clean_mismatch"] += int((exact_display(xc, thr, 0.0, k)[0] != ref).sum())
            y = xc.copy()
            y[WARM:WARM + L] = np.nan
            s0 = int(ref[WARM - 1])
            contra = int((xc[WARM + L] >= thr) != (s0 == 1))
            g, q = slice(WARM, WARM + L), slice(WARM + L, w)
            post_unk = {}
            for name, f in pols.items():
                d, viol = f(y)
                nonu = np.where(d[q] != 2)[0]
                r = dict(scope=scope, group=group, cluster=cluster, L=L, k=k, policy=name, s0=s0, contradicts=contra,
                         first_wrong=int(d[WARM + L] != 2 and d[WARM + L] != ref[WARM + L]),
                         gap_wrong=int(((d[g] != 2) & (d[g] != ref[g])).sum()),
                         gap_unknown=int((d[g] == 2).sum()),
                         post_wrong=int(((d[q] != 2) & (d[q] != ref[q])).sum()),
                         post_unknown=int((d[q] == 2).sum()),
                         withheld_alert=int(((ref[g.start:] == 1) & (d[g.start:] == 2)).sum()),
                         wait=int(nonu[0]) if len(nonu) else POST, violations=viol)
                rec.append(r)
                post_unk[name] = r["post_unknown"]
                if name == "EX exact":
                    chk["ex_wrong"] += r["gap_wrong"] + r["post_wrong"]
            if L > S and "EX exact" in post_unk and "D4R re-confirm" in post_unk:
                chk["ex_post_unknown_gt_d4r"] += int(post_unk["EX exact"] > post_unk["D4R re-confirm"])
    df = pd.DataFrame(rec)
    for c in ("scope", "group", "cluster", "policy"):
        if c in df:
            df[c] = df[c].astype("category")
    return df, chk


def run_windows(jobs, n_jobs):
    rec, chk = [], dict(clean_mismatch=0, ex_wrong=0, ex_post_unknown_gt_d4r=0)
    results = None
    if n_jobs and n_jobs > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                results = list(ex.map(window_worker, jobs, chunksize=1))
        except Exception as e:  # e.g. a notebook setup that cannot spawn workers
            say(f"   parallel run failed ({type(e).__name__}: {e}); running serially")
            results = None
    if results is None:
        results = [window_worker(j) for j in jobs]
    for r_, c_ in results:
        rec.append(r_)
        for kk in chk:
            chk[kk] += c_[kk]
    df = pd.concat(rec, ignore_index=True)
    for c in ("scope", "group", "cluster", "policy"):
        df[c] = df[c].astype(str).astype("category")
    return df, chk


# ============================================================================ calibration of delta (E8)
JMAX = 48


def deltas_from(series_list, qs=QS):
    """{q: (delta_1h, env)}: q-quantiles of |log1p change| over 1 h and over j = 0..JMAX hours (training data).
    env is made non-decreasing in j."""
    ch = {j: [] for j in range(1, JMAX + 1)}
    for x in series_list:
        y = np.log1p(np.clip(x, 0, None))
        for j in range(1, JMAX + 1):
            if j >= len(y):
                break
            dd = np.abs(y[j:] - y[:-j])
            ch[j].append(dd[~np.isnan(dd)])
    ch = {j: (np.concatenate(v) if v else np.array([0.0])) for j, v in ch.items()}
    out = {}
    for q in qs:
        env = np.array([0.0] + [float(np.quantile(ch[j], q)) if len(ch[j]) else np.inf for j in range(1, JMAX + 1)])
        out[q] = (env[1], np.maximum.accumulate(env))
    return out


# ============================================================================ summaries
def summarize(df, by=("scope", "L_band", "policy")):
    df = df.copy()
    df["L_band"] = pd.cut(df.L, [0, 2, S, 24], labels=["1-2 h", f"3-{S} h", f"{S + 1}-24 h"]).astype(str)
    df["wrong"] = df.gap_wrong + df.post_wrong
    df["unknown"] = df.gap_unknown + df.post_unknown
    df["one"] = 1
    rng = np.random.default_rng(SEED)
    rows = []
    for keys, d in df.groupby(list(by), observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        lo_w, hi_w = r1.cl_ci(d, "wrong", rng)
        lo_u, hi_u = r1.cl_ci(d, "unknown", rng)
        rows.append(dict(zip(by, keys), windows=len(d), clusters=d.cluster.nunique(),
                         wrong_h=round(d.wrong.mean(), 4), wrong_lo=round(lo_w, 4), wrong_hi=round(hi_w, 4),
                         gap_wrong_h=round(d.gap_wrong.mean(), 4), post_wrong_h=round(d.post_wrong.mean(), 4),
                         unknown_h=round(d.unknown.mean(), 3), unknown_lo=round(lo_u, 3), unknown_hi=round(hi_u, 3),
                         gap_unknown_h=round(d.gap_unknown.mean(), 3), post_unknown_h=round(d.post_unknown.mean(), 3),
                         first_wrong_pct=round(100 * d.first_wrong.mean(), 2),
                         withheld_alert_h=round(d.withheld_alert.mean(), 3), wait_mean_h=round(d.wait.mean(), 2),
                         bound_violation_pct=round(100 * (d.violations > 0).mean(), 3)))
    return pd.DataFrame(rows)


# ============================================================================ recorded gaps and burden
def recorded(series, thr, deltas, scope, k=K):
    pols = policies(thr, k, {Q_MAIN: deltas[Q_MAIN]})
    gaps, burden = [], []
    for name, f in pols.items():
        H = U = Uv = sw = 0
        for key, x in series.items():
            d = f(x)[0]
            base = alarm_with_quality(x, thr, 0.0, k, S, gap="reset", flag=None)
            v = ~np.isnan(x)
            H += len(x); U += int((d == 2).sum()); Uv += int(((d == 2) & v).sum())
            sw += int(np.abs(np.diff((d == 1).astype(int))).sum())
            s_, e_ = audit.runs(~v)
            for a, b in zip(s_, e_):
                if a == 0 or b >= len(x):
                    continue
                held = int(base[a - 1])
                hi = x[b] >= thr
                contra = (held == 0 and hi) or (held == 1 and not hi)
                j, wait = b, 0
                while j < len(x) and d[j] == 2 and wait < POST:
                    wait += int(v[j]); j += 1
                L = b - a
                gaps.append(dict(scope=scope, policy=name, gap_class="1-2 h" if L <= 2 else (f"3-{S} h" if L <= S else f">{S} h"),
                                 contradicts=int(contra), stale_return=int(contra and d[b] == held),
                                 unknown_at_return=int(d[b] == 2), gap_unknown_h=int((d[a:b] == 2).sum()), gap_h=L, wait=wait))
        burden.append(dict(scope=scope, policy=name, hours=H, unknown_pct_all_hours=round(100 * U / H, 2),
                           unknown_pct_while_data_present=round(100 * Uv / H, 2),
                           alert_switches_per_1000h=round(1000 * sw / H, 2)))
    g = pd.DataFrame(gaps)
    gs = g.groupby(["scope", "gap_class", "policy"], observed=True).agg(
        gaps=("gap_h", "size"), contradicting=("contradicts", "sum"), stale_returns=("stale_return", "sum"),
        unknown_at_return=("unknown_at_return", "sum"), gap_unknown_share=("gap_unknown_h", "sum"),
        gap_hours=("gap_h", "sum"), wait_mean_h=("wait", "mean")).reset_index()
    gs["gap_unknown_share"] = (100 * gs.gap_unknown_share / gs.gap_hours).round(1)
    return gs.drop(columns="gap_hours"), pd.DataFrame(burden)


# ============================================================================ figure
def figure(by_scope, by_len, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    present = set(by_scope.scope.astype(str))
    scopes = [s for s in ("Mine A test [classQ90]", "Mine A test [tau49]", "Mine B last 30%") if s in present]
    fig, ax = plt.subplots(1, len(scopes) + 1, figsize=(3.4 * (len(scopes) + 1), 3))
    ax = np.atleast_1d(ax)
    for a_, sc in zip(ax, scopes):
        d = by_scope[by_scope.scope.astype(str) == sc].set_index("policy")
        for pre, col in (("EXd", "#c62828"), ("EXe", "#1565c0")):
            e_ = d[d.index.str.startswith(pre)].sort_values("unknown_h")
            a_.plot(e_.unknown_h, e_.wrong_h, "-o", ms=3, color=col, label=f"{pre} (q grid)")
        a_.legend(frameon=False, fontsize=6)
        for nm, r in d.iterrows():
            if not nm.startswith("EX") or nm == "EX exact":
                a_.plot(r.unknown_h, r.wrong_h, "o", ms=4)
                a_.annotate(nm.split()[0], (r.unknown_h, r.wrong_h), xytext=(3, 3), textcoords="offset points", fontsize=6)
        a_.set_yscale("symlog", linthresh=1e-3)
        a_.set(xlabel="UNKNOWN h per outage (outage + 12 h)", ylabel="wrong h per outage", title=sc)
    d = by_len[(by_len.scope.astype(str) == scopes[0])]
    for nm in ("D4 hold", "D4C contradiction-only", "D4R re-confirm", "EX exact", f"EXe q={Q_MAIN:g}"):
        dd = d[d.policy == nm]
        ax[-1].plot(dd.L, dd.unknown_h, marker="o", ms=3, ls="--" if nm.startswith("EX") else "-",
                    label=nm.split()[0] + ("" if not nm.startswith("EXe") else f" {Q_MAIN:g}"))
    ax[-1].axvline(S + 0.5, color="grey", ls="--", lw=0.8)
    ax[-1].set(xlabel="outage length L (h)", ylabel="UNKNOWN h per outage", title=f"{scopes[0]}: UNKNOWN hours by L")
    ax[-1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "e2_frontier.png", dpi=200)
    fig.savefig(out / "e2_frontier.pdf")
    plt.close(fig)


# ============================================================================ main
def run(a_path, b_path, out, n_jobs=None):
    t0 = time.time()
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)

    say("Reading data, rebuilding split and segments ...")
    a = r1.add_split(audit.read_mine_a(a_path))
    seg_all, seg_test, seg_train = r1.series_for(a, "all"), r1.series_for(a, "test"), r1.series_for(a, "train")
    ni = sr.native_intervals(a)
    grp_of = dict(zip(ni.entity_id, np.where(ni.native_interval_min == 60, "Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")))
    gname = lambda key: grp_of.get(key.split("#")[0], "Mine A sub-hourly (loc1-3)")

    # E8: calibrate delta on training rows, per sensor class
    dA = {g: deltas_from([s["pm25_value"].to_numpy(float) for k_, s in seg_train.items() if gname(k_) == g])
          for g in ("Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")}
    xb = mine_b_series(b_path)
    cut = int(0.7 * len(xb))
    thr_b, thr_b70 = float(np.nanpercentile(xb, 90)), float(np.nanpercentile(xb[:cut], 90))
    dB = deltas_from([xb[:cut]])
    cal = pd.DataFrame([dict(sensor_class=g, q=q, delta_1h=round(v[0], 3), factor_1h=round(math.exp(v[0]), 2),
                             **{f"factor_{jj}h": round(math.exp(v[1][jj]), 2) for jj in (3, 6, 12, 24)},
                             **{f"factor_{jj}h_if_hourly_bound": round(math.exp(jj * v[0]), 1) for jj in (6, 24)})
                        for g, dd in list(dA.items()) + [("Mine B (first 70%)", dB)] for q, v in dd.items()])
    cal.to_csv(out / "e8_delta_calibration.csv", index=False)
    say("E8 calibrated change bounds (training data only; factor = largest multiplicative change allowed):")
    say("   " + cal.to_string(index=False).replace("\n", "\n   "))

    # thresholds: the frozen 49 ug/m3 (Q90 of raw rows, dominated by 1-min sensors) and the Q90 of HOURLY training
    # values computed separately per sensor class (each class alerts on its own top 10%, as Mine B already does)
    classes = ("Mine A hourly (loc4)", "Mine A sub-hourly (loc1-3)")
    thr_cls = {g: float(np.nanquantile(np.concatenate([s["pm25_value"].to_numpy(float) for k_, s in seg_train.items()
                                                       if gname(k_) == g]), 0.9)) for g in classes}
    THR_SETS = {"tau49": {g: TAU for g in classes}, "classQ90": thr_cls}
    say("\nMine A thresholds used: " + "; ".join(f"[{t}] " + ", ".join(f"{g}: {v:.1f}" for g, v in d.items())
                                                for t, d in THR_SETS.items()))
    say(f"Mine B thresholds: all {thr_b:.1f}; last 30% (from first 70%) {thr_b70:.1f}")

    Xb = {f"B{i}#0": xb[i * 720:(i + 1) * 720] for i in range(len(xb) // 720)}
    Xb_last = {k_: v for k_, v in Xb.items() if int(k_[1:].split("#")[0]) * 720 >= cut}
    jobs = []
    for tn, ts in THR_SETS.items():
        for scope_name, seg in (("Mine A test", seg_test), ("Mine A all", seg_all)):
            for k_, s_ in seg.items():
                g_ = gname(k_)
                jobs.append((k_, s_["pm25_value"].to_numpy(float), k_.split("#")[0], g_, f"{scope_name} [{tn}]",
                             ts[g_], dA[g_], K, LENGTHS, STRIDE, None))
    for k_, x in Xb_last.items():
        jobs.append((k_, x, k_, "Mine B", "Mine B last 30%", thr_b70, dB, K, LENGTHS, STRIDE, None))
    for k_, x in Xb.items():
        jobs.append((k_, x, k_, "Mine B", "Mine B all", thr_b, dB, K, LENGTHS, STRIDE, None))
    say(f"\nMatched windows: {len(jobs)} series, {n_jobs} workers ... ({time.time() - t0:.0f} s)")
    df, chk = run_windows(jobs, n_jobs)
    df.to_csv(out / "e2_windows.csv.gz", index=False)
    say(f"   {len(df):,} window-policy records ({time.time() - t0:.0f} s)")
    say("\nGuarantee checks (all must be 0):")
    say(f"   EX vs alert on unmasked data, mismatching hours: {chk['clean_mismatch']}")
    say(f"   EX wrong hours over all masked windows:          {chk['ex_wrong']}")
    say(f"   windows (L > {S}) where EX shows more post-return UNKNOWN than D4R: {chk['ex_post_unknown_gt_d4r']}")

    by_scope = summarize(df, by=("scope", "policy"))
    by_band = summarize(df, by=("scope", "L_band", "policy"))
    by_len = summarize(df, by=("scope", "L", "policy"))
    by_grp = summarize(df[df.scope.astype(str).str.startswith("Mine A all")], by=("scope", "group", "L_band", "policy"))
    by_contra = summarize(df.assign(ret=np.where(df.contradicts == 1, "return contradicts held state", "return agrees")),
                          by=("scope", "ret", "policy"))
    for nm, t in (("e2_by_scope", by_scope), ("e2_by_band", by_band), ("e2_by_length", by_len),
                  ("e2_by_sensor_class", by_grp), ("e2_by_return_type", by_contra)):
        t.to_csv(out / f"{nm}.csv", index=False)
    cols = ["policy", "windows", "wrong_h", "wrong_lo", "wrong_hi", "unknown_h", "post_unknown_h", "first_wrong_pct",
            "withheld_alert_h", "wait_mean_h", "bound_violation_pct"]
    for sc in [f"Mine A test [{t}]" for t in THR_SETS] + [f"Mine A all [{t}]" for t in THR_SETS] + ["Mine B last 30%"]:
        say(f"\n{sc}: per outage window (outage + 12 h after), all lengths 1-24 h")
        say("   " + by_scope[by_scope.scope == sc][cols].to_string(index=False).replace("\n", "\n   "))
    for sc in [f"Mine A all [{t}]" for t in THR_SETS] + ["Mine B all"]:
        say(f"\n{sc}, by outage band (wrong h / UNKNOWN h per window):")
        piv = by_band[by_band.scope == sc].pivot(index="policy", columns="L_band", values=["wrong_h", "unknown_h"])
        say("   " + piv.to_string().replace("\n", "\n   "))
    say("\nMine A all, by sensor class and outage band (wrong h / UNKNOWN h per window):")
    piv = by_grp.pivot_table(index=["scope", "group", "policy"], columns="L_band", values=["wrong_h", "unknown_h"])
    say("   " + piv.to_string().replace("\n", "\n   "))

    say(f"\nk sensitivity (Mine A all; L = 3, 6, 12, 24) ... ({time.time() - t0:.0f} s)")
    only = ("D4 hold", "D4C contradiction-only", "D4R re-confirm", "EX exact", f"EXd q={Q_MAIN:g}", f"EXe q={Q_MAIN:g}")
    kjobs = [(k_, s_["pm25_value"].to_numpy(float), k_.split("#")[0], gname(k_), f"Mine A all [{tn}]", ts[gname(k_)],
              {Q_MAIN: dA[gname(k_)][Q_MAIN]}, kk, (3, 6, 12, 24), STRIDE, only)
             for tn, ts in THR_SETS.items() for kk in K_GRID for k_, s_ in seg_all.items()]
    kjobs += [(k_, x, k_, "Mine B", "Mine B all", thr_b, {Q_MAIN: dB[Q_MAIN]}, kk, (3, 6, 12, 24), STRIDE, only)
              for kk in K_GRID for k_, x in Xb.items()]
    dk, _ = run_windows(kjobs, n_jobs)
    ks = summarize(dk, by=("scope", "k", "policy"))
    ks.to_csv(out / "e2_k_sensitivity.csv", index=False)
    say("   " + ks[["scope", "k", "policy", "wrong_h", "unknown_h", "first_wrong_pct"]].to_string(index=False).replace("\n", "\n   "))

    say(f"\nRecorded gaps and operator burden ... ({time.time() - t0:.0f} s)")
    G, Bd = [], []
    for tn, ts in THR_SETS.items():
        for g_ in classes:
            gg, bb = recorded({k_: s_["pm25_value"].to_numpy(float) for k_, s_ in seg_all.items() if gname(k_) == g_},
                              ts[g_], dA[g_], f"{g_} [{tn}]")
            G.append(gg); Bd.append(bb)
    gg, bb = recorded({"B#0": xb}, thr_b, dB, "Mine B")
    G, Bd = pd.concat(G + [gg]), pd.concat(Bd + [bb])
    G.to_csv(out / "e2_recorded_gaps.csv", index=False)
    Bd.to_csv(out / "e2_operator_burden.csv", index=False)
    say("   recorded gaps over 6 h:")
    say("   " + G[G.gap_class == f">{S} h"].to_string(index=False).replace("\n", "\n   "))
    say("   operator burden on the recorded series:")
    say("   " + Bd.to_string(index=False).replace("\n", "\n   "))

    figure(by_scope, by_len, out)
    (out / "r2_e2_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    say(f"\nDone in {time.time() - t0:.0f} s. Upload the folder except e2_windows.csv.gz: {out.resolve()}")
