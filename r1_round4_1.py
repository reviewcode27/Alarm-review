#!/usr/bin/env python3
"""Revision 1 - Round 4.1: untrusted-return rule, tolerance and endpoint evidence (follow-up to Round 4, E4.2).

Round 4 finding. With the confirmation tolerance at the training hourly bound q = 0.999 (log change 1.475 on Mine B,
about x4.4), 61.6% of spikes (x4) and 92.1% of stuck values passed confirmation. On Mine B, Observer-Empirical-u then
used the confirmed spike as ENDPOINT evidence (backward bounds over the outage) and raised false alerts after the
return: 289 of the 292 windows that got worse; spike wrong h per window 0.028 -> 0.105. The published Observer-Empirical
uses a return as endpoint evidence only if the next reading agrees within the evidence's own bound Delta_q
(q = 0.9 on Mine B), which rejects most spikes.

Rule fixed BEFORE this run (primary, "-u2"):
  trust the returning reading for the alarm when the next reading agrees within Delta at q_tol = 0.999 (as Round 4),
  but use it as endpoint evidence only if it also agrees within the evidence's own Delta_q (as published).
Sensitivity (reported, not used for selection): q_tol in {0.9, 0.99, 0.999} x endpoint rule {same tolerance, Delta_q}.

Outputs (OUT/r4_1): e41b_untrusted.csv (wrong / UNKNOWN / false / missed hours per window with cluster-bootstrap CIs,
corrupted returns trusted, genuine returns rejected), e41b_paired.csv (paired change against the published observer),
r41_windows.csv.gz, r41_summary.txt.

Jupyter (after the setup cell; restart the kernel first):
    import importlib, r1_round4 as r4, r1_round4_1 as r41
    importlib.reload(r4); importlib.reload(r41)
    r41.run(MINE_A, MINE_B, OUT / "r4_1", n_jobs=8,
            selection_csv=OUT / "r2b_evidence_v3" / "e2b_selection.csv")
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import r1_round2_e2 as e2
import r1_round2b_evidence as e2b
import r1_round3 as r3
import r1_round4 as r4
import r1_round1 as r1
import r1_data_audit as audit
import r0b_sampling_rate as sr
from r1_round2_e2 import WARM, POST, K, LENGTHS, STRIDE

VERSION = "r4.1 v1.1 (2026-12-05): + loosely confirmed return ablation (check = final r4 v1.4, prune = r4 v1.3, ignore = r4 v1.2); v1: untrusted-return tolerance and endpoint rule"
TOL_QS = (0.9, 0.99, 0.999)
PRIMARY = ("Observer-Empirical-u2 (tol 0.999, endpoint at evidence q; a return confirmed only within tol tests the "
           "evidence but does not narrow the set: r4 v1.4, set after the first freeze run; earlier forms shown as loose=...)")
SCEN = ("random", "spike_return", "stuck_return")
log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def policies(J):
    """(name, family, tol q, endpoint rule) for every display variant."""
    q_ev = J["sel"]["q"]
    out = [("EX", "EX", None, None), ("Observer-KF", "KF", None, None),
           ("Observer-Empirical", "EM", None, None)]
    for tq in TOL_QS:
        out += [(f"EX-u tol{tq:g}", "EX", tq, "same"), (f"Observer-KF-u tol{tq:g}", "KF", tq, "same"),
                (f"Observer-Empirical-u tol{tq:g} ep=same", "EM", tq, "same"),
                (f"Observer-Empirical-u tol{tq:g} ep=q{q_ev:g}", "EM", tq, "evidence")]
    final = f"Observer-Empirical-u tol0.999 ep=q{q_ev:g}"
    out += [(f"{final} loose=prune (r4 v1.3)", "EM", 0.999, "evidence-prune"),
            (f"{final} loose=ignore (r4 v1.2)", "EM", 0.999, "evidence-ignore")]
    return out


def worker(J):
    thr, x = J["thr"], J["x"]
    d1, env = J["dq"][J["sel"]["q"]]
    Q, R, cq = J["kf"]
    kq = J["kfcp_q"]
    pols = policies(J)
    rec = []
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
            cl = J["cluster"] if not J.get("block_h") else f"{J['cluster']}-w{t // J['block_h']}"
            ext_w = None
            if J["ext"] is not None and J["sel"]["sq"]:
                lo_, hi_ = J["ext"][J["sel"]["sq"]]
                ext_w = (lo_[t:t + w].copy(), hi_[t:t + w].copy())
            for scen in SCEN:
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
                klo = np.where(miss & ~np.isnan(cen), cen - c_ * sd, -r4.INF)
                khi = np.where(miss & ~np.isnan(cen), cen + c_ * sd, r4.INF)
                for nm, fam, tq, ep in pols:
                    st = {}
                    if tq is None:
                        if fam == "EX":
                            dsp = e2b.observe(y, thr, K)[0]
                        elif fam == "KF":
                            dsp = e2b.observe(y, thr, K, ext=(klo, khi))[0]
                        else:
                            dsp = e2b.observe(y, thr, K, d1, env, ext_w, True)[0]
                    else:
                        tol = J["dq"][tq][0]
                        if fam == "EX":
                            dsp = r4.observe_u(y, thr, K, tol=tol, stats=st)[0]
                        elif fam == "KF":
                            dsp = r4.observe_u(y, thr, K, ext=(klo, khi), tol=tol, stats=st)[0]
                        else:
                            dsp = r4.observe_u(y, thr, K, d1, env, ext_w, True, tol=tol, stats=st,
                                               ep_tol=(d1 if ep.startswith("evidence") else None),
                                               loose=(ep.split("-")[1] if "-" in ep else "check"))[0]
                    dsp = np.asarray(dsp)
                    wr = (dsp != 2) & (dsp != ref)
                    wr[:WARM] = False
                    trusted_ret = int(any(pi == WARM + L for pi, _ in st.get("trusted_returns", [])))
                    rec.append((J["scope"], scen, J["key"], cl, int(t), L, nm, fam, tq if tq else np.nan,
                                ep or "", int(wr.sum()), int((dsp[WARM:] == 2).sum()),
                                int((wr & (ref == 0)).sum()), int((wr & (ref == 1)).sum()), trusted_ret,
                                st.get("rejected", 0), st.get("integrity", 0), st.get("conflicts", 0)))
    return pd.DataFrame(rec, columns=["scope", "scenario", "key", "cluster", "t", "L", "policy", "family", "tol_q",
                                      "endpoint", "wrong", "unknown", "false_alert_h", "missed_alert_h",
                                      "return_trusted", "rejected", "integrity", "conflicts"])


def boot_mean(d, col, rng, B):
    g = d.groupby("cluster", observed=True)[col].agg(["sum", "count"])
    s_, n_ = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    ix = rng.integers(0, len(s_), size=(B, len(s_)))
    v = s_[ix].sum(1) / n_[ix].sum(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def run(a_path, b_path, out, n_jobs=None, selection_csv=None, kfcp=None, boot=1000):
    t0 = time.time()
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(r4.SEED)
    kfcp = kfcp or {"A": 0.9, "B": 0.8}
    say(VERSION)
    say(f"Primary rule: {PRIMARY}")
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
    kfA = {}
    for g in classes:
        Q, R = r3.kf_params(tr_by[g])
        kfA[g] = (Q, R, r3.kf_calibrate(tr_by[g], Q, R))
    med, _ = e2b.neighbour_medians(a)
    cal, _ = e2b.calibrate_spatial(seg_train, med, gname)
    xb = e2.mine_b_series(b_path)
    cut = int(0.7 * len(xb))
    thr_b = float(np.nanpercentile(xb[:cut], 90))
    dB = e2.deltas_from([xb[:cut]], e2b.TQS)
    Qb, Rb = r3.kf_params([xb[:cut]])
    kfB = (Qb, Rb, r3.kf_calibrate([xb[:cut]], Qb, Rb))
    for nm, dq in list(dA.items()) + [("Mine B", dB)]:
        say(f"   hourly log-change bound {nm}: " + ", ".join(f"q={q:g}: {dq[q][0]:.3f}" for q in TOL_QS))
    jobs = []
    for k_, s_ in seg_test.items():
        e = k_.split("#")[0]
        jobs.append(dict(key=k_, x=s_["pm25_value"].to_numpy(float), ext=e2b.ext_arrays(s_, med, cal, e), cluster=e,
                         scope="Mine A test [classQ90]", thr=thr_cls[gname(k_)], dq=dA[gname(k_)], kf=kfA[gname(k_)],
                         kfcp_q=kfcp["A"], sel=sel["classQ90"]))
    for c0 in range(cut, len(xb), 720):
        jobs.append(dict(key="MineB", x=xb, ext=None, cluster="B", block_h=168, scope="Mine B last 30%", thr=thr_b,
                         dq=dB, kf=kfB, kfcp_q=kfcp["B"], sel=sel["MineB"], t_rng=(c0, min(c0 + 720, len(xb)), len(xb))))
    say(f"\nMatched windows: {len(jobs)} jobs, {n_jobs} workers ... ({time.time() - t0:.0f} s)")
    res = None
    if n_jobs > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                res = list(ex.map(worker, jobs, chunksize=1))
        except Exception as e:
            say(f"   parallel run failed ({type(e).__name__}: {e}); running serially")
    if res is None:
        res = [worker(j) for j in jobs]
    df = pd.concat(res, ignore_index=True)
    df.to_csv(out / "r41_windows.csv.gz", index=False)
    say(f"   {len(df):,} records ({time.time() - t0:.0f} s)")
    say(f"   integrity faults: {int(df.integrity.sum())} (must be 0); evidence conflicts: {int(df.conflicts.sum())}")

    rows = []
    for (sc, scen, pol), d in df.groupby(["scope", "scenario", "policy"], observed=True):
        lo, hi = boot_mean(d, "wrong", rng, boot)
        rows.append(dict(scope=sc, scenario=scen, policy=pol, tol_q=d.tol_q.iloc[0], endpoint=d.endpoint.iloc[0],
                         windows=len(d), wrong_h=round(d.wrong.mean(), 4), wrong_lo=round(lo, 4), wrong_hi=round(hi, 4),
                         unknown_h=round(d.unknown.mean(), 3), false_alert_h=round(d.false_alert_h.mean(), 4),
                         missed_alert_h=round(d.missed_alert_h.mean(), 4),
                         returns_trusted_pct=round(100 * d.return_trusted.mean(), 2),
                         windows_with_rejection_pct=round(100 * (d.rejected > 0).mean(), 2)))
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "e41b_untrusted.csv", index=False)

    prow = []
    base_of = {"EX": "EX", "KF": "Observer-KF", "EM": "Observer-Empirical"}
    for (sc, scen), d in df.groupby(["scope", "scenario"], observed=True):
        piv = d.pivot_table(index=["cluster", "key", "t", "L"], columns="policy", values=["wrong", "unknown"],
                            observed=True)
        cl = piv.index.get_level_values("cluster").astype(str).to_numpy()
        for nm, fam, tq, ep in policies(dict(sel=sel["classQ90"] if sc.startswith("Mine A") else sel["MineB"])):
            if tq is None:
                continue
            b = base_of[fam]
            for met in ("wrong", "unknown"):
                diff = (piv[met][nm] - piv[met][b]).to_numpy(float)
                g = pd.Series(diff).groupby(cl).agg(["sum", "count"])
                s_, n_ = g["sum"].to_numpy(), g["count"].to_numpy()
                ix = rng.integers(0, len(s_), size=(boot, len(s_)))
                bs = s_[ix].sum(1) / n_[ix].sum(1)
                prow.append(dict(scope=sc, scenario=scen, published=b, variant=nm, metric=f"{met}_h_per_window",
                                 diff=round(float(diff.mean()), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                                 hi=round(float(np.percentile(bs, 97.5)), 4)))
        # loosely confirmed return rule: the earlier rules against the final one (r4 v1.4)
        q_ev = (sel["classQ90"] if sc.startswith("Mine A") else sel["MineB"])["q"]
        final = f"Observer-Empirical-u tol0.999 ep=q{q_ev:g}"
        for alt in (f"{final} loose=prune (r4 v1.3)", f"{final} loose=ignore (r4 v1.2)"):
            for met in ("wrong", "unknown"):
                diff = (piv[met][alt] - piv[met][final]).to_numpy(float)
                g = pd.Series(diff).groupby(cl).agg(["sum", "count"])
                s_, n_ = g["sum"].to_numpy(), g["count"].to_numpy()
                ix = rng.integers(0, len(s_), size=(boot, len(s_)))
                bs = s_[ix].sum(1) / n_[ix].sum(1)
                prow.append(dict(scope=sc, scenario=scen, published=final, variant=alt, metric=f"{met}_h_per_window",
                                 diff=round(float(diff.mean()), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                                 hi=round(float(np.percentile(bs, 97.5)), 4)))
    pt = pd.DataFrame(prow)
    pt.to_csv(out / "e41b_paired.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        for sc in tab.scope.unique():
            say(f"\n{sc}: wrong h / UNKNOWN h / false-alert h per window; corrupted (or, random: genuine) returns trusted")
            t_ = tab[tab.scope == sc]
            wide = t_.pivot_table(index="policy", columns="scenario",
                                  values=["wrong_h", "unknown_h", "false_alert_h", "returns_trusted_pct"], aggfunc="first")
            wide.columns = [f"{s}:{m}" for m, s in wide.columns]
            cols = [f"{s}:{m}" for s in SCEN for m in ("wrong_h", "unknown_h", "false_alert_h", "returns_trusted_pct")]
            say(wide[[c for c in cols if c in wide.columns]].to_string())
        say("\nPaired change against the published observer (variant minus published, cluster-bootstrap 95% CI):")
        say(pt[pt.metric == "wrong_h_per_window"].to_string(index=False))
    say(f"\nDone in {time.time() - t0:.0f} s. Outputs in {out}")
    (out / "r41_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    return df
