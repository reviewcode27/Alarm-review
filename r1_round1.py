#!/usr/bin/env python3
"""Revision 1 - Round 1: reproduction check, robustness of the headline result, and E1 (derived-state staleness).

Part 0  Split    rebuilds the frozen 70/15/15 row split per sensor exactly as the Colab notebook did
                 (rows sorted by entity and time, first 70% train, next 15% validation, rest test).
                 Check: test scope must give 23 segments and 12,824 hourly positions (paper).
Part 1  Repro    runs YOUR Experiment N code (records / summarize / headline_cis) unchanged and prints the
                 Table III numbers next to the values in the draft.
Part 2  Robust   the same Experiment N code on the rate-aware loader (hour valid if >= 50% of the readings the
                 sensor should log in an hour) - answers reviewer point 2d.
Part 3  E1       how often the derived (persistence) state really changes during an outage, as a function of
                 outage length 1-24 h, pre-outage state, distance to the threshold, volatility and the
                 pre-outage counter; split by logging rate (hourly loc4 vs sub-hourly loc1-3) and Mine B.
                 Also the state-change probability against horizon on the uninterrupted series (no masking).
Part 4  Thr      what the frozen Q90 = 49 ug/m3 is made of (raw rows are dominated by 1-min sensors).

Jupyter (after the setup cell):
    import importlib, r1_round1 as r1
    importlib.reload(r1)
    r1.run(MINE_A, MINE_B, OUT / "r1_round1")

Needs, on sys.path: All_codes (for utils.alerts), All_codes/experiments (for dq_experiment_n / _l),
and revision1 (for r1_data_audit, r0b_sampling_rate). Detectors are imported, never re-implemented.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from utils.alerts import alarm_with_quality, hysteresis, hysteresis_reconfirm
import dq_experiment_n as expN
from dq_experiment_l import WARM, POST, K, S, TAU, mine_b_series
import r1_data_audit as audit
import r0b_sampling_rate as sr

SEED = 20241130
E1_LENGTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 18, 24)
E1_STRIDE = 6
BOOT = 500
DRAFT_TABLE3 = {  # Mine A, matched gaps > 6 h, from the draft (wrong h, UNKNOWN h per window)
    "D2 timer": (0.054, 0.00), "D4 hold": (0.054, 0.00), "D4C contradiction-only": (0.006, 0.06),
    "D4R re-confirm": (0.000, 2.03), "D4F fast-alert": (0.016, 1.96)}

log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


# ============================================================================ Part 0: data and split
def add_split(a):
    """Exact re-implementation of assign_entity_aware_split (Colab cell 4)."""
    a = a.sort_values(["entity_id", "recording_time"], kind="mergesort").reset_index(drop=True)
    split = np.empty(len(a), dtype=object)
    for _, idx in a.groupby("entity_id", sort=False).indices.items():
        n = len(idx)
        n_tr, n_va = int(np.floor(0.70 * n)), int(np.floor(0.15 * n))
        split[idx[:n_tr]] = "train"
        split[idx[n_tr:n_tr + n_va]] = "validation"
        split[idx[n_tr + n_va:]] = "test"
    a["split"] = split
    return a


def series_for(a, scope="all"):
    """Same as dq_experiments.load(core, split, scope); returns {segment_key: hourly DataFrame}."""
    if scope != "all":
        a = a[a["split"] == scope]
    return audit.segments(audit.hourly(a, drop_excluded=False, min_count=1))


def as_arrays(seg):
    return {k: s["pm25_value"].to_numpy(float) for k, s in seg.items()}


# ============================================================================ Part 1-2: Experiment N reproduction
def table3(df_records, label):
    summ = expN.summarize(df_records)
    ci = expN.headline_cis(df_records, B=1000)
    out = []
    for scope in summ.scope.unique():
        s = summ[(summ.scope == scope) & (summ.subset == "all windows")].set_index("policy")
        for pol, r in s.iterrows():
            d = DRAFT_TABLE3.get(pol, (np.nan, np.nan)) if scope == "Mine A full" else (np.nan, np.nan)
            out.append(dict(run=label, scope=scope, policy=pol, windows=int(r.windows),
                            wrong_h=r.wrong_h_per_window, draft_wrong_h=d[0],
                            unknown_h=r.unknown_h_per_window, draft_unknown_h=d[1]))
    return pd.DataFrame(out), summ, ci


# ============================================================================ Part 3: E1
def run_len_at_end(xc, thr):
    side = xc[WARM - 1] >= thr
    r, j = 1, WARM - 2
    while j >= 0 and (xc[j] >= thr) == side:
        r += 1
        j -= 1
    return r if side else -r


def e1_windows(meta, thr_of):
    """meta: {key: (x, cluster, group)}. Fully valid windows (warm 24 + outage L + post 12), outage masked."""
    pols = {
        "D2": lambda y, t: alarm_with_quality(y, t, 0.0, K, S, gap="reset", flag=None),
        "D4": lambda y, t: alarm_with_quality(y, t, 0.0, K, S, gap="hold", flag="after_S"),
        "D4C": lambda y, t: expN.variant(y, t, mode="contra"),
        "D4R": lambda y, t: expN.variant(y, t, mode="full"),
    }
    rec = []
    for key, (x, cl, grp) in meta.items():
        thr = thr_of[grp]
        n = len(x)
        cs = np.r_[0, np.cumsum(~np.isnan(x))]
        for L in E1_LENGTHS:
            w = WARM + L + POST
            for t in range(0, n - w + 1, E1_STRIDE):
                if cs[t + w] - cs[t] != w:
                    continue
                xc = x[t:t + w]
                ref = alarm_with_quality(xc, thr, 0.0, K, S, gap="reset", flag=None)
                y = xc.copy()
                y[WARM:WARM + L] = np.nan
                s0, sret = int(ref[WARM - 1]), int(ref[WARM + L])
                r = dict(group=grp, cluster=cl, segment=key, L=L, s0=s0,
                         changed_at_return=int(sret != s0),
                         changed_during_outage=int((ref[WARM:WARM + L] != s0).any()),
                         x_last=float(xc[WARM - 1]), dist_last=float(xc[WARM - 1] - thr),
                         vol6=float(np.std(xc[WARM - 6:WARM])), run_end=run_len_at_end(xc, thr),
                         x_return=float(xc[WARM + L]),
                         contradicts=int((xc[WARM + L] >= thr) != (s0 == 1)))
                for p, f in pols.items():
                    d = f(y, thr)
                    g, q = slice(WARM, WARM + L), slice(WARM + L, w)
                    r[f"{p}_first_wrong"] = int(d[WARM + L] != 2 and d[WARM + L] != ref[WARM + L])
                    r[f"{p}_gap_wrong"] = int(((d[g] != 2) & (d[g] != ref[g])).sum())
                    r[f"{p}_gap_unknown"] = int((d[g] == 2).sum())
                    r[f"{p}_post_wrong"] = int(((d[q] != 2) & (d[q] != ref[q])).sum())
                    r[f"{p}_post_unknown"] = int((d[q] == 2).sum())
                rec.append(r)
    return pd.DataFrame(rec)


def cl_ci(d, col, rng):
    g = d.groupby("cluster", observed=True)[col].agg(["sum", "count"])
    g = g[g["count"] > 0]
    a, b = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    if len(a) < 2:
        return np.nan, np.nan
    ix = rng.integers(0, len(a), size=(BOOT, len(a)))
    v = a[ix].sum(1) / np.maximum(b[ix].sum(1), 1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def e1_by_length(df):
    rng = np.random.default_rng(SEED)
    rows = []
    for (grp, L), d in df.groupby(["group", "L"]):
        lo, hi = cl_ci(d, "changed_at_return", rng)
        row = dict(group=grp, L=L, windows=len(d), clusters=d.cluster.nunique(),
                   p_changed_at_return_pct=round(100 * d.changed_at_return.mean(), 2),
                   ci_lo=round(100 * lo, 2), ci_hi=round(100 * hi, 2),
                   p_changed_during_outage_pct=round(100 * d.changed_during_outage.mean(), 2),
                   p_first_reading_contradicts_pct=round(100 * d.contradicts.mean(), 2))
        for p in ("D2", "D4", "D4C", "D4R"):
            row[f"{p}_first_wrong_pct"] = round(100 * d[f"{p}_first_wrong"].mean(), 2)
            row[f"{p}_wrong_h_gap+post"] = round((d[f"{p}_gap_wrong"] + d[f"{p}_post_wrong"]).mean(), 3)
            row[f"{p}_unknown_h_post"] = round(d[f"{p}_post_unknown"].mean(), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def e1_by_covariates(df):
    df = df.copy()
    df["L_band"] = np.where(df.L <= S, f"1-{S} h (held, never confirmed)", f"{S + 1}-24 h")
    df["dist_band"] = pd.cut(df.dist_last.abs(), [-0.1, 5, 15, 30, np.inf],
                             labels=["<5", "5-15", "15-30", ">30"])
    df["vol_band"] = pd.qcut(df.vol6.rank(method="first"), 3, labels=["low", "mid", "high"])
    df["counter_band"] = pd.cut(df.run_end.abs(), [0, 2, 5, np.inf], labels=["1-2", "3-5", "6+"])
    rows = []
    for cov in ("dist_band", "vol_band", "counter_band"):
        for (grp, lb, s0, b), d in df.groupby(["group", "L_band", "s0", cov], observed=True):
            if len(d) < 20:
                continue
            rows.append(dict(group=grp, outage=lb, state_before="alert" if s0 else "normal",
                             covariate=cov, band=str(b), windows=len(d),
                             p_changed_at_return_pct=round(100 * d.changed_at_return.mean(), 2),
                             p_contradicts_pct=round(100 * d.contradicts.mean(), 2),
                             D2_first_wrong_pct=round(100 * d.D2_first_wrong.mean(), 2)))
    return pd.DataFrame(rows)


def horizon_curve(meta, thr_of, H=48):
    """Uninterrupted series: P(persistence state at t+h differs from t), both known, and pooled ACF."""
    acc = {}
    for x, cl, grp in meta.values():
        thr = thr_of[grp]
        st = hysteresis(x, thr, 0.0)
        xd = x - np.nanmean(x)
        a = acc.setdefault(grp, dict(chg=np.zeros(H + 1), n=np.zeros(H + 1), chg_a=np.zeros(H + 1),
                                     n_a=np.zeros(H + 1), num=np.zeros(H + 1), den=np.zeros(H + 1)))
        for h in range(1, H + 1):
            if h >= len(x):
                break
            s1, s2 = st[:-h], st[h:]
            ok = (s1 != 2) & (s2 != 2)
            a["chg"][h] += ((s1 != s2) & ok).sum()
            a["n"][h] += ok.sum()
            oa = ok & (s1 == 1)
            a["chg_a"][h] += ((s1 != s2) & oa).sum()
            a["n_a"][h] += oa.sum()
            v1, v2 = xd[:-h], xd[h:]
            okx = ~np.isnan(v1) & ~np.isnan(v2)
            a["num"][h] += (v1[okx] * v2[okx]).sum()
            a["den"][h] += np.sqrt((v1[okx] ** 2).sum() * (v2[okx] ** 2).sum())
    rows = []
    for grp, a in acc.items():
        for h in range(1, H + 1):
            rows.append(dict(group=grp, horizon_h=h,
                             p_state_change_pct=round(100 * a["chg"][h] / max(a["n"][h], 1), 2),
                             p_change_from_alert_pct=round(100 * a["chg_a"][h] / max(a["n_a"][h], 1), 2),
                             acf=round(a["num"][h] / max(a["den"][h], 1e-9), 3)))
    d = pd.DataFrame(rows)
    dec = d[d.acf < np.exp(-1)].groupby("group").horizon_h.min().rename("decorrelation_h_acf_below_1_over_e")
    return d, dec


def e1_figure(bl, hz, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    for grp, d in bl.groupby("group"):
        ax[0].plot(d.L, d.p_changed_at_return_pct, marker="o", ms=3, label=grp)
        ax[0].fill_between(d.L, d.ci_lo, d.ci_hi, alpha=0.15)
        ax[2].plot(d.L, d.D2_first_wrong_pct, marker="o", ms=3, label=grp)
    for grp, d in hz.groupby("group"):
        ax[1].plot(d.horizon_h, d.p_state_change_pct, label=grp)
    for a_ in ax:
        a_.axvline(S + 0.5, color="grey", ls="--", lw=0.8)
    ax[0].set(xlabel="outage length L (h)", ylabel="derived state changed (%)",
              title="(a) state changed during the outage")
    ax[1].set(xlabel="horizon h (h)", ylabel="state differs after h (%)",
              title="(b) uninterrupted series")
    ax[2].set(xlabel="outage length L (h)", ylabel="timer shows a wrong state (%)",
              title="(c) first reading after return, D2")
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "e1_staleness.png", dpi=200)
    fig.savefig(out / "e1_staleness.pdf")
    plt.close(fig)


# ============================================================================ Part 4: threshold composition
def threshold_check(a, tr_seg, ni):
    tr = a[a.split == "train"]
    grp = dict(zip(ni.entity_id, np.where(ni.native_interval_min == 60, "hourly loggers (loc4)",
                                          "sub-hourly loggers (loc1-3)")))
    rows = [dict(basis="raw training rows (current definition)", group="all",
                 rows_or_hours=int(tr.pm25_value.notna().sum()), q90=round(float(tr.pm25_value.quantile(.9)), 1))]
    for g, d in tr.assign(g=tr.entity_id.map(grp)).groupby("g"):
        rows.append(dict(basis="raw training rows", group=g, rows_or_hours=int(d.pm25_value.notna().sum()),
                         q90=round(float(d.pm25_value.quantile(.9)), 1)))
    hh =pd.DataFrame({"v": pd.concat([s["pm25_value"] for s in tr_seg.values()]).to_numpy(),
                       "ent": np.concatenate([[k.split("#")[0]] * len(s) for k, s in tr_seg.items()])})
    rows.append(dict(basis="hourly training values (one per sensor-hour)", group="all",
                     rows_or_hours=int(hh.v.notna().sum()), q90=round(float(hh.v.quantile(.9)), 1)))
    for g, d in hh.assign(g=hh.ent.map(grp)).groupby("g"):
        rows.append(dict(basis="hourly training values", group=g, rows_or_hours=int(d.v.notna().sum()),
                         q90=round(float(d.v.quantile(.9)), 1)))
    return pd.DataFrame(rows)


# ============================================================================ main
def run(a_path, b_path, out, e1_threshold="classQ90"):
    """e1_threshold: "classQ90" (Q90 of hourly training values per sensor class; recommended main threshold)
    or "tau49" (the frozen draft threshold). Parts 0-2 always use tau = 49 so they reproduce the draft."""
    t0 = time.time()
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    say("Part 0: reading Mine A and rebuilding the frozen split ...")
    a = add_split(audit.read_mine_a(a_path))
    say("   split rows:", a.split.value_counts().to_dict())
    seg_all, seg_test, seg_train = series_for(a, "all"), series_for(a, "test"), series_for(a, "train")
    for name, seg, exp in (("all", seg_all, (109, 99300)), ("test", seg_test, (23, 12824))):
        pos = sum(len(s) for s in seg.values())
        ok = (len(seg), pos) == exp
        say(f"   scope {name}: {len(seg)} segments, {pos:,} hourly positions  "
            f"(draft: {exp[0]}, {exp[1]:,})  {'MATCH' if ok else 'DIFFERENT - tell me'}")
    Xa = as_arrays(seg_all)

    # equivalence of the imported detectors (D4R written two ways)
    mism = sum(int((expN.variant(x, TAU, mode="full") != hysteresis_reconfirm(x, TAU, 0.0)).sum()) for x in Xa.values())
    say(f"   check: D4R (variant) vs hysteresis_reconfirm mismatching hours = {mism} (expected 0)")

    say(f"\nPart 1: Experiment N reproduction ... ({time.time() - t0:.0f} s)")
    xb = mine_b_series(b_path)
    thr_b = float(np.nanpercentile(xb, 90))
    Xb = {f"B{i}#0": xb[i * 720:(i + 1) * 720] for i in range(len(xb) // 720)}
    recN = pd.concat([expN.records(Xa, "Mine A full", TAU), expN.records(Xb, "Mine B full (P90 threshold)", thr_b)])
    t3, summ, ci = table3(recN, "current loader")
    summ.to_csv(out / "p1_expN_summary_reproduced.csv", index=False)
    ci.to_csv(out / "p1_expN_intervals_reproduced.csv", index=False)

    say(f"Part 2: same code on the rate-aware loader (>= 50% of expected readings) ... ({time.time() - t0:.0f} s)")
    ni = sr.native_intervals(a)
    native = dict(zip(ni.entity_id, ni.native_interval_min))
    seg_rate = audit.segments(sr.hourly_rate_aware(a, native, 0.5))
    recR = expN.records(as_arrays(seg_rate), "Mine A full", TAU)
    t3r, summ_r, ci_r = table3(recR, "rate-aware loader")
    ci_r.to_csv(out / "p2_rate_aware_intervals.csv", index=False)
    T3 = pd.concat([t3, t3r])
    T3.to_csv(out / "p1_p2_table3_check.csv", index=False)
    say("\n   Table III check (Mine A, matched outages 7/12/24 h, 12 h after return; per window):")
    say("   " + T3[T3.scope == "Mine A full"].to_string(index=False).replace("\n", "\n   "))
    for lbl, c in (("current", ci), ("rate-aware", ci_r)):
        r = c[(c.scope == "Mine A full") & (c.policy == "D4C contradiction-only") & (c.measure == "wrong_hours_removed_pct")]
        if len(r):
            r = r.iloc[0]
            say(f"   D4C wrong hours removed ({lbl} loader): {r.estimate:.1f}% (95% CI {r.lo:.1f}-{r.hi:.1f}); draft: 89 (83-95)")

    say(f"\nPart 3: E1 derived-state staleness ... ({time.time() - t0:.0f} s) - this is the slow part")
    grp_of = dict(zip(ni.entity_id, np.where(ni.native_interval_min == 60, "Mine A hourly (loc4)",
                                             "Mine A sub-hourly (loc1-3)")))
    meta = {k: (x, k.split("#")[0], grp_of.get(k.split("#")[0], "Mine A sub-hourly (loc1-3)")) for k, x in Xa.items()}
    meta.update({k: (x, k.split("#")[0], "Mine B") for k, x in Xb.items()})
    if e1_threshold == "classQ90":
        cls = {}
        for k_, s_ in seg_train.items():
            cls.setdefault(grp_of.get(k_.split("#")[0], "Mine A sub-hourly (loc1-3)"), []).append(s_["pm25_value"].to_numpy(float))
        thr_of = {g: float(np.nanquantile(np.concatenate(v), 0.9)) for g, v in cls.items()}
    else:
        thr_of = {"Mine A hourly (loc4)": TAU, "Mine A sub-hourly (loc1-3)": TAU}
    thr_of["Mine B"] = thr_b
    say(f"   E1 thresholds ({e1_threshold}): " + ", ".join(f"{g}: {v:.1f}" for g, v in thr_of.items()))
    w = e1_windows(meta, thr_of)
    w.to_csv(out / "e1_windows.csv.gz", index=False)
    bl = e1_by_length(w)
    bl.to_csv(out / "e1_by_length.csv", index=False)
    cov = e1_by_covariates(w)
    cov.to_csv(out / "e1_by_covariates.csv", index=False)
    hz, dec = horizon_curve(meta, thr_of)
    hz.to_csv(out / "e1_horizon_curve.csv", index=False)
    e1_figure(bl, hz, out)
    say("   P(derived state changed by the return), by outage length:")
    say("   " + bl.pivot(index="L", columns="group", values="p_changed_at_return_pct").to_string().replace("\n", "\n   "))
    say("   windows per cell:")
    say("   " + bl.pivot(index="L", columns="group", values="windows").to_string().replace("\n", "\n   "))
    say("   decorrelation time (ACF < 1/e), hours:")
    say("   " + dec.to_string().replace("\n", "\n   "))

    say(f"\nPart 4: threshold composition ... ({time.time() - t0:.0f} s)")
    th = threshold_check(a, seg_train, ni)
    th.to_csv(out / "p4_threshold_composition.csv", index=False)
    say("   " + th.to_string(index=False).replace("\n", "\n   "))

    (out / "r1_round1_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    say(f"\nDone in {time.time() - t0:.0f} s. Upload the folder (e1_windows.csv.gz can stay local): {out.resolve()}")
