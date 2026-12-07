#!/usr/bin/env python3
"""Revision 1 - Round 4.2: protocol oracle, falsification latch, disjoint Kalman calibration (Draft 51 review).

No new model. Three parts.

A. ORACLE (no data, about a minute). The complete online observer with untrusted returns (r1_round4.observe_u) is
   compared with an independent history oracle on random series: consecutive rejected returns, outages that start
   while a confirmation is pending, readings within the tolerance of each other on both sides of the threshold,
   per-hour evidence that is valid or wrong. The oracle writes down, for every hour t, what is known at t (trusted
   side / missing with the sides the evidence admits / untrusted), enumerates EVERY side history consistent with
   that, runs the plain alarm on each, and shows a state only if all histories agree. Checks:
     O1 observer display == oracle display, every hour (per-hour evidence: exactness, Theorem 2)
     O2 never wrong when every trusted reading is correct and the evidence holds (Theorem 1)
     O3 relational evidence (hourly bound, envelope, backward pass; published v4 and -u): never wrong when the
        evidence holds and trusted readings are correct; integrity (definite display never contradicts EX)
     O4 falsification latch: after contradictory evidence the display equals the exact observer until the
        outage ends; latch=False reproduces the previous (v3) behaviour
   Shown displays are never revised (the observer is online by construction; the oracle uses only data up to t).

B. LATCH ON THE DATA. Observer v4 (falsification latch, the configuration of the paper from Draft 52 on, chosen
   for consistency with Theorem 1, not for its numbers) is rerun through Round 4 and Round 4.1 (outputs r4_v4 and
   r4_1_v4); Round 4 also runs the v3 observer on the same windows. Printed: paired change v4 - v3 (wrong /
   UNKNOWN hours, falsified outages), and the Table I row of Observer-Empirical (stale %, wrong h, UNKNOWN h).

C. DISJOINT KALMAN CALIBRATION. Window-level Kalman evidence (KF-W) with the two Kalman variances fitted on the
   first half of every training series and the conformal scores computed on the second half (strict rank, no
   fallback): the setting of Theorem 4 (b). Window state-error rate, trajectory coverage and coverage at
   q in {0.8, 0.9, 0.95, 0.99}, next to the Round 3.6 KF-W numbers.

Jupyter (after the setup cell; restart the kernel first):
    import importlib, r1_round2b_evidence as e2b, r1_round4 as r4, r1_round4_1 as r41, r1_round4_2 as r42
    for m in (e2b, r4, r41, r42): importlib.reload(m)
    r42.run(MINE_A, MINE_B, OUT, n_jobs=8, selection_csv=OUT / "r2b_evidence_v3" / "e2b_selection.csv")
Oracle only (no data):  r42.oracle_tests()
"""
import itertools
import math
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
import r1_round4_1 as r41
import r1_round1 as r1
import r1_data_audit as audit
import r0b_sampling_rate as sr
from r1_round2_e2 import WARM, POST, K, LENGTHS, STRIDE, ABOVE

VERSION = "r4.2 v1 (2026-12-05): protocol oracle, falsification latch (observer v4), disjoint KF-W"
INF = float("inf")
log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


# ============================================================================ A. oracle
def alarm_h(sides, k=K):
    """Plain persistence alarm on a side sequence (1 HIGH, 0 LOW) from NORMAL; returns h per hour."""
    h, u, d, out = 0, 0, 0, []
    for s in sides:
        if s:
            u, d = min(u + 1, k), 0
        else:
            u, d = 0, min(d + 1, k)
        if u >= k:
            h = 1
        if d >= k:
            h = 0
        out.append(h)
    return out


def protocol_status(x, thr, tol):
    """Independent re-statement of the untrusted-return protocol. Returns, per hour i, (kind, side, t_known):
    kind 'T' trusted from hour t_known on (untrusted before), 'M' missing, 'U' untrusted for good."""
    n = len(x)
    kind, side, known = ["M"] * n, [None] * n, [None] * n
    gap, cand = False, None
    ly = lambda v: math.log1p(max(v, 0.0))
    for i, v in enumerate(x):
        if np.isnan(v):
            cand = None
            gap = True
            continue
        s = int(v >= thr)
        if cand is not None:
            if abs(ly(v) - ly(x[cand])) <= tol + 1e-9:
                kind[cand], known[cand] = "T", i            # confirmed: trusted from hour i on
                kind[i], side[i], known[i] = "T", s, i
                cand, gap = None, False
            else:
                kind[cand] = "U"
                kind[i], side[i], known[i] = "U", s, None
                cand = i
        elif gap:
            kind[i], side[i] = "U", s
            cand = i
        else:
            kind[i], side[i], known[i] = "T", s, i
    return kind, side, known


def oracle_display(x, thr, tol, ev_sides, k=K):
    """Display per hour from the definition: all side histories consistent with what is known at t."""
    n = len(x)
    kind, side, known = protocol_status(x, thr, tol)
    out = np.full(n, 2, dtype=np.int8)
    snaps = {}
    for t in range(n):
        adm = []
        for i in range(n):
            if kind[i] == "T" and known[i] is not None and known[i] <= t:
                adm.append((side[i],))
            elif kind[i] == "M":
                adm.append(ev_sides[i])
            else:
                adm.append((0, 1))
        key = tuple(adm)
        if key not in snaps:
            hs = [set() for _ in range(n)]
            for comp in itertools.product(*adm):
                for j, h in enumerate(alarm_h(comp, k)):
                    hs[j].add(h)
            snaps[key] = hs
        h_t = snaps[key][t]
        out[t] = h_t.pop() if len(h_t) == 1 else 2
    return out


def _random_case(rng, n=13, thr=50.0):
    """Values near the threshold, with outages, corrupted returns and ties within the tolerance."""
    base = rng.choice([20.0, 35.0, 45.0, 48.0, 52.0, 55.0, 70.0, 120.0], size=n)
    x = base * np.exp(rng.normal(0, 0.15, n))
    for _ in range(rng.integers(1, 4)):                       # outages, possibly back to back
        a = int(rng.integers(1, n - 2))
        x[a:a + int(rng.integers(1, 5))] = np.nan
    true = x.copy()
    for i in range(1, n):                                     # true values behind the missing hours
        if np.isnan(true[i]):
            true[i] = rng.choice([30.0, 45.0, 55.0, 80.0])
    for i in range(1, n):                                     # corrupt some first returns (spike / stuck)
        if not np.isnan(x[i]) and np.isnan(x[i - 1]) and rng.random() < 0.35:
            x[i] = x[i] * 4 + 40 if rng.random() < 0.5 else (np.nan_to_num(x[max(0, i - 6)], nan=45.0))
    return x, true


def oracle_tests(n_cases=4000, seed=7, verbose=True):
    rng = np.random.default_rng(seed)
    thr, tA = 50.0, math.log1p(50.0)
    res = dict(O1_cases=0, O1_mismatch_hours=0, O2_cases=0, O2_wrong_hours=0, O3_cases=0, O3_wrong_hours=0,
               O3_integrity=0, O4_cases=0, O4_mismatch_hours=0, O4_v3_equal=0)
    v3 = getattr(e2b, "observe_v3", None)
    for c in range(n_cases):
        x, true = _random_case(rng)
        n = len(x)
        tol = float(rng.choice([0.05, 0.3, 1.0, 3.0]))
        # per-hour evidence at missing hours: both sides / true side / (5%) the wrong side
        ev, lo, hi, ev_ok = [], np.full(n, -INF), np.full(n, INF), True
        for i in range(n):
            if not np.isnan(x[i]):
                ev.append((0, 1))
                continue
            ts = int(true[i] >= thr)
            u = rng.random()
            s_ = (0, 1) if u < 0.5 else ((ts,) if u < 0.95 else (1 - ts,))
            ev.append(s_)
            if s_ == (1,):
                lo[i] = tA + 1e-3
            elif s_ == (0,):
                hi[i] = tA - 1e-3
            if ts not in s_:
                ev_ok = False
        st = {}
        d_obs, _ = r4.observe_u(x, thr, K, ext=(lo, hi), tol=tol, stats=st)
        d_orc = oracle_display(x, thr, tol, ev)
        res["O1_cases"] += 1
        res["O1_mismatch_hours"] += int((d_obs != d_orc).sum())
        # the same without evidence (EX-u): every missing hour admits both sides
        d_ex, _ = r4.observe_u(x, thr, K, tol=tol)
        d_exo = oracle_display(x, thr, tol, [(0, 1)] * n)
        res["O1_cases"] += 1
        res["O1_mismatch_hours"] += int((np.asarray(d_ex) != d_exo).sum())
        # O2: soundness when every trusted reading is correct and the evidence holds
        kind, side, known = protocol_status(x, thr, tol)
        trusted_ok = all(not (kind[i] == "T" and abs(x[i] - true[i]) > 1e-9) for i in range(n) if not np.isnan(x[i]))
        if ev_ok and trusted_ok:
            ref = np.array(alarm_h([int(v >= thr) for v in true]))
            res["O2_cases"] += 1
            res["O2_wrong_hours"] += int(((d_obs != 2) & (d_obs != ref)).sum())
        # O3: relational evidence that holds (bounds from the true series), published v4 and -u
        yl = np.log1p(true)
        dmax = float(np.max(np.abs(np.diff(yl)))) + 1e-6
        env = np.array([dmax * j for j in range(n + 2)])
        clean = all(np.isnan(x[i]) or abs(x[i] - true[i]) < 1e-9 for i in range(n))
        if clean:
            ref = np.array(alarm_h([int(v >= thr) for v in true]))
            dex = r4.ex_mask(r4.side_codes(x, thr), K)
            for dd in (e2b.observe(x, thr, K, dmax, env, None, True)[0],
                       r4.observe_u(x, thr, K, dmax, env, None, True, tol=dmax)[0]):
                dd = np.asarray(dd)
                res["O3_cases"] += 1
                res["O3_wrong_hours"] += int(((dd != 2) & (dd != ref)).sum())
                res["O3_integrity"] += int(((dd != 2) & (dex != 2) & (dd != dex)).sum())
        # O4: forced contradiction -> exact observer until the outage ends; v3 path unchanged
        if clean and np.isnan(x).any():
            bad_lo, bad_hi = np.full(n, -INF), np.full(n, INF)
            miss = np.where(np.isnan(x))[0]
            bad_lo[miss[0]], bad_hi[miss[0]] = math.log1p(5000), math.log1p(6000)   # impossible neighbour range
            st4 = {}
            d4 = np.asarray(e2b.observe(x, thr, K, 0.5, env, (bad_lo, bad_hi), True, stats=st4)[0])
            dex = r4.ex_mask(r4.side_codes(x, thr), K)
            if st4.get("falsified", 0):
                res["O4_cases"] += 1
                # from the contradicted hour to the end of that outage the display equals EX
                end = miss[0]
                while end + 1 < n and np.isnan(x[end + 1]):
                    end += 1
                res["O4_mismatch_hours"] += int((d4[miss[0]:end + 1] != dex[miss[0]:end + 1]).sum())
            if v3 is not None:
                a3 = np.asarray(e2b.observe(x, thr, K, 0.5, env, (bad_lo, bad_hi), True, latch=False)[0])
                b3 = np.asarray(v3(x, thr, K, 0.5, env, (bad_lo, bad_hi), True)[0])
                res["O4_v3_equal"] += int((a3 != b3).sum())
    ok = (res["O1_mismatch_hours"] == 0 and res["O2_wrong_hours"] == 0 and res["O3_wrong_hours"] == 0
          and res["O3_integrity"] == 0 and res["O4_mismatch_hours"] == 0 and res["O4_v3_equal"] == 0)
    if verbose:
        say("A. Protocol oracle (random cases with outages, corrupted returns, ties within tolerance):")
        say(f"   O1 observer = history oracle, per-hour evidence and none: {res['O1_cases']:,} runs, "
            f"{res['O1_mismatch_hours']} differing hours")
        say(f"   O2 sound when trusted readings are correct and evidence holds: {res['O2_cases']:,} cases, "
            f"{res['O2_wrong_hours']} wrong hours")
        say(f"   O3 relational evidence that holds (v4 and -u): {res['O3_cases']:,} runs, {res['O3_wrong_hours']} wrong "
            f"hours, {res['O3_integrity']} integrity faults")
        say(f"   O4 contradicted evidence -> exact observer to the end of the outage: {res['O4_cases']:,} cases, "
            f"{res['O4_mismatch_hours']} differing hours" + ("" if v3 is None else
                                                             f"; latch=False vs v3 code: {res['O4_v3_equal']} differing hours"))
        say(f"   => {'ALL PASS' if ok else 'FAILURE: see counts above'}")
    return res, ok


# ============================================================================ C. disjoint KF-W
def kfw_disjoint_worker(J):
    thr, x = J["thr"], J["x"]
    Q, R = J["kfp"]
    rad = J["rad"]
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
            y = xc.copy()
            y[g] = np.nan
            cen, sd, _ = r3.kf_gap(np.log1p(np.clip(y, 0, None)), Q, R)
            miss = np.isnan(y)
            tru = np.log1p(np.clip(xc[g], 0, None))
            cl = J["cluster"] if not J.get("block_h") else f"{J['cluster']}-w{t // J['block_h']}"
            for q, rq in rad.items():
                r_ = rq[L]
                lo = np.where(miss, cen - r_ * sd, -INF) if np.isfinite(r_) else np.full(w, -INF)
                hi = np.where(miss, cen + r_ * sd, INF) if np.isfinite(r_) else np.full(w, INF)
                covd = bool(np.all((tru >= lo[g] - 1e-9) & (tru <= hi[g] + 1e-9)))
                d = r4.ex_mask(r4.side_codes(y, thr, lo, hi), K)
                bad = bool(np.any((d[WARM:] != 2) & (d[WARM:] != ref[WARM:])))
                rec.append((J["scope"], cl, J["key"], int(t), L, q, int(covd), int(bad), int((d[WARM:] != 2).sum()),
                            L + POST))
    return pd.DataFrame(rec, columns=["scope", "cluster", "key", "t", "L", "q", "traj_covered", "window_wrong",
                                      "shown_h", "hours"])


def disjoint_kf(series_list, rng):
    """Fit (Q, R) on the first half of every series, conformal window scores on the second half (strict rank)."""
    fit = [s[:len(s) // 2] for s in series_list]
    cal = [s[len(s) // 2:] for s in series_list]
    Q, R = r3.kf_params(fit)
    sc = r4.kfw_scores(cal, Q, R, False, rng)
    rad = {}
    for q in (0.8, 0.9, 0.95, 0.99):
        acc, rq = 0.0, {}
        for L in LENGTHS:
            acc = max(acc, r4._rank_quantile(sc[L], q, True))
            rq[L] = acc
        rad[q] = rq
    return (Q, R), rad, {L: len(v) for L, v in sc.items()}


# ============================================================================ run
def run(a_path, b_path, out_root, n_jobs=None, selection_csv=None, boot=1000, skip_reruns=False):
    t0 = time.time()
    log_lines.clear()
    out_root = Path(out_root)
    out = out_root / "r4_2"
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(r4.SEED)
    say(VERSION)
    say(f"Observer: {e2b.OBSERVER_VERSION}")
    res, ok = oracle_tests()
    pd.DataFrame([res]).to_csv(out / "e42_oracle.csv", index=False)

    # ---------------------------------------------------------------- C. disjoint KF-W
    say(f"\nC. Window-level Kalman evidence, fitted and calibrated on disjoint halves of the training data "
        f"({time.time() - t0:.0f} s)")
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
    thr_cls = {g: float(np.nanquantile(np.concatenate(tr_by[g]), 0.9)) for g in classes}
    kfd, counts = {}, []
    for g in classes:
        kfp, rad, nL = disjoint_kf(tr_by[g], rng)
        kfd[g] = (kfp, rad)
        counts += [dict(scope=g, L=L, n_cal=n_) for L, n_ in nL.items()]
    xb = e2.mine_b_series(b_path)
    cut = int(0.7 * len(xb))
    thr_b = float(np.nanpercentile(xb[:cut], 90))
    kfpB, radB, nLB = disjoint_kf([xb[:cut]], rng)
    counts += [dict(scope="Mine B", L=L, n_cal=n_) for L, n_ in nLB.items()]
    pd.DataFrame(counts).to_csv(out / "e42_kfw_disjoint_counts.csv", index=False)
    jobs = [dict(key=k_, x=s_["pm25_value"].to_numpy(float), cluster=k_.split("#")[0], scope="Mine A test [classQ90]",
                 thr=thr_cls[gname(k_)], kfp=kfd[gname(k_)][0], rad=kfd[gname(k_)][1]) for k_, s_ in seg_test.items()]
    for c0 in range(cut, len(xb), 720):
        jobs.append(dict(key="MineB", x=xb, cluster="B", block_h=168, scope="Mine B last 30%", thr=thr_b, kfp=kfpB,
                         rad=radB, t_rng=(c0, min(c0 + 720, len(xb)), len(xb))))
    res_ = None
    if n_jobs > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                res_ = list(ex.map(kfw_disjoint_worker, jobs, chunksize=1))
        except Exception as e:
            say(f"   parallel run failed ({type(e).__name__}: {e}); running serially")
    if res_ is None:
        res_ = [kfw_disjoint_worker(j) for j in jobs]
    kw = pd.concat([r for r in res_ if len(r)], ignore_index=True)
    rows = []
    for (sc, q), d in kw.groupby(["scope", "q"]):
        blo, bhi = r4.boot_ci(d.assign(one=1), "window_wrong", "one", rng, boot)
        rows.append(dict(scope=sc, q=q, windows=len(d), window_error_pct=round(100 * d.window_wrong.mean(), 3),
                         boot_lo_pct=round(100 * blo, 3), boot_hi_pct=round(100 * bhi, 3),
                         traj_coverage_pct=round(100 * d.traj_covered.mean(), 2),
                         coverage_pct=round(100 * d.shown_h.sum() / d.hours.sum(), 1), budget_pct=round(100 * (1 - q), 1)))
    kt = pd.DataFrame(rows)
    kt.to_csv(out / "e42_kfw_disjoint.csv", index=False)
    say(f"   Kalman variances fitted on the first half of each training series; conformal ranks on the second half")
    cc = pd.DataFrame(counts)
    say("   calibration outages per length (min-max): " + "; ".join(
        f"{g}: {e.n_cal.min():,}-{e.n_cal.max():,}" for g, e in cc.groupby("scope")))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        say(kt.to_string(index=False))

    # ---------------------------------------------------------------- B. latch on the data
    if not skip_reruns:
        say(f"\nB. Round 4 and Round 4.1 rerun with observer v4 ({time.time() - t0:.0f} s)  [slow part]")
        df, _ = r4.run(a_path, b_path, out_root / "r4_v4", n_jobs=n_jobs, selection_csv=selection_csv, boot=boot,
                       bench_on=False)
        r41.run(a_path, b_path, out_root / "r4_1_v4", n_jobs=n_jobs, selection_csv=selection_csv, boot=boot)
        say(f"\nB. Observer v4 (falsification latch) against v3, same windows ({time.time() - t0:.0f} s)")
        d0 = df.assign(wrong=df.gap_wrong + df.post_wrong, unknown=df.gap_unknown + df.post_unknown)
        rows = []
        for (sc, scen), d in d0[d0.policy.isin([r4.OEM, r4.OEM3])].groupby(["scope", "scenario"]):
            p = d.pivot_table(index=["cluster", "key", "t", "L"], columns="policy",
                              values=["wrong", "unknown", "falsified"], observed=True)
            for met in ("wrong", "unknown"):
                diff = (p[met][r4.OEM] - p[met][r4.OEM3]).to_numpy(float)
                cl = p.index.get_level_values("cluster").astype(str).to_numpy()
                g = pd.Series(diff).groupby(cl).agg(["sum", "count"])
                ix = rng.integers(0, len(g), size=(boot, len(g)))
                bs = g["sum"].to_numpy()[ix].sum(1) / g["count"].to_numpy()[ix].sum(1)
                rows.append(dict(scope=sc, scenario=scen, metric=met + "_h_per_window",
                                 v3=round(float(p[met][r4.OEM3].mean()), 4), v4=round(float(p[met][r4.OEM].mean()), 4),
                                 diff=round(float(diff.mean()), 4), lo=round(float(np.percentile(bs, 2.5)), 4),
                                 hi=round(float(np.percentile(bs, 97.5)), 4),
                                 windows_falsified_pct=round(100 * float((p["falsified"][r4.OEM] > 0).mean()), 2)))
        cmp_ = pd.DataFrame(rows)
        cmp_.to_csv(out / "e42_v4_vs_v3.csv", index=False)
        tab1 = []
        for sc, d in d0[(d0.scenario == "random") & d0.policy.isin([r4.OEM, r4.OEM3, r4.D4C])].groupby("scope"):
            for pol, e in d.groupby("policy"):
                c = e[e.contradicts == 1]
                tab1.append(dict(scope=sc, policy=pol, stale_pct=round(100 * c.first_wrong.mean(), 1),
                                 wrong_h=round(e.wrong.mean(), 4), unknown_h=round(e.unknown.mean(), 2),
                                 contradicting_windows=len(c)))
        t1 = pd.DataFrame(tab1)
        t1.to_csv(out / "e42_table1_rows.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            say(cmp_.to_string(index=False))
            say("\n   Table I rows (random outages):")
            say(t1.to_string(index=False))
    say(f"\nDone in {time.time() - t0:.0f} s. Outputs in {out}, {out_root / 'r4_v4'}, {out_root / 'r4_1_v4'}")
    (out / "r42_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
