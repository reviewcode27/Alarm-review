#!/usr/bin/env python3
"""Revision 1 - Round 5: FREEZE RUN. One code version, one run, every table and figure of the paper.

Final method (Algorithm 1 of the paper):
  untrusted first return, confirmed by the next reading within the training hourly bound at q = 0.999; a confirmed
  return is always checked against the forward evidence (hourly bound, envelope) and re-reads the outage backwards
  only within the evidence's own bound; a candidate followed by a missing hour stays untrusted; contradicted
  evidence falsifies the evidence of that outage and the exact observer takes over until the outage ends.
  EX, Observer-KF and Observer-Empirical all use this protocol. The earlier configuration that trusts the
  returning reading ("P") is kept only as a historical comparison.

Parts
  A  Checks (no data): exhaustive alarm verification (Round 4 V1-V7), history oracle (Round 4.2 O1-O4), named
     regression tests (incl. missing -> candidate -> missing -> candidate -> trusted), and four planted protocol
     errors that the oracle must detect.
  B  Main evaluation (Round 4 and 4.1 code with the final protocol) -> Tables I, IV, V, Fig. 3, episodes, timings.
  C  Window-level Kalman evidence that does not need the outage length: Kalman variances fitted on the first half
     of every training series; ONE envelope calibrated on the maximum normalised error over the first H = 24 hours
     after outage onset on the second half (strict rank ceil((n+1)q), unbounded if it exceeds n); used for every
     hour of every outage up to H hours, through the final protocol. The known-duration variant (radius by final
     outage length, Round 3.6) is reported next to it as an offline sensitivity analysis only -> Table III.
  D  Recorded outages, TEST periods only, training thresholds: absolute hours shown, UNKNOWN, VERIFIED,
     CONDITIONAL (or unsupported) and contradicted per method; post-return hours are cut at the next outage, so no
     hour is counted twice; outages before the first run of k equal readings of a series are skipped (the alarm
     state is not yet identifiable there) -> Table VI.
  E  Manifest: SHA-256 of every code and data file, package versions, settings, and every output file.

Jupyter (after the setup cell; restart the kernel first; replace ALL r1_*.py files from this delivery):
    import importlib, r1_round2b_evidence as e2b, r1_round4 as r4, r1_round4_1 as r41, r1_round4_2 as r42
    import r1_round5_freeze as r5
    for m in (e2b, r4, r41, r42, r5): importlib.reload(m)
    r5.run(MINE_A, MINE_B, OUT / "r5_freeze", n_jobs=8,
           selection_csv=OUT / "r2b_evidence_v3" / "e2b_selection.csv")
Checks only (no data, ~2 min):  r5.checks(OUT / "r5_freeze")
"""
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import sys
import tempfile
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
import r1_round4_2 as r42
import r1_round1 as r1
import r1_data_audit as audit
import r0b_sampling_rate as sr
from r1_round2_e2 import WARM, POST, K, LENGTHS, STRIDE

VERSION = "r5 freeze v2 (2026-12-05): r4 v1.4 loose-return rule, checks R6-R7; v1: first freeze run"
H = 24                       # maximum outage horizon of the real-time envelope (h)
QS = (0.8, 0.9, 0.95, 0.99)
INF = float("inf")
log_lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


# ============================================================================ A. checks
def regression_tests():
    """Named cases with hand-checked expectations, each also compared with the history oracle."""
    thr, k = 50.0, K
    tests = []
    nan = np.nan
    # R1 (Draft 52 review): missing -> HIGH candidate -> missing -> HIGH candidate -> trusted HIGH.
    #     Hour 2's candidate is discarded at hour 3 (stays untrusted); hour 5 confirms hour 4; the set at hour 5 holds
    #     both NORMAL (hour 3 LOW) and ALERT (hour 3 HIGH): the display must be UNKNOWN, not ALERT.
    x = np.array([30, 30, 30, nan, 70, nan, 70, 70, 70, 70], float)
    d, _ = r4.observe_u(x, thr, k, tol=0.5)
    o = r42.oracle_display(x, thr, 0.5, [(0, 1)] * len(x))
    tests.append(("R1 missing-candidate-missing-candidate-trusted", bool(np.array_equal(d, o)) and d[7] == 2))
    # R2 two rejected candidates in a row, then agreement
    x = np.array([30, 30, 30, nan, nan, 200, 30, 70, 70, 70, 70], float)
    d, _ = r4.observe_u(x, thr, k, tol=0.3)
    o = r42.oracle_display(x, thr, 0.3, [(0, 1)] * len(x))
    tests.append(("R2 consecutive rejected candidates", bool(np.array_equal(d, o))))
    # R3 values within the tolerance on both sides of the threshold
    x = np.array([30, 30, 30, nan, 49, 51, 49, 51, 52, 53, 54], float)
    d, _ = r4.observe_u(x, thr, k, tol=0.1)
    o = r42.oracle_display(x, thr, 0.1, [(0, 1)] * len(x))
    tests.append(("R3 readings within tolerance across the threshold", bool(np.array_equal(d, o))))
    # R4 falsified evidence persists across a rejected candidate and clears after the outage
    x = np.array([30, 30, 30, nan, nan, nan, 300, 30, 30, 30, nan, 30, 30], float)
    lo, hi = np.full(len(x), -INF), np.full(len(x), INF)
    lo[4], hi[4] = math.log1p(5000), math.log1p(6000)
    st = {}
    d, _ = r4.observe_u(x, thr, k, 0.5, None, (lo, hi), False, tol=0.3, stats=st)
    dex, _ = r4.observe_u(x, thr, k, tol=0.3)
    tests.append(("R4 latch persists across a rejected candidate", st.get("falsified", 0) >= 1
                  and bool(np.array_equal(d[4:10], dex[4:10]))))
    # R5 a confirmed return that the forward evidence cannot explain falsifies the evidence (Round 5 check)
    #     (the next reading agrees within the tolerance but not within the evidence bound, so no backward re-reading)
    x = np.array([30, 30, 30, nan, nan, 900, 1200, 1200, 1200], float)
    env = np.array([0.2 * j for j in range(20)])
    st = {}
    d, _ = r4.observe_u(x, thr, k, 0.2, env, None, True, tol=2.0, stats=st, ep_tol=0.2)
    dex, _ = r4.observe_u(x, thr, k, tol=2.0)
    tests.append(("R5 unexplained confirmed return -> exact observer", st.get("falsified", 0) >= 1
                  and bool(np.array_equal(d[6:], dex[6:]))))
    # R6 (freeze v2) a return confirmed only within tol, not within ep_tol, may falsify the evidence but never narrows
    #     the set: on random series with corrupted returns, wherever the final rule shows a definite state, the
    #     narrower earlier rules (prune = r4 v1.3, ignore = r4 v1.2) show the same state; the rules must differ
    #     somewhere, so the case set exercises the branch.
    try:
        rng = np.random.default_rng(11)
        bad = differ = 0
        for _ in range(1500):
            T = int(rng.integers(10, 22))
            z = math.log1p(thr) + rng.normal(0, 0.6) + np.cumsum(rng.normal(0, 0.35, T))
            y = np.expm1(z)
            g0 = int(rng.integers(3, T - 5)); L = int(rng.integers(1, 6))
            y[g0:g0 + L] = nan
            if g0 + L < T and rng.random() < 0.5:
                y[g0 + L] *= rng.choice([2.0, 3.0, 4.0, 0.4])
            dl = float(rng.choice([0.3, 0.5, 0.8]))
            ev = np.array([dl * j for j in range(40)])
            kw = dict(tol=1.5, ep_tol=float(rng.choice([0.2, 0.4])))
            dc = r4.observe_u(y, thr, k, dl, ev, None, True, loose="check", **kw)[0]
            for lz in ("prune", "ignore"):
                do = r4.observe_u(y, thr, k, dl, ev, None, True, loose=lz, **kw)[0]
                bad += int(((dc != 2) & (do != dc)).sum())
                differ += int((do != dc).any())
        tests.append(("R6 loosely confirmed return never narrows the set", bad == 0 and differ > 0))
    except TypeError:
        tests.append(("R6 loosely confirmed return never narrows the set", False))
    # R7 the main evaluation uses the final Round 4 code
    tests.append(("R7 Round 4 code is r4 v1.4", r4.VERSION.startswith("r4 v1.4")))
    return tests


MUTATIONS = {
    "double advancement, no-evidence branch": ("                    else:\n                        keep = pfeas",
                                               "                    else:\n                        keep = feas"),
    "double advancement, evidence branch": ("keep, nv = e2b._return_evidence(pfeas,", "keep, nv = e2b._return_evidence(feas,"),
    "rejected candidate treated as trusted": ('                else:\n                    st["rejected"] += 1',
                                              '                else:\n                    st["rejected"] += 1\n                    j = 0'),
    "confirmation ignores the tolerance": ("if abs(y - yr) <= tol + EPS:", "if True:"),
}


def mutation_tests(n_cases=800):
    src = Path(r4.__file__).read_text(encoding="utf-8")
    out = []
    tmp = Path(tempfile.mkdtemp())
    sys.path.insert(0, str(tmp))
    try:
        for i, (nm, (a, b)) in enumerate(MUTATIONS.items()):
            if a not in src:
                out.append((nm, None))
                continue
            (tmp / f"r4_mut{i}.py").write_text(src.replace(a, b, 1), encoding="utf-8")
            m = importlib.import_module(f"r4_mut{i}")
            r42.r4 = m
            res, ok = r42.oracle_tests(n_cases=n_cases, verbose=False)
            out.append((nm, not ok))
    finally:
        r42.r4 = r4
        sys.path.remove(str(tmp))
    return out


def checks(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    say("A. Checks")
    ver = r4.verify(out)
    say(f"   exhaustive alarm verification (V1-V7, k = 2, 3, 4): {int(ver.passed.sum())} of {len(ver)} checks pass")
    res, ok = r42.oracle_tests()
    rt = regression_tests()
    for nm, p in rt:
        say(f"   [{'PASS' if p else 'FAIL'}] {nm}")
    mt = mutation_tests()
    for nm, caught in mt:
        say(f"   planted error '{nm}': {'detected' if caught else ('not applicable' if caught is None else 'NOT DETECTED')}")
    rows = [dict(check=f"V: {r.check} (k={r.k})", passed=bool(r.passed)) for r in ver.itertuples()]
    rows += [dict(check=f"oracle {k_}", passed=(v == 0) if "mismatch" in k_ or "wrong" in k_ or "integrity" in k_
                  or "equal" in k_ else True, value=v) for k_, v in res.items()]
    rows += [dict(check=nm, passed=p) for nm, p in rt]
    rows += [dict(check=f"planted error detected: {nm}", passed=bool(c)) for nm, c in mt]
    pd.DataFrame(rows).to_csv(out / "e5_checks.csv", index=False)
    all_ok = bool(ver.passed.all()) and ok and all(p for _, p in rt) and all(c for _, c in mt if c is not None)
    say(f"   => {'ALL CHECKS PASS' if all_ok else 'SOME CHECKS FAILED: see e5_checks.csv'}")
    return all_ok


# ============================================================================ shared set-up
def setup(a_path, b_path, selection_csv, rng):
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
    S = dict(sel=sel, seg_test=seg_test, gname=gname, classes=classes, tr_by=tr_by)
    S["dA"] = {g: e2.deltas_from(tr_by[g], e2b.TQS) for g in classes}
    S["thr"] = {g: float(np.nanquantile(np.concatenate(tr_by[g]), 0.9)) for g in classes}
    S["kfA"] = {}
    for g in classes:
        Q, R = r3.kf_params(tr_by[g])
        S["kfA"][g] = (Q, R, r3.kf_calibrate(tr_by[g], Q, R))
    S["med"], _ = e2b.neighbour_medians(a)
    S["cal"], _ = e2b.calibrate_spatial(seg_train, S["med"], gname)
    xb = e2.mine_b_series(b_path)
    cut = int(0.7 * len(xb))
    S.update(xb=xb, cut=cut, thr_b=float(np.nanpercentile(xb[:cut], 90)), dB=e2.deltas_from([xb[:cut]], e2b.TQS))
    Qb, Rb = r3.kf_params([xb[:cut]])
    S["kfB"] = (Qb, Rb, r3.kf_calibrate([xb[:cut]], Qb, Rb))
    return S


# ============================================================================ C. real-time window-level Kalman evidence
def realtime_scores(series_list, Q, R, rng, stride=6, cap=6000):
    """Score of one calibration outage of H hours starting at onset t0: max_h |y - centre| / sd (causal filter)."""
    w = WARM + H
    items = []
    for si, x in enumerate(series_list):
        yl = np.log1p(np.clip(x, 0, None))
        cs = np.r_[0, np.cumsum(np.isfinite(yl))]
        for t in range(0, len(yl) - w + 1, stride):
            if cs[t + w] - cs[t] == w:
                items.append((si, t))
    if len(items) > cap:
        items = [items[i] for i in rng.choice(len(items), cap, replace=False)]
    sc = []
    for si, t in items:
        yy = np.log1p(np.clip(series_list[si][t:t + w], 0, None)).copy()
        tru = yy[WARM:].copy()
        yy[WARM:] = np.nan
        cen, sd, _ = r3.kf_gap(yy, Q, R)
        sc.append(float(np.max(np.abs(tru - cen[WARM:]) / sd[WARM:])))
    return np.array(sc)


def kf_halves(series_list, rng):
    fit = [s[:len(s) // 2] for s in series_list]
    cal = [s[len(s) // 2:] for s in series_list]
    Q, R = r3.kf_params(fit)
    rt = realtime_scores(cal, Q, R, rng)
    known = r4.kfw_scores(cal, Q, R, False, rng)
    rad_rt = {q: r4._rank_quantile(rt, q, True) for q in QS}
    rad_kn = {}
    for q in QS:
        acc, rq = 0.0, {}
        for L in LENGTHS:
            acc = max(acc, r4._rank_quantile(known[L], q, True))
            rq[L] = acc
        rad_kn[q] = rq
    return (Q, R), rad_rt, rad_kn, len(rt), {L: len(v) for L, v in known.items()}


def kfw_worker(J):
    thr, x = J["thr"], J["x"]
    Q, R = J["kfp"]
    tol = J["tol"]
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
            for var, rads in (("real-time", J["rad_rt"]), ("known duration", J["rad_kn"])):
                for q in QS:
                    r_ = rads[q] if var == "real-time" else rads[q][L]
                    if np.isfinite(r_):
                        lo, hi = np.where(miss, cen - r_ * sd, -INF), np.where(miss, cen + r_ * sd, INF)
                    else:
                        lo, hi = np.full(w, -INF), np.full(w, INF)
                    covd = bool(np.all((tru >= lo[g] - 1e-9) & (tru <= hi[g] + 1e-9)))
                    d = np.asarray(r4.observe_u(y, thr, K, ext=(lo, hi), tol=tol)[0])
                    bad = bool(np.any((d[WARM:] != 2) & (d[WARM:] != ref[WARM:])))
                    rec.append((J["scope"], cl, J["key"], int(t), L, var, q, int(covd), int(bad),
                                int((d[WARM:] != 2).sum()), L + POST))
    return pd.DataFrame(rec, columns=["scope", "cluster", "key", "t", "L", "variant", "q", "traj_covered",
                                      "window_wrong", "shown_h", "hours"])


# ============================================================================ D. recorded outages
def recorded_gaps(series, thr, dq, sel, kf, kq, scope):
    """series: {key: (x, ext or None)}; test periods only."""
    base = e2.policies(thr, K, {})
    tol = dq[r4.TOL_Q][0]
    d1, env = dq[sel["q"]]
    Q, R, cq = kf
    rows = []
    for key, (x, ext) in series.items():
        ext_s = ext[sel["sq"]] if (ext and sel["sq"]) else None
        yl = np.log1p(np.clip(x, 0, None))
        cen, sd, jj = r3.kf_gap(yl, Q, R)
        miss = np.isnan(x)
        c_ = cq[kq][np.clip(jj, 0, len(cq[kq]) - 1)]
        klo = np.where(miss & ~np.isnan(cen), cen - c_ * sd, -INF)
        khi = np.where(miss & ~np.isnan(cen), cen + c_ * sd, INF)
        disp = {"EX": np.asarray(r4.observe_u(x, thr, K, tol=tol)[0]),
                "Observer-KF": np.asarray(r4.observe_u(x, thr, K, ext=(klo, khi), tol=tol)[0]),
                "Observer-Empirical": np.asarray(r4.observe_u(x, thr, K, d1, env, ext_s, True, tol=tol, ep_tol=d1)[0])}
        for nm in ("D4C contradiction-only", "D4R re-confirm"):
            disp[nm] = np.asarray(base[nm](x)[0])
        ex = disp["EX"]
        # first hour from which the alarm state is identifiable: completion of the first run of k equal readings
        sides = np.where(miss, -1, (np.nan_to_num(x) >= thr).astype(int))
        sync, run = None, 0
        for i in range(len(x)):
            run = run + 1 if (i > 0 and sides[i] >= 0 and sides[i] == sides[i - 1]) else (1 if sides[i] >= 0 else 0)
            if run >= K:
                sync = i
                break
        if sync is None:
            continue
        st, en = audit.runs(miss)
        for gi, (a_, b_) in enumerate(zip(st, en)):
            if a_ == 0 or b_ >= len(x) or a_ <= sync:
                continue
            nxt = st[gi + 1] if gi + 1 < len(st) else len(x)
            span = slice(a_, min(b_ + POST, nxt, len(x)))
            L = b_ - a_
            gc = "1-2 h" if L <= 2 else ("3-6 h" if L <= 6 else ">6 h")
            e_ = ex[span]
            for nm, d in disp.items():
                dd = d[span]
                dfn = dd != 2
                rows.append(dict(scope=scope, gap_class=gc, policy=nm, gaps=1, hours=len(dd),
                                 shown=int(dfn.sum()), unknown=int((~dfn).sum()),
                                 verified=int((dfn & (e_ != 2) & (dd == e_)).sum()),
                                 conditional_or_unsupported=int((dfn & (e_ == 2)).sum()),
                                 contradicted=int((dfn & (e_ != 2) & (dd != e_)).sum()),
                                 return_unsupported=int(d[b_] != 2 and ex[b_] == 2)))
    return pd.DataFrame(rows)


# ============================================================================ E. manifest
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(out, inputs, settings):
    here = Path(__file__).resolve().parent
    code = sorted(list(here.glob("r1_*.py")) + list(here.glob("r0b_*.py")))
    outs = sorted(p for p in Path(out).rglob("*") if p.is_file() and p.name != "manifest.json")
    m = dict(version=VERSION, observer=e2b.OBSERVER_VERSION, round4=r4.VERSION, created=time.strftime("%Y-%m-%d %H:%M:%S"),
             python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
             packages={p: importlib.import_module(p).__version__ for p in ("numpy", "pandas", "scipy")
                       if importlib.util.find_spec(p)},
             settings=settings,
             code={p.name: sha(p) for p in code},
             inputs={str(k): (sha(v) if v and Path(v).exists() else None) for k, v in inputs.items()},
             outputs={str(p.relative_to(out)): sha(p) for p in outs})
    (Path(out) / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


# ============================================================================ run
def run(a_path, b_path, out, n_jobs=None, selection_csv=None, boot=1000):
    t0 = time.time()
    log_lines.clear()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    rng = np.random.default_rng(r4.SEED)
    say(VERSION)
    say(f"Observer: {e2b.OBSERVER_VERSION}")
    say(f"Round 4 code: {r4.VERSION}")
    ok = checks(out / "checks")

    # ---------------------------------------------------------------- B. main evaluation
    say(f"\nB. Main evaluation with the final protocol ({time.time() - t0:.0f} s)  [slow part]")
    df, _ = r4.run(a_path, b_path, out / "main", n_jobs=n_jobs, selection_csv=selection_csv, boot=boot, bench_on=True)
    r41.run(a_path, b_path, out / "returns", n_jobs=n_jobs, selection_csv=selection_csv, boot=boot)
    d0 = df[df.scenario == "random"].assign(wrong=lambda d: d.gap_wrong + d.post_wrong,
                                            unknown=lambda d: d.gap_unknown + d.post_unknown)
    t1 = []
    for (sc, pol), e in d0.groupby(["scope", "policy"], observed=True):
        c = e[e.contradicts == 1]
        t1.append(dict(scope=sc, policy=pol, windows=len(e), stale_pct=round(100 * c.first_wrong.mean(), 1),
                       contradicting_windows=len(c), wrong_h=round(e.wrong.mean(), 4), unknown_h=round(e.unknown.mean(), 2),
                       falsified_windows_pct=round(100 * (e.falsified > 0).mean(), 2)))
    t1 = pd.DataFrame(t1)
    t1.to_csv(out / "e5_table1.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        say("\n   Table I rows from the final run (random outages):")
        say(t1.to_string(index=False))

    # ---------------------------------------------------------------- set-up for C and D
    S = setup(a_path, b_path, selection_csv, rng)
    sel = S["sel"]
    kfw = {}
    cnt = []
    for g in S["classes"]:
        kfp, rad_rt, rad_kn, n_rt, n_kn = kf_halves(S["tr_by"][g], rng)
        kfw[g] = (kfp, rad_rt, rad_kn)
        cnt.append(dict(scope=g, n_realtime=n_rt, n_known_min=min(n_kn.values()), n_known_max=max(n_kn.values()),
                        **{f"radius_rt_q{q:g}": round(rad_rt[q], 3) for q in QS}))
    kfpB, rad_rtB, rad_knB, n_rtB, n_knB = kf_halves([S["xb"][:S["cut"]]], rng)
    cnt.append(dict(scope="Mine B", n_realtime=n_rtB, n_known_min=min(n_knB.values()), n_known_max=max(n_knB.values()),
                    **{f"radius_rt_q{q:g}": round(rad_rtB[q], 3) for q in QS}))
    pd.DataFrame(cnt).to_csv(out / "e5_kfw_calibration.csv", index=False)

    # ---------------------------------------------------------------- C. real-time KF-W
    say(f"\nC. Window-level Kalman evidence without the outage length (H = {H} h) ({time.time() - t0:.0f} s)")
    say("   calibration outages and real-time radius at q=0.9: " + "; ".join(
        f"{c['scope']}: n={c['n_realtime']:,}, c={c['radius_rt_q0.9']}" for c in cnt))
    jobs = []
    for k_, s_ in S["seg_test"].items():
        g = S["gname"](k_)
        jobs.append(dict(key=k_, x=s_["pm25_value"].to_numpy(float), cluster=k_.split("#")[0],
                         scope="Mine A test [classQ90]", thr=S["thr"][g], kfp=kfw[g][0], rad_rt=kfw[g][1],
                         rad_kn=kfw[g][2], tol=S["dA"][g][r4.TOL_Q][0]))
    for c0 in range(S["cut"], len(S["xb"]), 720):
        jobs.append(dict(key="MineB", x=S["xb"], cluster="B", block_h=168, scope="Mine B last 30%", thr=S["thr_b"],
                         kfp=kfpB, rad_rt=rad_rtB, rad_kn=rad_knB, tol=S["dB"][r4.TOL_Q][0],
                         t_rng=(c0, min(c0 + 720, len(S["xb"])), len(S["xb"]))))
    res = None
    if n_jobs > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                res = list(ex.map(kfw_worker, jobs, chunksize=1))
        except Exception as e:
            say(f"   parallel run failed ({type(e).__name__}: {e}); running serially")
    if res is None:
        res = [kfw_worker(j) for j in jobs]
    kw = pd.concat([r for r in res if len(r)], ignore_index=True)
    kw.to_csv(out / "r5_kfw_windows.csv.gz", index=False)
    rows = []
    for (sc, var, q), d in kw.groupby(["scope", "variant", "q"]):
        x_, n_ = int(d.window_wrong.sum()), len(d)
        lo, hi = r4.clopper_pearson(x_, n_)
        rows.append(dict(scope=sc, variant=var, q=q, windows=n_, wrong_windows=x_,
                         window_error_pct=round(100 * x_ / n_, 3), binom_upper_pct_indep_approx=round(100 * hi, 3),
                         traj_coverage_pct=round(100 * d.traj_covered.mean(), 2),
                         coverage_pct=round(100 * d.shown_h.sum() / d.hours.sum(), 1), budget_pct=round(100 * (1 - q), 1)))
    kt = pd.DataFrame(rows)
    kt.to_csv(out / "e5_kfw.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        say(kt.to_string(index=False))

    # ---------------------------------------------------------------- D. recorded outages (test periods)
    say(f"\nD. Recorded outages, test periods only ({time.time() - t0:.0f} s)")
    RG = []
    for g in S["classes"]:
        ser = {k_: (s_["pm25_value"].to_numpy(float), e2b.ext_arrays(s_, S["med"], S["cal"], k_.split("#")[0]))
               for k_, s_ in S["seg_test"].items() if S["gname"](k_) == g}
        RG.append(recorded_gaps(ser, S["thr"][g], S["dA"][g], sel["classQ90"], S["kfA"][g], 0.9, "Mine A"))
    RG.append(recorded_gaps({"B": (S["xb"][S["cut"]:], None)}, S["thr_b"], S["dB"], sel["MineB"], S["kfB"], 0.8,
                            "Mine B"))
    RG = pd.concat([r for r in RG if len(r)], ignore_index=True)
    rg = RG.groupby(["scope", "gap_class", "policy"], sort=False).sum(numeric_only=True).reset_index()
    rg.to_csv(out / "e5_recorded_gaps.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        say(rg.to_string(index=False))

    # ---------------------------------------------------------------- E. manifest
    settings = dict(H=H, qs=QS, tol_q=r4.TOL_Q, kfcp={"A": 0.9, "B": 0.8}, k=K, warm=WARM, post=POST, stride=STRIDE,
                    lengths=list(LENGTHS), seed=r4.SEED, boot=boot,
                    selection={k_: dict(v) for k_, v in sel.items()})
    (out / "r5_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
    m = manifest(out, {"mine_a": a_path, "mine_b": b_path, "selection": selection_csv}, settings)
    say(f"\nManifest: {len(m['code'])} code files, {len(m['outputs'])} outputs hashed -> {out / 'manifest.json'}")
    say(f"Checks: {'ALL PASS' if ok else 'FAILED (see checks/e5_checks.csv)'}")
    say(f"Done in {time.time() - t0:.0f} s. Outputs in {out}")
    (out / "r5_summary.txt").write_text("\n".join(log_lines), encoding="utf-8")
