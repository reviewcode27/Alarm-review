#!/usr/bin/env python3
"""Revision 1 - Round 0: data-handling audit (reviewer point 2d).

Checks three things the current loader (dq_experiments.load) does not control:
  1. QC-excluded rows: load() reads every row, including rows flagged exclude_from_modeling = 1.
  2. Hourly completeness: load() treats an hour with ONE one-minute reading as a valid hour.
  3. Sensor concurrency: how many sampling points of the same location report in the same hour
     (decides whether a correlated-outage scenario is possible on Mine A).
plus a Mine B gap / co-missingness profile.

Variant A reproduces load() exactly (same resampling, same 24 h segment break, same >= 100 valid
PM2.5 hours rule), so its segment / hour / gap counts should match the paper (109 segments,
99,300 hourly positions). If they do not, stop and tell me before anything else is run.

Usage (from the repository root, Windows paths are fine):
    python experiments/r1_data_audit.py MINE_A_CSV_GZ MINE_B_CSV_GZ OUT_DIR

Reads only; writes CSV files and r1_audit_summary.txt into OUT_DIR.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_VALID_PM25_H = 100      # same as dq_experiments.load
SEGMENT_BREAK_H = 24        # same as dq_experiments.load
STALE_H = 6                 # gaps longer than this are the "outages" of the paper
COMPLETENESS = (1, 15, 30, 45)   # minimum one-minute readings per hour (1 = current behaviour)

lines = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]


# ----------------------------------------------------------------------------- Mine A
def read_mine_a(path):
    want = {"entity_id", "location_id", "recording_time", "pm25_value", "pm10_value", "tsp_value",
            "exclude_from_modeling", "exclusion_reason"}
    a = pd.read_csv(path, usecols=lambda c: c in want, parse_dates=["recording_time"], low_memory=False)
    if "exclude_from_modeling" not in a.columns:
        a["exclude_from_modeling"] = 0
    a["exclude_from_modeling"] = a["exclude_from_modeling"].fillna(0).astype(int)
    if "location_id" not in a.columns:
        a["location_id"] = a["entity_id"].astype(str).str.split("_").str[0]
    return a


def hourly(a, drop_excluded, min_count):
    """Per-entity hourly means; an hour is valid only if it has >= min_count readings of that pollutant."""
    if drop_excluded:
        a = a[a["exclude_from_modeling"] == 0]
    out = {}
    for ent, g in a.groupby("entity_id"):
        r = g.set_index("recording_time")[["pm25_value", "pm10_value"]].resample("1h")
        m, c = r.mean(), r.count()
        for col in ("pm25_value", "pm10_value"):
            m.loc[c[col] < min_count, col] = np.nan
        m["n25"] = c["pm25_value"]
        out[ent] = m
    return out


def segments(hourly_by_ent):
    """Exactly the segmentation of dq_experiments.load."""
    seg = {}
    for ent, h in hourly_by_ent.items():
        has = h["pm25_value"].notna() | h["pm10_value"].notna()
        idx = np.where(has.to_numpy())[0]
        if len(idx) == 0:
            continue
        cuts = np.where(np.diff(idx) > SEGMENT_BREAK_H)[0]
        starts, ends = np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]
        for j, (s0, e0) in enumerate(zip(starts, ends)):
            s = h.iloc[s0:e0 + 1]
            if s["pm25_value"].notna().sum() >= MIN_VALID_PM25_H:
                seg[f"{ent}#{j}"] = s
    return seg


def seg_summary(seg, label):
    pos = valid = gaps = gaps6 = 0
    lens = []
    for s in seg.values():
        x = s["pm25_value"].to_numpy(float)
        pos += len(x)
        valid += int((~np.isnan(x)).sum())
        a0, b0 = runs(np.isnan(x))
        for a_, b_ in zip(a0, b0):
            if a_ > 0 and b_ < len(x):          # interior gaps only (as Experiment K)
                gaps += 1
                lens.append(int(b_ - a_))
                gaps6 += int(b_ - a_ > STALE_H)
    lens = np.array(lens) if lens else np.array([0])
    return dict(variant=label, segments=len(seg), entities=len({k.split("#")[0] for k in seg}),
                hourly_positions=pos, valid_pm25_hours=valid, interior_gaps=gaps, gaps_over_6h=gaps6,
                gap_len_median=float(np.median(lens)), gap_len_p90=float(np.percentile(lens, 90)))


def mine_a(path, out):
    say("=" * 70)
    say("MINE A")
    say("=" * 70)
    a = read_mine_a(path)
    say(f"rows: {len(a):,}   entities: {a.entity_id.nunique()}   locations: {a.location_id.nunique()}")
    say(f"time range: {a.recording_time.min()} -> {a.recording_time.max()}")

    # 1. QC exclusions
    ex = a["exclude_from_modeling"] == 1
    say(f"\n[1] rows with exclude_from_modeling = 1: {int(ex.sum()):,} ({100 * ex.mean():.2f}%)")
    if "exclusion_reason" in a.columns and ex.any():
        rc = a.loc[ex, "exclusion_reason"].fillna("<blank>").value_counts()
        rc.rename("rows").to_csv(out / "mineA_exclusion_reasons.csv")
        for k, v in rc.head(10).items():
            say(f"      {k}: {v:,}")
    ex_valid25 = int((ex & a.pm25_value.notna()).sum())
    say(f"    of which carry a PM2.5 value used by load(): {ex_valid25:,}")

    # physical-consistency checks
    both = a.pm25_value.notna() & a.pm10_value.notna() & (a.pm10_value > 0)
    ratio = (a.loc[both, "pm25_value"] / a.loc[both, "pm10_value"])
    say(f"\n    PM2.5/PM10 ratio: median {ratio.median():.3f}, p10 {ratio.quantile(.1):.3f}, p90 {ratio.quantile(.9):.3f}")
    say(f"    rows with PM2.5 > PM10: {int((a.pm25_value > a.pm10_value).sum()):,}")
    if "tsp_value" in a.columns:
        t = a.tsp_value.notna() & a.pm10_value.notna()
        say(f"    rows with TSP < PM10 (physically impossible if TSP is total dust): "
            f"{int((a.loc[t, 'tsp_value'] < a.loc[t, 'pm10_value']).sum()):,} of {int(t.sum()):,}")

    # 2. completeness: readings per valid hour (current behaviour)
    h_all = hourly(a, drop_excluded=False, min_count=1)
    n = pd.concat([h["n25"][h["n25"] > 0] for h in h_all.values()])
    say(f"\n[2] one-minute PM2.5 readings per valid hour (current loader): median {n.median():.0f}, "
        f"p10 {n.quantile(.1):.0f}, min {n.min()}")
    for c in (15, 30, 45):
        say(f"    valid hours with fewer than {c} readings: {int((n < c).sum()):,} ({100 * (n < c).mean():.1f}%)")
    n.value_counts().sort_index().rename("hours").to_csv(out / "mineA_readings_per_hour.csv")

    # variants
    rows = []
    for drop in (False, True):
        for c in COMPLETENESS:
            if not drop and c > 1:
                continue
            h = h_all if (not drop and c == 1) else hourly(a, drop, c)
            label = ("A  current loader (all rows, >=1 reading)" if not drop else
                     f"{'B' if c == 1 else 'C'}  QC-excluded rows dropped, >={c} readings/h")
            rows.append(seg_summary(segments(h), label))
    v = pd.DataFrame(rows)
    v.to_csv(out / "mineA_loader_variants.csv", index=False)
    say("\n    Effect on segments and gaps (variant A should match the paper: 109 segments, 99,300 positions):")
    say("    " + v.to_string(index=False).replace("\n", "\n    "))

    # 3. concurrency of sampling points within a location
    say("\n[3] sensor concurrency (current loader hours)")
    rec = []
    for ent, h in h_all.items():
        loc = a.loc[a.entity_id == ent, "location_id"].iloc[0]
        rec.append(pd.DataFrame({"hour": h.index[h.pm25_value.notna()], "entity": ent, "loc": loc}))
    r = pd.concat(rec)
    per = r.groupby(["loc", "hour"]).entity.nunique()
    conc = per.groupby(level=0).agg(hours="size", median_sensors="median", max_sensors="max",
                                     share_hours_ge2=lambda s: round(100 * (s >= 2).mean(), 1),
                                     share_hours_ge3=lambda s: round(100 * (s >= 3).mean(), 1))
    conc.to_csv(out / "mineA_concurrency_by_location.csv")
    say("    " + conc.to_string().replace("\n", "\n    "))
    say("    (share_hours_ge2 high -> a correlated-outage test across neighbouring sensors is possible)")


# ----------------------------------------------------------------------------- Mine B
def mine_b(path, out):
    say("\n" + "=" * 70)
    say("MINE B")
    say("=" * 70)
    b = pd.read_csv(path, parse_dates=["recording_time"], low_memory=False).sort_values("recording_time")
    x = b["pm25_ug_m3"].to_numpy(float)
    say(f"hours: {len(b):,}   range: {b.recording_time.min()} -> {b.recording_time.max()}")
    step = b.recording_time.diff().dropna()
    say(f"time step: median {step.median()}, irregular steps: {int((step != step.median()).sum())}")
    miss = np.isnan(x)
    say(f"missing PM2.5 hours: {int(miss.sum()):,} ({100 * miss.mean():.2f}%)")
    s, e = runs(miss)
    L = e - s
    bins = [(1, 1), (2, 3), (4, 6), (7, 12), (13, 24), (25, 10**9)]
    g = pd.DataFrame([dict(gap_h=f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}"),
                           runs=int(((L >= lo) & (L <= hi)).sum()), hours=int(L[(L >= lo) & (L <= hi)].sum()))
                      for lo, hi in bins])
    g.to_csv(out / "mineB_gap_lengths.csv", index=False)
    say("PM2.5 gap lengths:\n    " + g.to_string(index=False).replace("\n", "\n    "))

    for c in ("outage_event_id", "major_outage_event_id"):
        if c in b.columns:
            ids = b[c][b[c].fillna(0) != 0]
            say(f"{c}: {ids.nunique()} events, {len(ids):,} hours")

    # what else is recorded while PM2.5 is missing (common cause vs dust-only outage)
    others = [c for c in ("pm10_ug_m3", "so2_ug_m3", "no2_ug_m3", "o3_ug_m3", "co_mg_m3", "temperature_c",
                          "relative_humidity_pct", "wind_speed_m_s", "precipitation_mm") if c in b.columns]
    co = pd.DataFrame([dict(variable=c, available_while_pm25_missing_pct=round(100 * b.loc[miss, c].notna().mean(), 1))
                       for c in others])
    co.to_csv(out / "mineB_comissingness.csv", index=False)
    say("Share of PM2.5-missing hours in which each other variable is still recorded:\n    "
        + co.to_string(index=False).replace("\n", "\n    "))

    # hourly completeness proxy: values that are means of 4 rather than 5 integer readings
    v = b["pm25_ug_m3"].dropna()
    k5 = np.isclose((v * 5) % 1, 0) | np.isclose((v * 5) % 1, 1)
    k4 = (np.isclose((v * 4) % 1, 0) | np.isclose((v * 4) % 1, 1)) & ~k5
    say(f"PM2.5 values consistent with a mean of 5 integer readings: {100 * k5.mean():.1f}%; "
        f"only with a mean of 4: {100 * k4.mean():.1f}%; neither: {100 * (~k5 & ~k4).mean():.1f}%")
    say("    (a proxy for sub-hourly completeness; ask the data provider for the official rule)")


def run(a_path, b_path, out):
    """Entry point for Jupyter: run(MINE_A, MINE_B, OUT_FOLDER)."""
    lines.clear()
    a_path, b_path, out = Path(a_path), Path(b_path), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mine_a(a_path, out)
    mine_b(b_path, out)
    (out / "r1_audit_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDone. Upload the folder: {out.resolve()}")


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    run(*sys.argv[1:4])


if __name__ == "__main__":
    main()
