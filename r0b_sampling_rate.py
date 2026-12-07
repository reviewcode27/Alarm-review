#!/usr/bin/env python3
"""Revision 1 - Round 0b: native sampling rate per Mine A sensor and a rate-aware completeness rule.

Round 0 showed that most valid hours contain 1 reading (hourly loggers), some 12 (5-min loggers) and
some 60 (1-min loggers). A fixed "readings per hour" rule is therefore wrong. Here each sensor's
native interval is estimated, and an hour is valid only if it holds at least `frac` of the readings
that sensor should produce in one hour (hourly loggers: 1 reading is complete).

Jupyter:
    import r0b_sampling_rate as sr
    sr.run(MINE_A, OUT / "r0b_sampling")
Needs r1_data_audit.py in the same folder.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

import r1_data_audit as audit

FRACTIONS = (0.5, 0.75)


def native_intervals(a):
    """Per entity: median minutes between consecutive readings, and how stable that interval is."""
    rows = []
    for ent, g in a.groupby("entity_id"):
        t = g["recording_time"].sort_values()
        d = t.diff().dt.total_seconds().div(60).dropna()
        d = d[d > 0]
        if d.empty:
            continue
        med = float(d.median())
        native = min([1, 5, 10, 15, 30, 60], key=lambda v: abs(v - med))
        rows.append(dict(entity_id=ent, location_id=g["location_id"].iloc[0], readings=len(g),
                         first=t.iloc[0], last=t.iloc[-1], median_interval_min=round(med, 2),
                         native_interval_min=native,
                         share_steps_at_native_pct=round(100 * float((d.round() == native).mean()), 1),
                         share_steps_over_1h_pct=round(100 * float((d > 60).mean()), 2)))
    return pd.DataFrame(rows)


def hourly_rate_aware(a, native, frac):
    expected = {e: max(1, 60 // n) for e, n in native.items()}
    out = {}
    for ent, g in a.groupby("entity_id"):
        if ent not in expected:
            continue
        need = max(1, math.ceil(frac * expected[ent]))
        r = g.set_index("recording_time")[["pm25_value", "pm10_value"]].resample("1h")
        m, c = r.mean(), r.count()
        for col in ("pm25_value", "pm10_value"):
            m.loc[c[col] < need, col] = np.nan
        m["n25"] = c["pm25_value"]
        out[ent] = m
    return out


def run(a_path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a = audit.read_mine_a(a_path)

    ni = native_intervals(a)
    ni.to_csv(out / "mineA_native_interval_by_sensor.csv", index=False)
    print("Sensors by native logging interval (minutes):")
    print(ni.groupby("native_interval_min").agg(sensors=("entity_id", "size"), readings=("readings", "sum"),
                                                  median_share_at_native=("share_steps_at_native_pct", "median"))
          .to_string())
    mixed = ni[ni.share_steps_at_native_pct < 80]
    print(f"\nSensors whose interval is not stable (<80% of steps at the native interval): {len(mixed)}")
    if len(mixed):
        print(mixed[["entity_id", "median_interval_min", "native_interval_min", "share_steps_at_native_pct"]]
              .to_string(index=False))

    native = dict(zip(ni.entity_id, ni.native_interval_min))
    rows = [audit.seg_summary(audit.segments(audit.hourly(a, False, 1)), "A  current loader (>=1 reading)")]
    for f in FRACTIONS:
        rows.append(audit.seg_summary(audit.segments(hourly_rate_aware(a, native, f)),
                                      f"D  rate-aware, >= {int(100 * f)}% of expected readings"))
    v = pd.DataFrame(rows)
    v.to_csv(out / "mineA_rate_aware_variants.csv", index=False)
    print("\nSegments and gaps under rate-aware completeness:")
    print(v.to_string(index=False))
    print(f"\nDone. Upload the folder: {out.resolve()}")
