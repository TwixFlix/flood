#!/usr/bin/env python3
"""
storm.py - build a made-up rain event (typhoon, thunderstorm, plum rain ...)
as a rain file for flood_sim.py.

Easiest: press Run on flood_sim.py and choose rain option 4 ("build a storm");
it asks these questions for you. Or run this script on its own:

    python storm.py                                   # asks questions
    python storm.py --type typhoon --total 800 --hours 48 --from S \
        --area 24.67,121.28,25.30,121.416 --start "2026-11-16 00:00" --out my_typhoon.csv

With --area it writes the lat/lon format (lat,lon,time,rain_mm), so the storm
can move across the map and reports show real clock times. Without an area it
writes one series (time_h,rain_mm) used everywhere.
"""
from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime, timedelta

# name: (description, default total mm, default hours, default move-across hours, default mountain %/1000 m)
TYPES = {
    "typhoon":      ("颱風 typhoon: outer rain band, then the heavy core, then a tail", 800, 48, 4, 50),
    "thunderstorm": ("午後雷陣雨 afternoon thunderstorm: short, very intense burst", 150, 4, 1, 20),
    "plumrain":     ("梅雨鋒面 plum-rain front: long, steady rain with a few pulses", 400, 24, 6, 30),
    "single":       ("單峰 single peak: rises and falls once", 350, 24, 3, 30),
    "uniform":      ("均勻 uniform: the same rain every hour", 200, 24, 0, 0),
}


def shape(kind, u):
    """Relative intensity at fraction u (0..1) of the storm's duration."""
    g = lambda c, w: math.exp(-((u - c) / w) ** 2)
    if kind == "typhoon":
        return 0.30 * g(0.25, 0.09) + 1.0 * g(0.55, 0.07) + 0.15 * g(0.78, 0.12) + 0.02
    if kind == "thunderstorm":
        return (u / 0.3) ** 2 * math.exp(2 * (1 - u / 0.3)) if u > 0 else 0.0
    if kind == "plumrain":
        return 0.45 + 0.35 * g(0.2, 0.08) + 0.6 * g(0.5, 0.08) + 0.4 * g(0.8, 0.08)
    if kind == "single":
        return max(0.0, 1 - abs(u - 0.45) / 0.55)
    return 1.0


def hourly(kind, total, hours):
    """mm in each hour, scaled so the sum is `total`."""
    n = max(1, int(round(hours)))
    w = [shape(kind, (h + 0.5) / n) for h in range(n)]
    s = sum(w) or 1.0
    return [total * x / s for x in w]


def write_storm(path, kind="typhoon", total=800.0, hours=48.0, start=None, area=None,
                move_from="S", move_hours=None, step=0.05):
    """Write the storm. Returns (peak mm/h, total range text)."""
    vals = hourly(kind, total, hours)
    peak = max(vals)
    if area is None:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_h", "rain_mm"])
            for h, mm in enumerate(vals):
                w.writerow([h, round(mm, 1)])
        return peak, f"{total:.0f} mm"
    s, wst, n, e = area
    start = start or datetime.now().replace(minute=0, second=0, microsecond=0)
    move_hours = TYPES[kind][3] if move_hours is None else move_hours
    pad = step / 2
    lats = [round(s - pad + i * step, 4) for i in range(int((n - s + 2 * pad) / step) + 2)]
    lons = [round(wst - pad + j * step, 4) for j in range(int((e - wst + 2 * pad) / step) + 2)]
    m = "X" if str(move_from or "none").lower() == "none" else str(move_from).upper()[0]
    nh = len(vals)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lat", "lon", "time", "rain_mm"])
        for la in lats:
            for lo in lons:
                # fraction of the way across the map in the direction of travel (0 = where it arrives first)
                fr = {"S": (la - lats[0]) / max(lats[-1] - lats[0], 1e-9),
                      "N": (lats[-1] - la) / max(lats[-1] - lats[0], 1e-9),
                      "W": (lo - lons[0]) / max(lons[-1] - lons[0], 1e-9),
                      "E": (lons[-1] - lo) / max(lons[-1] - lons[0], 1e-9)}.get(m, 0.0)
                lag = fr * move_hours
                for h in range(nh + int(math.ceil(move_hours))):
                    # linear interpolation of the hourly profile, shifted by the lag
                    x = h - lag
                    i = int(math.floor(x))
                    a = vals[i] if 0 <= i < nh else 0.0
                    b = vals[i + 1] if 0 <= i + 1 < nh else 0.0
                    mm = a + (b - a) * (x - i)
                    stamp = start + timedelta(hours=h + 1)      # value = rain in the hour BEFORE the stamp
                    w.writerow([la, lo, stamp.strftime("%Y-%m-%dT%H:%M"), round(max(mm, 0.0), 1)])
    return peak, f"{total:.0f} mm at every point (plus the mountain extra)"


def ask_storm(ask, area=None, default_name=None):
    """Interactive questions. `ask(prompt, default, choices)` reads an answer.
    Returns (path, oro_percent)."""
    names = list(TYPES)
    print("\n  Storm type:")
    for i, k in enumerate(names, 1):
        print(f"    {i}) {TYPES[k][0]}")
    kind = names[int(ask("  choose", "1", [str(i) for i in range(1, len(names) + 1)])) - 1]
    _, tot0, hrs0, mv0, oro0 = TYPES[kind]
    total = float(ask("  total rain (mm) on low ground", str(tot0)))
    hours = float(ask("  how many hours", str(hrs0)))
    vals = hourly(kind, total, hours)
    print(f"    -> peak {max(vals):.0f} mm/h"
          + ("  (very extreme: Taiwan's records are about 150–200 mm/h)" if max(vals) > 200 else ""))
    start, move_from, move_h = None, "none", 0
    if area is not None:
        now = datetime.now().replace(minute=0, second=0, microsecond=0)
        txt = ask("  start time YYYY-MM-DD HH:MM", now.strftime("%Y-%m-%d %H:%M"))
        try:
            start = datetime.strptime(txt.strip(), "%Y-%m-%d %H:%M")
        except ValueError:
            print("    (could not read that time; using now)")
            start = now
        if kind != "uniform":
            move_from = ask("  storm comes from N / S / E / W, or none (rains everywhere at once)",
                            "S", ["N", "S", "E", "W", "n", "s", "e", "w", "none"])
            if move_from.lower() != "none":
                move_h = float(ask("  hours to cross the map", str(mv0)))
    oro = float(ask("  extra rain on mountains, % per 1000 m of height (0 = none)", str(oro0)))
    path = ask("  save the rain file as", default_name or f"rain_{kind}_{total:.0f}mm.csv")
    write_storm(path, kind, total, hours, start, area, move_from, move_h)
    print(f"    saved {path}")
    return path, oro


def main():
    p = argparse.ArgumentParser(description="Make a made-up storm rain file for flood_sim.py")
    p.add_argument("--type", choices=list(TYPES))
    p.add_argument("--total", type=float, help="mm on low ground")
    p.add_argument("--hours", type=float)
    p.add_argument("--start", help="'YYYY-MM-DD HH:MM' (lat/lon file only; default now)")
    p.add_argument("--area", help="south,west,north,east -> lat/lon file; omit for one series")
    p.add_argument("--from", dest="move_from", default="S", help="N/S/E/W/none: where the storm comes from")
    p.add_argument("--cross-hours", type=float, help="hours for the storm to cross the map")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.type is None:  # interactive
        def ask(prompt, default=None, choices=None):
            while True:
                v = input(f"{prompt} [{default}]: ").strip() or str(default)
                if not choices or v in choices:
                    return v
                print(f"  please type one of: {', '.join(choices)}")
        area = input("area south,west,north,east (Enter = one series for everywhere): ").strip() or None
        area = tuple(float(v) for v in area.split(",")) if area else None
        path, oro = ask_storm(ask, area)
        print(f"Use it with:  python flood_sim.py --dem <your elevation> --rain {path} --oro {oro:g}")
        return
    kind = a.type
    _, tot0, hrs0, _, oro0 = TYPES[kind]
    total, hours = a.total or tot0, a.hours or hrs0
    area = tuple(float(v) for v in a.area.split(",")) if a.area else None
    start = datetime.strptime(a.start, "%Y-%m-%d %H:%M") if a.start else None
    out = a.out or f"rain_{kind}_{total:.0f}mm.csv"
    peak, _ = write_storm(out, kind, total, hours, start, area, a.move_from, a.cross_hours)
    print(f"Saved {out}: {kind}, {total:g} mm over {hours:g} h, peak {peak:.0f} mm/h")
    print(f"Use it with:  python flood_sim.py --dem <your elevation> --rain {out} --oro {oro0}")


if __name__ == "__main__":
    main()
