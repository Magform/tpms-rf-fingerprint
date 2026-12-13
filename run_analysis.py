#!/usr/bin/env python3
"""
Redo the whole analysis from the raw Pi mirror in one go.

  python3 run_analysis.py                    # results/tpms_data -> results/analysis
  python3 run_analysis.py --mine <id1>,<id2>   # mark known sensor IDs

Layout (raw data is never written to):
  results/tpms_data/          rsync mirror of the Pi's ~/tpms_data
  results/analysis/
      sessions.md / .csv      one row per session: real time, duration, power,
                              calibration, bursts, sensors, own car seen?
      <session>/features.csv  per-session features
      <session>/rf_dna.png    per-session plot
      <session>/analyze.txt   per-session separability report
      all/                    the same over every session combined
      cross_session.txt       sensors heard in more than one session

Copy new data from the Pi with:
  rsync -av <user>@<pi>:~/tpms_data/ results/tpms_data/
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import rf_dna  # noqa: E402

THROTTLE_BITS = {0x1: "under-voltage NOW", 0x2: "freq capped", 0x4: "throttled",
                 0x8: "soft temp limit", 0x10000: "under-voltage occurred",
                 0x20000: "freq cap occurred", 0x40000: "throttling occurred",
                 0x80000: "soft temp limit occurred"}


def fmt_t(t):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else "?"


def pi_log(sdir):
    """Rows of pi_log.csv (robust to a last line cut by power loss)."""
    p = os.path.join(sdir, "pi_log.csv")
    rows = []
    if os.path.exists(p):
        for r in csv.DictReader(open(p, errors="replace")):
            try:
                rows.append((float(r["unix_time"]), r.get("cpu_temp_c") or "",
                             (r.get("throttled") or "").strip()))
            except (TypeError, ValueError):
                pass
    return rows


def clock_story(rows):
    """Detect clock jumps (unsynced boot, later NTP sync) and estimate the
    real start time assuming the 60 s logging cadence."""
    if not rows:
        return None, None, []
    t = [r[0] for r in rows]
    jumps = [(i, t[i] - t[i - 1]) for i in range(1, len(t))
             if abs(t[i] - t[i - 1] - 60) > 90]
    real = list(t)
    for i in range(len(t) - 2, -1, -1):          # walk back from the last row
        gap = t[i + 1] - t[i]
        real[i] = real[i + 1] - (gap if abs(gap - 60) <= 90 else 60)
    return real[0], real[-1], jumps


def throttle_text(rows):
    flags = 0
    for _, _, th in rows:
        try:
            flags |= int(th, 16)
        except ValueError:
            pass
    return ", ".join(v for k, v in THROTTLE_BITS.items() if flags & k) or "ok"


def session_info(sdir, mine):
    m = json.load(open(os.path.join(sdir, "session.json")))
    rows = pi_log(sdir)
    real_start, real_end, jumps = clock_story(rows)
    cal = rf_dna.load_cal(sdir)
    cal_entries = []
    p = os.path.join(sdir, "rx_cal.json")
    if os.path.exists(p):
        cal_entries = rf_dna.load_json(p).get("entries", [])
    temps = [e["rx_temp_c"] for e in cal_entries if e.get("rx_temp_c") is not None]
    files = glob.glob(os.path.join(sdir, "seg_*", "*.cs16"))
    sensors, n_pkg = defaultdict(int), 0
    for seg in sorted(glob.glob(os.path.join(sdir, "seg_*"))):
        for pkg in rf_dna._packages(seg):
            n_pkg += 1
            rec = rf_dna.pick_record(pkg["recs"])
            if rec:
                sensors[rf_dna.alias(f"{rec.get('model', '?')}:{rec['id']}")] += 1
    own = sorted(k for k in sensors if k.split(":")[-1].lower() in mine)
    return {
        "session": os.path.basename(sdir),
        "real_start": fmt_t(real_start), "real_end": fmt_t(real_end),
        "minutes": len(rows),
        "clock": ("synced" if m.get("clock_synced_at_start") and not jumps else
                  f"jump {jumps[-1][1]/3600:+.1f} h at min {jumps[-1][0]}" if jumps
                  else "unsynced (no jump seen)"),
        "clean_stop": "yes" if "stop_unix" in m else "no (power cut / killed)",
        "power": throttle_text(rows),
        "cal_n": len(cal_entries),
        "cal_ppm": (f"{min(e['ppm'] for e in cal_entries):+.3f}..{max(e['ppm'] for e in cal_entries):+.3f}"
                    if cal_entries else "-"),
        "b200_temp": f"{min(temps):.1f}..{max(temps):.1f} C" if temps else "-",
        "segments": len(glob.glob(os.path.join(sdir, "seg_*"))),
        "bursts": len(files), "packages": n_pkg,
        "sensors": len(sensors), "known_ids": ", ".join(own) or ("none" if mine else "-"),
        "_sensors": dict(sensors), "_cal": cal is not None,
    }


def run(cmd, out_txt=None):
    r = subprocess.run([sys.executable, os.path.join(REPO, "rf_dna.py")] + cmd,
                       capture_output=True, text=True)
    text = r.stdout + r.stderr
    if out_txt:
        open(out_txt, "w").write(text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.relpath(os.path.join(REPO, "results", "tpms_data")))
    ap.add_argument("--out", default=os.path.relpath(os.path.join(REPO, "results", "analysis")))
    ap.add_argument("--mine", default="",
                    help="sensor IDs you know (e.g. a friend's car), comma-separated")
    a = ap.parse_args()
    mine = {x.strip().lower() for x in a.mine.split(",") if x.strip()}
    os.makedirs(a.out, exist_ok=True)

    sessions = sorted(glob.glob(os.path.join(a.data, "session_*")))
    infos = []
    for s in sessions:
        info = session_info(s, mine)
        infos.append(info)
        print(f"{info['session']}: {info['minutes']} min, {info['bursts']} bursts, "
              f"{info['sensors']} sensors, power {info['power']}")

    # ---- per-session + combined features / analysis
    combined, fields = [], []
    for s, info in zip(sessions, infos):
        if info["bursts"] == 0:
            continue
        od = os.path.join(a.out, info["session"])
        os.makedirs(od, exist_ok=True)
        fcsv = os.path.join(od, "features.csv")
        run(["features", s, "-o", fcsv], os.path.join(od, "features.txt"))
        txt = run(["analyze", fcsv], os.path.join(od, "analyze.txt"))
        info["separability"] = next((l.split(":", 1)[1].strip() for l in txt.splitlines()
                                     if l.startswith("separability")), "n/a")
        for r in csv.DictReader(open(fcsv)):
            r["file"] = f"{info['session']}/{r['file']}"
            combined.append(r)
            fields += [k for k in r if k not in fields]
    if combined:
        od = os.path.join(a.out, "all")
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, "features.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(combined)
        txt = run(["analyze", os.path.join(od, "features.csv")],
                  os.path.join(od, "analyze.txt"))
        print("\nALL SESSIONS: " + next((l for l in txt.splitlines()
                                         if l.startswith("separability")), "n/a"))

    # ---- cross-session sensors (the 'recognise it later' test)
    seen = defaultdict(list)
    for info in infos:
        for k, n in info["_sensors"].items():
            seen[k].append(f"{info['session']}({n})")
    multi = {k: v for k, v in seen.items() if len(v) > 1}
    with open(os.path.join(a.out, "cross_session.txt"), "w") as f:
        f.write("Sensors heard in more than one session (needed to test whether "
                "a fingerprint is recognised later):\n")
        for k, v in sorted(multi.items()):
            f.write(f"  {k}: {', '.join(v)}\n")
        if not multi:
            f.write("  none yet\n")
    print(f"cross-session sensors: {len(multi)}")

    # ---- index
    cols = ["session", "real_start", "real_end", "minutes", "clock", "clean_stop",
            "power", "cal_n", "cal_ppm", "b200_temp", "segments", "bursts",
            "packages", "sensors", "known_ids", "separability"]
    with open(os.path.join(a.out, "sessions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for i in infos:
            w.writerow({c: i.get(c, "") for c in cols})
    with open(os.path.join(a.out, "sessions.md"), "w") as f:
        f.write("# Capture sessions\n\nFolder names come from the Pi clock at "
                "boot, which is wrong when it boots unsynced; `real_start` is "
                "corrected from the clock jump in pi_log.csv.\n\n")
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for i in infos:
            f.write("| " + " | ".join(str(i.get(c, "")) for c in cols) + " |\n")
    print(f"\nindex -> {os.path.join(a.out, 'sessions.md')}")


if __name__ == "__main__":
    main()
