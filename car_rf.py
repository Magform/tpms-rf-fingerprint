#!/usr/bin/env python3
"""
Receive-only TPMS pipeline for YOUR OWN car, built on rtl_433 + the B200.

Legal/ethical: this only RECEIVES what a vehicle already broadcasts. Use it on a
car you own or are authorised to test. Using it to locate someone else's vehicle
or a person is illegal surveillance - don't.

Workflow
  1) discover (day of access): drive the car while this runs; collect sensor IDs.
       python car_rf.py scan              # EU 433.92 MHz by default
  2) later, offline: re-decode anything saved as raw bursts.
       python car_rf.py decode gXXX.cu8
  3) once you know your IDs: alert when one of them is heard again (your car).
       python car_rf.py watch --ids 1a2b3c4d,5e6f7080

Subcommands
  scan     live decode; saves each detected burst as raw I/Q (-S all) and logs JSON
  record   dump a continuous raw I/Q stream for one band (belt-and-suspenders backup)
  decode   run rtl_433 over a recorded file (no radio needed)
  watch    live decode, but only surface hits whose ID is in --ids (your car)

Notes
  * B200 over USB 2.0: keep --rate <= 4e6. Default 1024k suits TPMS.
  * Antenna on RX2. Whip/telescopic tuned near 433 or 315 MHz is plenty.
  * Band: US/Japan/Korea cars = 315 MHz, EU/most others = 433.92 MHz.
    If you know your market, pick one (--band us|eu) and camp on it - you catch
    more than hopping. Use --band both only if unsure.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

DEV = "driver=uhd"
F_US = "315M"
F_EU = "433.92M"

# Every TPMS decoder in rtl_433 25.12 except 123 (Jansite): it has no
# integrity check and produced garbage decodes (bit-shifted IDs, -17/88 C) on
# Hyundai-VDO bursts. 248 (Nissan, disabled by default) is kept.
# Refresh with:  rtl_433 -R 2>&1 | grep -i tpms
TPMS_PROTOCOLS = [59, 60, 82, 88, 89, 90, 95, 110, 140, 156, 168, 180,
                  186, 201, 203, 208, 212, 225, 226, 241, 248, 252, 257, 275]


def protocol_flags(enable_all):
    if enable_all:
        return ["-G", "4"]            # every decoder (deprecated but works)
    flags = []
    for n in TPMS_PROTOCOLS:
        flags += ["-R", str(n)]
    return flags


def freqs(band):
    return {"us": [F_US], "eu": [F_EU], "both": [F_US, F_EU]}[band]


def base_cmd(args, outdir):
    """Common rtl_433 invocation for the B200."""
    cmd = ["rtl_433", "-d", DEV, "-g", str(args.gain), "-s", args.rate]
    cmd += ["-t", f"antenna={args.antenna}"]
    for f in freqs(args.band):
        cmd += ["-f", f]
    if len(freqs(args.band)) > 1:
        cmd += ["-H", str(args.hop)]
    cmd += protocol_flags(getattr(args, "all", False))
    # magnitude estimator + auto level: better weak-FSK (TPMS) sensitivity
    cmd += ["-Y", "autolevel", "-Y", "magest"]
    # timestamp + protocol name + signal level on every line
    cmd += ["-M", "time:unix:usec", "-M", "level", "-M", "protocol"]
    return cmd


def run(cmd, dry):
    print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
    if dry:
        return 0
    try:
        return subprocess.call(cmd)
    except FileNotFoundError:
        sys.exit("rtl_433 not found. Install it: sudo pacman -S rtl_433")
    except KeyboardInterrupt:
        return 0


def cmd_scan(args):
    outdir = os.path.abspath(args.outdir or f"capture_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(outdir, exist_ok=True)
    cmd = base_cmd(args, outdir)
    cmd += ["-S", args.save]                 # save raw I/Q of bursts (default: decoded TPMS only)
    cmd += ["-F", "kv"]                      # human-readable to screen
    cmd += ["-F", "json:decodes.json"]       # written inside outdir (we chdir there)
    print(f"Saving raw bursts + decodes.json into: {outdir}/", file=sys.stderr)
    print("DRIVE THE CAR so the TPMS sensors wake up. Ctrl+C to stop.\n",
          file=sys.stderr)
    # rtl_433 writes g###_*.cu8 and decodes.json into the current dir (outdir)
    os.chdir(outdir)
    return run(cmd, args.dry_run)


def cmd_record(args):
    out = args.output or f"iq_{args.band}_{time.strftime('%H%M%S')}.cu8"
    if len(freqs(args.band)) > 1:
        sys.exit("record is single-band; pass --band us or --band eu")
    cmd = base_cmd(args, None)
    cmd += ["-W", out]                       # dump full stream (large!)
    cmd += ["-F", "kv"]
    mb = float(args.rate.rstrip("k")) * 2 / 1000 if args.rate.endswith("k") else 0
    print(f"Continuous raw dump -> {out}  (~{mb:.1f} MB/s). Ctrl+C to stop.",
          file=sys.stderr)
    return run(cmd, args.dry_run)


def cmd_decode(args):
    cmd = ["rtl_433", "-r", args.file]
    if args.rate_in:
        cmd += ["-s", args.rate_in]
    cmd += ["-Y", "autolevel", "-Y", "magest"]
    if args.analyze:
        cmd += ["-A"]                         # pulse analyzer for unknown signals
    else:
        cmd += protocol_flags(args.all)       # TPMS set, or everything with --all
    cmd += ["-M", "level", "-M", "protocol", "-F", "kv"]
    return run(cmd, args.dry_run)


def cmd_watch(args):
    ids = {x.strip().lower() for x in args.ids.split(",") if x.strip()}
    if not ids:
        sys.exit("give --ids with one or more sensor IDs, comma-separated")
    cmd = base_cmd(args, None)
    cmd += ["-F", "json"]                     # stream JSON to us; we filter
    print(f"Watching for IDs: {', '.join(sorted(ids))}. Ctrl+C to stop.",
          file=sys.stderr)
    if args.dry_run:
        return run(cmd, True)
    import json
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    try:
        for line in p.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            rid = str(rec.get("id", "")).lower()
            # ids may be printed as decimal or hex; compare both ways
            hitt = rid in ids or format(int(rid), "x") in ids if rid.isdigit() \
                else rid in ids
            if hitt:
                t = rec.get("time", "")
                model = rec.get("model", "?")
                print(f"\a[MATCH] {t}  id={rid}  {model}  "
                      f"{rec.get('pressure_kPa','')}kPa {rec.get('temperature_C','')}C")
    except KeyboardInterrupt:
        pass
    finally:
        p.terminate()
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="Receive-only car TPMS pipeline (B200 + rtl_433)",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the rtl_433 command without running it")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def radio_opts(p, band_default="eu"):   # hopping (both) is deaf half the time
        p.add_argument("--band", choices=["us", "eu", "both"], default=band_default)
        p.add_argument("--rate", default="1024k", help="sample rate (<=4000k on USB2)")
        p.add_argument("--gain", type=float, default=40, help="RX gain 0-76 dB")
        p.add_argument("--antenna", default="RX2")
        p.add_argument("--hop", type=int, default=8, help="band hop interval [s]")
        p.add_argument("--all", action="store_true",
                       help="enable EVERY decoder, not just TPMS (odd/unknown cars)")

    p = sub.add_parser("scan", help="live discovery: log IDs + save raw bursts")
    radio_opts(p)
    p.add_argument("-o", "--outdir", help="folder for raw bursts + json log")
    p.add_argument("--save", choices=["known", "all", "unknown", "none"],
                   default="known",
                   help="which raw bursts to keep: known=decoded TPMS only "
                        "(default, clean + ideal for RF-DNA); all=everything")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("record", help="dump continuous raw I/Q for one band")
    radio_opts(p, band_default="eu")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("decode", help="re-decode a recorded file (no radio)")
    p.add_argument("file")
    p.add_argument("--rate-in", help="sample rate of the file if not in its name")
    p.add_argument("--all", action="store_true", help="enable every decoder")
    p.add_argument("--analyze", action="store_true",
                   help="pulse analyzer for unknown/odd signals")
    p.set_defaults(func=cmd_decode)

    p = sub.add_parser("watch", help="alert when a known ID (your car) is heard")
    radio_opts(p)
    p.add_argument("--ids", required=True, help="comma-separated sensor IDs")
    p.set_defaults(func=cmd_watch)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
