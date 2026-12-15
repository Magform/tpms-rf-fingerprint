#!/usr/bin/env python3
"""
TPMS capture with rtl_433 and a USRP B200 from a laptop. The capture service in
pi/ uses the same rtl_433 command line, and rf_dna.py the same list of decoders.

It only receives what the sensors broadcast. TPMS IDs heard at known places and
times can be personal data.

  python3 car_rf.py scan                 # 433.92 MHz, saves raw bursts and decodes
  python3 car_rf.py scan --band us       # 315 MHz

Keep --rate at 4000k or less over USB 2.0 (the default 1024k is enough for TPMS)
and connect the antenna to RX2. Cars in the US, Japan and Korea use 315 MHz,
most others 433.92 MHz. Hopping between the two bands (--band both) misses
frames.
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

# Every TPMS decoder of rtl_433 25.12 except 123 (Jansite), which has no
# integrity check and decoded Hyundai-VDO bursts into wrong IDs and temperatures.
# 248 (Nissan) is disabled by default in rtl_433 and enabled here.
# The list comes from  rtl_433 -R 2>&1 | grep -i tpms
TPMS_PROTOCOLS = [59, 60, 82, 88, 89, 90, 95, 110, 140, 156, 168, 180,
                  186, 201, 203, 208, 212, 225, 226, 241, 248, 252, 257, 275]


def protocol_flags(enable_all):
    if enable_all:
        return ["-G", "4"]            # every decoder (deprecated option)
    flags = []
    for n in TPMS_PROTOCOLS:
        flags += ["-R", str(n)]
    return flags


def freqs(band):
    return {"us": [F_US], "eu": [F_EU], "both": [F_US, F_EU]}[band]


def base_cmd(args, outdir):
    """rtl_433 command line for the B200."""
    cmd = ["rtl_433", "-d", DEV, "-g", str(args.gain), "-s", args.rate]
    cmd += ["-t", f"antenna={args.antenna}"]
    for f in freqs(args.band):
        cmd += ["-f", f]
    if len(freqs(args.band)) > 1:
        cmd += ["-H", str(args.hop)]
    cmd += protocol_flags(getattr(args, "all", False))
    # magnitude estimator and automatic level, more sensitive to weak FSK bursts
    cmd += ["-Y", "autolevel", "-Y", "magest"]
    # time, protocol and signal level on every line
    cmd += ["-M", "time:unix:usec", "-M", "level", "-M", "protocol"]
    return cmd


def cmd_scan(args):
    outdir = os.path.abspath(args.outdir or f"capture_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(outdir, exist_ok=True)
    cmd = base_cmd(args, outdir)
    cmd += ["-S", args.save]                 # raw I/Q of the bursts to keep
    cmd += ["-F", "kv"]                      # text output on the screen
    cmd += ["-F", "json:decodes.json"]
    print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
    if args.dry_run:
        return 0
    print(f"raw bursts and decodes.json go to {outdir}/, Ctrl+C to stop", file=sys.stderr)
    os.chdir(outdir)                         # rtl_433 writes its files here
    try:
        return subprocess.call(cmd)
    except FileNotFoundError:
        sys.exit("rtl_433 not found")
    except KeyboardInterrupt:
        return 0


def main():
    ap = argparse.ArgumentParser(
        description="TPMS capture with rtl_433 and a B200",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the rtl_433 command without running it")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def radio_opts(p, band_default="eu"):
        p.add_argument("--band", choices=["us", "eu", "both"], default=band_default)
        p.add_argument("--rate", default="1024k", help="sample rate (<=4000k on USB2)")
        p.add_argument("--gain", type=float, default=40, help="RX gain 0-76 dB")
        p.add_argument("--antenna", default="RX2")
        p.add_argument("--hop", type=int, default=8, help="band hop interval [s]")
        p.add_argument("--all", action="store_true",
                       help="enable every rtl_433 decoder, not only TPMS")

    p = sub.add_parser("scan", help="decode live and save the raw bursts")
    radio_opts(p)
    p.add_argument("-o", "--outdir", help="folder for the raw bursts and decodes.json")
    p.add_argument("--save", choices=["known", "all", "unknown", "none"],
                   default="known",
                   help="raw bursts to keep, known (decoded TPMS, the default) or all")
    p.set_defaults(func=cmd_scan)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
