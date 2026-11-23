#!/usr/bin/env python3
"""
Headless TPMS capture service for a Raspberry Pi 5 + USRP B200.
Run by systemd (tpms-capture.service); configured by /etc/default/tpms-capture.

One session per boot:
  <DATA_DIR>/session_YYYYmmdd_HHMMSS/
      session.json     start/stop, clock sync state, config, rtl_433 version
      rx_cal.json      receiver ppm from LTE (lte_cal.py), start/periodic/stop
      pi_log.csv       Pi temperature + under-voltage/throttling every 60 s
      seg_001/         one rtl_433 run: g###_*.cs16 bursts + decodes.json
      seg_002/         (rtl_433 is paused for each recalibration, ~10 s)
  <DATA_DIR>/status.json   live status (cat it over SSH)

ACT LED: short blink every 2 s = recording; burst of flashes = TPMS decoded;
fast blinking = calibrating; solid on = error (no SDR / rtl_433 failing).
Stop cleanly with the Pi 5 power button (systemd stops this service, which
finishes the segment and runs a last calibration before power-off).
"""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import car_rf  # noqa: E402  (rtl_433 command line shared with the laptop tool)


def env(name, default):
    return os.environ.get(name, default)


CFG = {
    "data_dir": os.path.expanduser(env("TPMS_DATA_DIR", "~/tpms_data")),
    "rate": env("TPMS_RATE", "2048k"),
    "gain": float(env("TPMS_GAIN", "40")),
    "band": env("TPMS_BAND", "eu"),
    "antenna": env("TPMS_ANTENNA", "RX2"),
    "save": env("TPMS_SAVE", "known"),
    "cal_interval_min": float(env("TPMS_CAL_INTERVAL_MIN", "15")),
    "cal_on_stop": env("TPMS_CAL_ON_STOP", "1") == "1",
    "cal_bands": env("TPMS_CAL_BANDS", "20,3,1,7,8"),
    "cal_antenna": env("TPMS_CAL_ANTENNA", "RX2"),
    "cal_gain": env("TPMS_CAL_GAIN", "50"),
    "led": env("TPMS_LED", "ACT"),
}

stop = threading.Event()


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)   # -> journald


# ------------------------------------------------------------------ LED
class Led:
    """Drives the Pi's ACT LED (the service's ExecStartPre makes it writable)."""

    def __init__(self, name):
        self.path = None
        for n in (name, "ACT", "led0"):
            p = f"/sys/class/leds/{n}/brightness"
            if os.access(p, os.W_OK):
                self.path = p
                break
        self.mode = "idle"
        self.flash = 0
        threading.Thread(target=self._run, daemon=True).start()

    def _set(self, on):
        if self.path:
            try:
                with open(self.path, "w") as f:
                    f.write("1" if on else "0")
            except OSError:
                pass

    def _pulse(self, on_s, off_s):
        self._set(True)
        time.sleep(on_s)
        self._set(False)
        time.sleep(off_s)

    def _run(self):
        while True:
            if self.flash:
                self.flash -= 1
                self._pulse(0.06, 0.08)
            elif self.mode == "cal":
                self._pulse(0.1, 0.1)
            elif self.mode == "error":
                self._set(True)
                time.sleep(0.5)
            else:                                   # idle heartbeat
                self._pulse(0.05, 0.0)
                for _ in range(39):                 # 2 s, but react to flashes
                    if self.flash or self.mode != "idle":
                        break
                    time.sleep(0.05)


# ------------------------------------------------------------------ helpers
def sh(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout.strip()
    except Exception:
        return ""


def rtl_433_version():
    """rtl_433 -V prints to stderr, so sh() (stdout only) can't be used."""
    try:
        r = subprocess.run(["rtl_433", "-V"], capture_output=True, text=True,
                           timeout=10)
        return (r.stdout + r.stderr).strip().splitlines()[0]
    except Exception:
        return ""


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def new_session_dir(base):
    name = "session_" + time.strftime("%Y%m%d_%H%M%S")
    path, i = os.path.join(base, name), 1
    while os.path.exists(path):        # unsynced clock can repeat timestamps
        path = os.path.join(base, f"{name}_{i}")
        i += 1
    os.makedirs(path)
    return path


def pi_health():
    t = None
    try:
        t = int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except Exception:
        pass
    thr = sh(["vcgencmd", "get_throttled"]).replace("throttled=", "")
    return t, thr


# ------------------------------------------------------------------ capture
class Capture:
    def __init__(self):
        os.makedirs(CFG["data_dir"], exist_ok=True)
        self.session = new_session_dir(CFG["data_dir"])
        self.led = Led(CFG["led"])
        self.seg = 0
        self.n_decodes = 0
        self.n_mine = {}
        self.last_decode = None
        self.last_cal = None
        self.proc = None
        self.meta = {
            "start_unix": time.time(),
            "start_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "clock_synced_at_start": sh(["timedatectl", "show", "-p",
                                         "NTPSynchronized", "--value"]) == "yes",
            "host": socket.gethostname(),
            "boot_id": open("/proc/sys/kernel/random/boot_id").read().strip(),
            "rtl_433": rtl_433_version(),
            "config": CFG,
        }
        write_json(os.path.join(self.session, "session.json"), self.meta)
        log(f"session {self.session}")
        threading.Thread(target=self._health_loop, daemon=True).start()

    # -- status / health
    def status(self, state):
        write_json(os.path.join(CFG["data_dir"], "status.json"), {
            "state": state, "time": time.time(),
            "time_local": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session": self.session, "segment": self.seg,
            "decodes": self.n_decodes, "sensors_seen": self.n_mine,
            "last_decode": self.last_decode, "last_cal": self.last_cal,
        })

    def _health_loop(self):
        p = os.path.join(self.session, "pi_log.csv")
        with open(p, "a") as f:
            f.write("unix_time,cpu_temp_c,throttled\n")
        while not stop.is_set():
            t, thr = pi_health()
            with open(p, "a") as f:
                f.write(f"{time.time():.0f},{t if t is not None else ''},{thr}\n")
            if thr and thr not in ("0x0", ""):
                # bit 0 / 16: under-voltage now / since boot -> B200 power issue
                log(f"WARNING: throttled={thr} (under-voltage? check power supply)")
            stop.wait(60)

    # -- calibration (separate process: it must own the B200 alone)
    def calibrate(self, note, timeout=180):
        self.led.mode = "cal"
        self.status("calibrating")
        cmd = [sys.executable, os.path.join(REPO, "lte_cal.py"),
               "--antenna", CFG["cal_antenna"], "--gain", CFG["cal_gain"],
               "--cache", os.path.join(CFG["data_dir"], "lte_carriers.json"),
               "auto", "--bands", CFG["cal_bands"], "-c", self.session,
               "--note", note]
        log(f"calibrating ({note})")
        try:
            out = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=timeout)
            lines = [l for l in (out.stdout + out.stderr).splitlines()
                     if "receiver error" in l or "FAILED" in l]
            msg = lines[-1] if lines else f"exit {out.returncode}"
            ok = out.returncode == 0
        except subprocess.TimeoutExpired:
            msg, ok = "timeout", False
        log(("cal OK: " if ok else "cal FAILED: ") + msg)
        self.last_cal = {"time": time.time(), "ok": ok, "msg": msg, "note": note}
        self.led.mode = "idle"
        return ok

    # -- one rtl_433 segment until `until` (unix time) or stop
    def run_segment(self, until):
        self.seg += 1
        segdir = os.path.join(self.session, f"seg_{self.seg:03d}")
        os.makedirs(segdir, exist_ok=True)
        ns = SimpleNamespace(gain=CFG["gain"], rate=CFG["rate"],
                             antenna=CFG["antenna"], band=CFG["band"],
                             hop=8, all=False)
        cmd = car_rf.base_cmd(ns, segdir)
        cmd += ["-S", CFG["save"], "-F", "json", "-F", "json:decodes.json",
                "-F", "log"]                        # rtl_433 warnings -> journal
        log(f"segment {self.seg}: " + " ".join(cmd[:12]) + " ...")
        t0 = time.time()
        self.proc = subprocess.Popen(cmd, cwd=segdir, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        reader = threading.Thread(target=self._read, args=(self.proc,), daemon=True)
        reader.start()
        self.status("recording")
        while not stop.is_set() and time.time() < until:
            if self.proc.poll() is not None:
                break
            stop.wait(1)
        self._stop_proc()
        reader.join(timeout=5)
        ran = time.time() - t0
        if ran < 15 and not stop.is_set():
            log(f"rtl_433 exited after {ran:.0f} s (code {self.proc.returncode})")
            return False
        return True

    def _read(self, proc):
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                if any(w in line.lower() for w in ("error", "fail", "overflow",
                                                    "no devices")):
                    log("rtl_433: " + line[:200])
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if "id" not in rec:
                continue
            self.n_decodes += 1
            key = f"{rec.get('model', '?')}:{rec['id']}"
            self.n_mine[key] = self.n_mine.get(key, 0) + 1
            self.last_decode = {"time": time.time(), "sensor": key,
                                "verified": bool(rec.get("mic"))}
            self.led.flash = 3
            if self.n_decodes % 5 == 1:
                self.status("recording")

    def _stop_proc(self):
        p = self.proc
        if p and p.poll() is None:
            p.send_signal(signal.SIGINT)            # lets rtl_433 flush files
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    # -- main loop
    def run(self):
        interval = CFG["cal_interval_min"] * 60
        self.calibrate("session start")
        failures = 0
        while not stop.is_set():
            until = time.time() + interval if interval > 0 else float("inf")
            ok = self.run_segment(until)
            if stop.is_set():
                break
            if not ok:
                failures += 1
                self.led.mode = "error"
                self.status("error: rtl_433 failing (SDR connected? powered?)")
                stop.wait(min(60, 5 * failures))
                self.led.mode = "idle"
                continue
            failures = 0
            if interval > 0:
                self.calibrate("periodic")
        self.shutdown()

    def shutdown(self):
        log("stopping")
        self._stop_proc()
        if CFG["cal_on_stop"]:
            self.calibrate("session end", timeout=90)   # < TimeoutStopSec
        self.meta.update({"stop_unix": time.time(),
                          "stop_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                          "segments": self.seg, "decodes": self.n_decodes,
                          "sensors_seen": self.n_mine,
                          "clock_synced_at_stop": sh(["timedatectl", "show", "-p",
                                                      "NTPSynchronized",
                                                      "--value"]) == "yes"})
        write_json(os.path.join(self.session, "session.json"), self.meta)
        self.status("stopped")
        os.sync()
        log("stopped cleanly")


def main():
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    Capture().run()


if __name__ == "__main__":
    main()
