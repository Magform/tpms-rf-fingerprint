#!/usr/bin/env python3
"""
Dead-simple phone monitor for the TPMS capture Pi. Pure standard library,
no Flask, no pip. Serves one auto-refreshing status page.

  python3 pi/monitor.py                 # serves on http://<pi-ip>:8080
  TPMS_DATA_DIR=~/tpms_data PORT=8080 python3 pi/monitor.py

On your phone (same Wi-Fi / the Pi's hotspot) open the URL it prints, e.g.
  http://192.168.1.50:8080
The page refreshes itself every few seconds. Shows: capture state, power /
under-voltage, Pi + B200 temperature, decode count, sensors seen, last decode,
last calibration, and the tail of the capture log.

NOTE: no password - use only on a network you trust (home Wi-Fi / hotspot).
Stop with Ctrl+C. To run it at boot, see the one-liner at the bottom.
"""
import glob
import html
import json
import os
import socket
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DATA_DIR = os.path.expanduser(os.environ.get("TPMS_DATA_DIR", "~/tpms_data"))
PORT = int(os.environ.get("PORT", "8080"))
REFRESH = int(os.environ.get("REFRESH", "5"))          # seconds
LOG_LINES = int(os.environ.get("LOG_LINES", "25"))

THROTTLE = {0x1: "UNDER-VOLTAGE NOW", 0x4: "throttled now",
            0x8: "soft-temp limit", 0x10000: "under-voltage occurred",
            0x40000: "throttling occurred"}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:
        return ""


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def gather():
    d = {}
    d["status"] = read_json(os.path.join(DATA_DIR, "status.json"))
    # power
    th = sh(["vcgencmd", "get_throttled"]).replace("throttled=", "")
    try:
        v = int(th, 16)
        d["throttle"] = [t for b, t in THROTTLE.items() if v & b] or ["ok"]
    except ValueError:
        d["throttle"] = ["?"]
    volt = sh(["vcgencmd", "pmic_read_adc"])
    for line in volt.splitlines():
        if "EXT5V_V" in line:
            d["volt"] = line.split("=")[-1].rstrip("V")
    # temperatures
    try:
        d["cpu_c"] = round(int(open("/sys/class/thermal/thermal_zone0/temp")
                               .read()) / 1000, 1)
    except Exception:
        d["cpu_c"] = None
    # capture process alive?
    d["service"] = sh(["systemctl", "is-active", "tpms-capture"]) or "unknown"
    # recent log
    log = sh(["journalctl", "-u", "tpms-capture", "-n", str(LOG_LINES),
              "--no-pager", "-o", "cat"])
    d["log"] = log or "(no journal access - run as a user who can read it)"
    return d


def badge(ok, text):
    c = "#1a7f37" if ok else "#cf222e"
    return f'<span style="background:{c}">{html.escape(text)}</span>'


def render():
    d = gather()
    s = d["status"]
    power_ok = d["throttle"] == ["ok"]
    state = s.get("state", "no status.json yet")
    recording = str(state).startswith("recording")
    volt = d.get("volt", "?")
    try:
        volt_ok = float(volt) > 4.75
    except ValueError:
        volt_ok = True
    sensors = s.get("sensors_seen", {}) or {}
    rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td style='text-align:right'>{v}</td></tr>"
        for k, v in sorted(sensors.items(), key=lambda kv: -kv[1]))
    last = s.get("last_decode") or {}
    last_s = (f"{html.escape(str(last.get('sensor','')))} "
              f"({'verified' if last.get('verified') else 'unverified'}) "
              f"{age(last.get('time'))}" if last else "none yet")
    cal = s.get("last_cal") or {}
    cal_s = (f"{'OK' if cal.get('ok') else 'FAILED'} - "
             f"{html.escape(str(cal.get('msg','')))[:80]} {age(cal.get('time'))}"
             if cal else "none yet")

    return f"""<!doctype html><html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{REFRESH}">
<title>TPMS monitor</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:0;background:#0d1117;color:#e6edf3;
      font-size:17px;padding:12px;}}
 h1{{font-size:20px;margin:4px 0 12px;}}
 .card{{background:#161b22;border:1px solid #30363d;border-radius:10px;
        padding:12px 14px;margin:10px 0;}}
 .k{{color:#8b949e;font-size:14px;}} .v{{font-size:19px;font-weight:600;}}
 span{{color:#fff;padding:2px 10px;border-radius:20px;font-size:15px;
       font-weight:600;}}
 table{{width:100%;border-collapse:collapse;}} td{{padding:4px 2px;
       border-bottom:1px solid #21262d;font-size:15px;}}
 pre{{background:#010409;padding:10px;border-radius:8px;overflow-x:auto;
      font-size:12px;line-height:1.35;white-space:pre-wrap;}}
 .big{{font-size:26px;font-weight:700;}}
</style></head><body>
<h1>TPMS capture monitor</h1>

<div class="card">
  <div class="k">capture</div>
  <div class="v">{badge(recording, str(state))} &nbsp; service: {badge(d['service']=='active', d['service'])}</div>
</div>

<div class="card">
  <div class="k">power</div>
  <div class="v">{badge(power_ok, ', '.join(d['throttle']))}
       &nbsp; {badge(volt_ok, f'{volt} V')}</div>
  <div class="k" style="margin-top:6px">Pi CPU {d.get('cpu_c','?')} &deg;C</div>
</div>

<div class="card">
  <div class="k">decodes this session</div>
  <div class="big">{s.get('decodes', 0)}</div>
  <div class="k">last decode</div><div class="v" style="font-size:15px">{last_s}</div>
  <div class="k" style="margin-top:6px">last calibration</div>
  <div class="v" style="font-size:14px">{cal_s}</div>
</div>

<div class="card">
  <div class="k">sensors seen ({len(sensors)})</div>
  <table>{rows or '<tr><td>none yet</td></tr>'}</table>
</div>

<div class="card">
  <div class="k">log (last {LOG_LINES} lines)</div>
  <pre>{html.escape(d['log'])}</pre>
</div>

<div class="k">session: {html.escape(str(s.get('session','?')).split('/')[-1])}
 &middot; refreshes every {REFRESH}s &middot; {time.strftime('%H:%M:%S')}</div>
</body></html>"""


def age(t):
    if not t:
        return ""
    s = time.time() - float(t)
    if s < 90:
        return f"{int(s)}s ago"
    if s < 5400:
        return f"{int(s/60)}m ago"
    return f"{int(s/3600)}h ago"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = render().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass                                   # quiet


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"TPMS monitor: open  http://{lan_ip()}:{PORT}  on your phone "
          f"(same Wi-Fi / hotspot)")
    print(f"data dir: {DATA_DIR}   Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()

# Run at boot (optional):
#   sudo tee /etc/systemd/system/tpms-monitor.service >/dev/null <<'EOF'
#   [Unit]
#   Description=TPMS phone monitor
#   After=network.target
#   [Service]
#   User=<you>
#   Environment=TPMS_DATA_DIR=/home/<you>/tpms_data
#   ExecStart=/usr/bin/python3 /home/<you>/.../pi/monitor.py
#   Restart=always
#   [Install]
#   WantedBy=multi-user.target
#   EOF
#   sudo systemctl enable --now tpms-monitor
