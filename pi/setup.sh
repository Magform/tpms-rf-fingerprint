#!/usr/bin/env bash
# Sets up a Raspberry Pi 5 (Raspberry Pi OS 64-bit) as a TPMS capture box
# without a screen, with the USRP B200, rtl_433 and the LTE receiver
# calibration run by systemd. Copy the project folder to the Pi and run it from
# inside the folder.
#
#     sudo ./pi/setup.sh                    # install and enable at boot
#     sudo ./pi/setup.sh --start            # also start now
#     sudo ./pi/setup.sh --usb-max-current  # also allow 1.6 A on USB (only
#                                           # with a 5 V / 5 A supply)
#     sudo ./pi/setup.sh --data-dir /mnt/ssd/tpms_data
#
# Running it again keeps an existing /etc/default/tpms-capture.
set -euo pipefail

START=0; USB_MAX=0; DATA_DIR=""
while [ $# -gt 0 ]; do
    case "$1" in
        --start) START=1 ;;
        --usb-max-current) USB_MAX=1 ;;
        --data-dir) DATA_DIR="$2"; shift ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "unknown option $1"; exit 1 ;;
    esac
    shift
done

[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
USER_NAME="${SUDO_USER:-pi}"
USER_HOME=$(getent passwd "$USER_NAME" | cut -d: -f6)
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$USER_HOME/tpms_data}"
WANT_RTL433="25.12"      # car_rf.TPMS_PROTOCOLS numbering is for this version

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

say "packages"
apt-get update
apt-get install -y uhd-host python3-uhd python3-numpy soapysdr-tools git
apt-get install -y soapysdr-module-uhd || apt-get install -y soapysdr0.8-module-uhd
apt-get install -y rtl-433 || echo "no rtl-433 package: will build it below"

say "B200 firmware/FPGA images"
# Some UHD builds, such as the Debian one, report no images folder, so
# UHD_IMAGES_DIR sets one. UHD checks that variable first.
IMG_DIR=/usr/share/uhd/images
install -d "$IMG_DIR"
export UHD_IMAGES_DIR="$IMG_DIR"
grep -q '^UHD_IMAGES_DIR=' /etc/environment 2>/dev/null \
    || echo "UHD_IMAGES_DIR=$IMG_DIR" >> /etc/environment      # login shells
uhd_images_downloader -t b2xx -i "$IMG_DIR" \
    || echo "WARNING: uhd_images_downloader failed (is the Pi online?)"
for f in usrp_b200_fw.hex usrp_b200_fpga.bin; do
    if [ ! -f "$IMG_DIR/$f" ]; then
        echo "ERROR: $IMG_DIR/$f missing. Connect the Pi to the internet and re-run,"
        echo "or copy the images from the PC:"
        echo "  scp /usr/share/uhd/images/usrp_b2* <user>@<pi>:/tmp/ &&"
        echo "  sudo cp /tmp/usrp_b2* $IMG_DIR/"
        exit 1
    fi
done
echo "images OK"

say "rtl_433 version"
have=$(rtl_433 -V 2>&1 | sed -n 's/^rtl_433 version \([0-9.]*\).*/\1/p' | head -1)
echo "installed: ${have:-none}, wanted: >= $WANT_RTL433"
if [ -z "$have" ] || [ "$(printf '%s\n%s\n' "$WANT_RTL433" "$have" | sort -V | head -1)" != "$WANT_RTL433" ] \
   || ! rtl_433 -V 2>&1 | grep -q SoapySDR; then
    say "building rtl_433 $WANT_RTL433 with SoapySDR (a few minutes)"
    apt-get install -y build-essential cmake pkg-config libsoapysdr-dev \
        librtlsdr-dev libssl-dev libusb-1.0-0-dev
    tmp=$(mktemp -d)
    git clone --depth 1 --branch "$WANT_RTL433" \
        https://github.com/merbanan/rtl_433.git "$tmp/rtl_433"
    cmake -S "$tmp/rtl_433" -B "$tmp/build" -DENABLE_SOAPYSDR=ON \
        -DCMAKE_BUILD_TYPE=Release
    make -C "$tmp/build" -j"$(nproc)"
    make -C "$tmp/build" install          # to /usr/local/bin, first in PATH
    rm -rf "$tmp"
    hash -r
    rtl_433 -V 2>&1 | head -1
fi

say "TPMS decoder numbers vs car_rf.py"
python3 - "$REPO" <<'EOF'
import re, subprocess, sys
sys.path.insert(0, sys.argv[1])
from car_rf import TPMS_PROTOCOLS
out = subprocess.run(["rtl_433", "-R", "help"], capture_output=True, text=True)
have = {int(m) for m in re.findall(r"^\s*\[(\d+)\]\*?\s.*TPMS", out.stdout + out.stderr, re.M)}
want = set(TPMS_PROTOCOLS)
missing, extra = want - have - {123}, have - want - {123}
if missing or extra:
    print(f"MISMATCH: not TPMS here {sorted(missing)}, new TPMS {sorted(extra)}"
          " -> update TPMS_PROTOCOLS in car_rf.py")
else:
    print(f"OK ({len(want)} TPMS decoders)")
EOF

say "USB access for $USER_NAME"
if getent group usrp >/dev/null; then
    usermod -aG usrp "$USER_NAME" && echo "added to group usrp"
fi
ls /lib/udev/rules.d /etc/udev/rules.d 2>/dev/null | grep -i -E 'uhd|usrp' \
    || echo "WARNING: no UHD udev rule found - the service may not open the B200"
udevadm control --reload && udevadm trigger

say "data dir + config"
install -d -o "$USER_NAME" -g "$USER_NAME" "$DATA_DIR"
if [ ! -f /etc/default/tpms-capture ]; then
    sed "s|@DATA_DIR@|$DATA_DIR|" "$REPO/pi/tpms-capture.conf" > /etc/default/tpms-capture
    echo "wrote /etc/default/tpms-capture"
else
    echo "kept existing /etc/default/tpms-capture"
fi
grep -q '^UHD_IMAGES_DIR=' /etc/default/tpms-capture \
    || printf '\n# B200 firmware/FPGA location (set by setup.sh)\nUHD_IMAGES_DIR=%s\n' \
       "$IMG_DIR" >> /etc/default/tpms-capture                 # the service

say "power button -> clean shutdown"
install -d /etc/systemd/logind.conf.d
printf '[Login]\nHandlePowerKey=poweroff\nHandlePowerKeyLongPress=poweroff\n' \
    > /etc/systemd/logind.conf.d/tpms-powerkey.conf
echo "Pi 5 power button: short press = clean shutdown"

if [ "$USB_MAX" -eq 1 ]; then
    say "USB current limit"
    CFG=/boot/firmware/config.txt
    grep -q '^usb_max_current_enable=1' "$CFG" || echo 'usb_max_current_enable=1' >> "$CFG"
    echo "set usb_max_current_enable=1 in $CFG (takes effect after reboot)"
fi

say "systemd service"
chmod +x "$REPO/pi/led_perms.sh" "$REPO/pi/capture_daemon.py"
sed -e "s|@USER@|$USER_NAME|g" -e "s|@REPO@|$REPO|g" \
    "$REPO/pi/tpms-capture.service" > /etc/systemd/system/tpms-capture.service
systemctl daemon-reload
systemctl enable tpms-capture.service
[ "$START" -eq 1 ] && systemctl restart tpms-capture.service

say "clock"
if [ -e /sys/class/rtc/rtc0 ]; then
    echo "RTC present. Without its coin cell (ML-1220) or a network, the clock is"
    echo "wrong after a cold boot: session.json records whether it was synced."
fi
timedatectl show -p NTPSynchronized

cat <<EOF

Done. Next (as $USER_NAME, B200 plugged in):
  uhd_find_devices                          # B200 visible
  SoapySDRUtil --find="driver=uhd"          # what rtl_433 uses
  python3 $REPO/lte_cal.py --cache $DATA_DIR/lte_carriers.json scan
  sudo systemctl start tpms-capture         # (starts at every boot anyway)
  journalctl -fu tpms-capture               # live log
  cat $DATA_DIR/status.json                 # status over SSH
Copy data to the PC:  rsync -av $USER_NAME@<pi>:$DATA_DIR/ ./pi_data/
EOF
[ "$USB_MAX" -eq 1 ] && echo "Reboot needed for the USB current setting."
exit 0
