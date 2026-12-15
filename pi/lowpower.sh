#!/usr/bin/env bash
# Low-power mode of the capture Pi, for a power bank (such as 5 V / 3 A) that
# cannot supply the Pi 5 and the B200 at full load. It lowers the draw of the Pi
# so that the B200 gets enough current, and "off" undoes every change.
#
#   sudo ./pi/lowpower.sh on            # apply and keep after reboots
#   sudo ./pi/lowpower.sh on --wifi-off # also block Wi-Fi (not when logged in over Wi-Fi)
#   sudo ./pi/lowpower.sh on --rate 1024k   # also lower the capture rate
#   sudo ./pi/lowpower.sh status        # settings, voltage and throttling
#   sudo ./pi/lowpower.sh off           # undo all changes
#
# "on" does the following:
#   1. usb_max_current_enable=1 in config.txt, so the B200 may draw over 600 mA (after a reboot)
#   2. CPU governor powersave, without the current peaks of the turbo
#   3. HDMI and Bluetooth off (Wi-Fi only with --wifi-off)
#   4. optionally a lower TPMS_RATE in the capture settings
# A oneshot service applies steps 2 and 3 again at every boot. "off" removes
# everything and restores the defaults.
set -u

TAG="# tpms-lowpower"
SVC=/etc/systemd/system/tpms-lowpower.service
CONF=/boot/firmware/config.txt
[ -f "$CONF" ] || CONF=/boot/config.txt
DEFAULTS=/etc/default/tpms-capture
GOV_SYS=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor

need_root() { [ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }; }

decode_throttled() {           # $1 is a hex value such as 0x0, prints the flags
    local v=$(( 16#${1#0x} )) out=""
    (( v & 0x1 ))     && out+="UNDER-VOLTAGE NOW, "
    (( v & 0x4 ))     && out+="throttled now, "
    (( v & 0x8 ))     && out+="soft-temp-limit now, "
    (( v & 0x10000 )) && out+="under-voltage occurred, "
    (( v & 0x40000 )) && out+="throttling occurred, "
    [ -z "$out" ] && echo "clean (0x0)" || echo "${out%, }"
}

write_service() {
    local extra="$1"           # more ExecStart lines, such as the Wi-Fi block
    cat > "$SVC" <<EOF
[Unit]
Description=TPMS capture low-power tweaks (governor, HDMI, radios)
After=multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
# CPU governor powersave, against the current peaks that trip 3 A power banks
ExecStart=/bin/sh -c 'echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null'
# HDMI off
ExecStart=-/usr/bin/vcgencmd display_power 0
# Bluetooth off
ExecStart=-/usr/sbin/rfkill block bluetooth
${extra}
# undo on stop
ExecStop=/bin/sh -c 'echo ondemand | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null'
ExecStop=-/usr/bin/vcgencmd display_power 1
ExecStop=-/usr/sbin/rfkill unblock bluetooth

[Install]
WantedBy=multi-user.target
EOF
}

cmd_on() {
    need_root
    local wifi_off=0 rate=""
    while [ $# -gt 0 ]; do
        case "$1" in
            --wifi-off) wifi_off=1 ;;
            --rate) rate="$2"; shift ;;
            *) echo "unknown option $1"; exit 1 ;;
        esac
        shift
    done

    # 1. USB current cap (persistent; needs reboot)
    if ! grep -q "^usb_max_current_enable=1" "$CONF" 2>/dev/null; then
        echo "usb_max_current_enable=1 $TAG" >> "$CONF"
        echo "config.txt: usb_max_current_enable=1 added (REBOOT needed)"
        local need_reboot=1
    else
        echo "config.txt: usb_max_current_enable already set"
    fi

    # 2-3. persistent oneshot service
    local extra=""
    [ "$wifi_off" -eq 1 ] && extra="ExecStart=-/usr/sbin/rfkill block wifi
ExecStop=-/usr/sbin/rfkill unblock wifi"
    write_service "$extra"
    systemctl daemon-reload
    systemctl enable --now tpms-lowpower.service >/dev/null 2>&1
    echo "service tpms-lowpower: enabled + started (governor, HDMI, bluetooth$([ "$wifi_off" -eq 1 ] && echo ', wifi'))"

    # 4. optional capture rate
    if [ -n "$rate" ] && [ -f "$DEFAULTS" ]; then
        sed -i "s/^TPMS_RATE=.*/TPMS_RATE=$rate $TAG/" "$DEFAULTS"
        echo "capture rate -> $rate (restart tpms-capture to apply)"
    fi

    echo
    [ "${need_reboot:-0}" -eq 1 ] && echo ">>> reboot now for usb_max_current to take effect: sudo reboot"
    echo ">>> then check:  sudo $0 status"
}

cmd_off() {
    need_root
    systemctl disable --now tpms-lowpower.service >/dev/null 2>&1
    rm -f "$SVC"; systemctl daemon-reload
    # restore live state immediately
    echo ondemand | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1
    /usr/bin/vcgencmd display_power 1 >/dev/null 2>&1
    /usr/sbin/rfkill unblock bluetooth 2>/dev/null
    /usr/sbin/rfkill unblock wifi 2>/dev/null
    # remove our config.txt + defaults edits
    local reboot=0
    if grep -q "$TAG" "$CONF" 2>/dev/null; then
        sed -i "\|$TAG|d" "$CONF"; reboot=1
        echo "config.txt: usb_max_current_enable removed (reboot to revert)"
    fi
    if [ -f "$DEFAULTS" ] && grep -q "TPMS_RATE=.*$TAG" "$DEFAULTS"; then
        sed -i "s/^TPMS_RATE=.*$TAG/TPMS_RATE=2048k/" "$DEFAULTS"
        echo "capture rate restored to 2048k (restart tpms-capture)"
    fi
    echo "low-power mode OFF (governor=ondemand, HDMI on, radios unblocked)"
    [ "$reboot" -eq 1 ] && echo ">>> reboot to fully revert usb_max_current: sudo reboot"
}

cmd_status() {
    echo "== low-power status =="
    if systemctl is-enabled tpms-lowpower.service >/dev/null 2>&1; then
        echo "mode          : ON (service enabled)"
    else
        echo "mode          : OFF"
    fi
    echo "governor      : $(cat $GOV_SYS 2>/dev/null || echo '?')"
    grep -q "^usb_max_current_enable=1" "$CONF" 2>/dev/null \
        && echo "usb_max_current: enabled in config.txt" \
        || echo "usb_max_current: NOT set"
    [ -f "$DEFAULTS" ] && echo "capture rate  : $(grep '^TPMS_RATE=' "$DEFAULTS" | cut -d= -f2)"
    if command -v rfkill >/dev/null; then
        echo "radios        : $(rfkill list 2>/dev/null | awk '/Bluetooth|Wireless/{getline s; print $0": "s}' | tr '\n' ' ' | sed 's/Soft blocked: //g')"
    fi
    local th=$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)
    local v=$(vcgencmd pmic_read_adc 2>/dev/null | awk '/EXT5V_V/{print $NF}')
    echo "input voltage : ${v:-?}   (want ~5.0 V; under ~4.8 = sagging)"
    echo "throttled     : ${th:-?}  -> $(decode_throttled "${th:-0x0}")"
    # live capture health
    local st=$HOME/tpms_data/status.json
    [ -f /root/tpms_data/status.json ] && st=/root/tpms_data/status.json
    for d in /home/*/tpms_data/status.json; do [ -f "$d" ] && st="$d"; done
    if [ -f "$st" ]; then
        echo "capture       : $(grep -o '\"state\"[^,]*' "$st" | cut -d'\"' -f4), decodes=$(grep -o '\"decodes\"[^,]*' "$st" | grep -o '[0-9]*')"
    fi
}

case "${1:-}" in
    on)     shift; cmd_on "$@" ;;
    off)    cmd_off ;;
    status) cmd_status ;;
    *) sed -n '2,15p' "$0"; exit 1 ;;
esac
