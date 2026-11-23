#!/bin/sh
# Run as root by systemd (ExecStartPre=+ / ExecStopPost=+).
#   setup   : take the ACT LED off its kernel trigger, let the service write it
#   restore : give it back to the kernel (SD-card activity, the default)
LED=/sys/class/leds/${TPMS_LED:-ACT}
[ -d "$LED" ] || LED=/sys/class/leds/led0
[ -d "$LED" ] || exit 0
SAVE=/run/tpms-led-trigger

case "$1" in
setup)
    sed -n 's/.*\[\(.*\)\].*/\1/p' "$LED/trigger" > "$SAVE" 2>/dev/null
    echo none > "$LED/trigger"
    chmod a+w "$LED/brightness"
    ;;
restore)
    trig=$(cat "$SAVE" 2>/dev/null)
    echo "${trig:-mmc0}" > "$LED/trigger" 2>/dev/null
    chmod 644 "$LED/brightness"
    ;;
esac
exit 0
