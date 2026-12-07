#!/usr/bin/env bash
# Start the PCIe link loggers at boot (systemd units), so a link that trains low or a card that drops off the
# bus is never unobserved: the root ports of this board have no AER, so the kernel logs nothing. Three units:
#   gpu-link-counters   the NVIDIA driver's own counters (pcie_nvml_counters.py watch), runs as the repo owner
#   gpu-link-watch      status flags, config-space liveness, config dump on a loss (pcie_link_errors.py watch)
#   gpu-link-speed      link speed changes and slow trainings at the root ports (pcie_link_errors.py speed --log)
# Logs go to OUT_DIR (default /var/tmp/gpu-telemetry/pcie). Same layout as the R9700 rig's installer.
#
#   sudo scripts/install_link_loggers.sh          # write and enable the units; they start at the next boot
#   sudo scripts/install_link_loggers.sh --now    # also start them now (stop hand-started loggers first:
#                                                 # two error loggers clear each other's status bits)
#   sudo scripts/install_link_loggers.sh --remove
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run as root"; exit 1; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OWNER="$(stat -c %U "$REPO")"
OUT="${OUT_DIR:-/var/tmp/gpu-telemetry/pcie}"
UNITS=(gpu-link-counters gpu-link-watch gpu-link-speed)

if [ "${1:-}" = --remove ]; then
    systemctl disable --now "${UNITS[@]}" 2>/dev/null || true
    for u in "${UNITS[@]}"; do rm -f "/etc/systemd/system/$u.service"; done
    systemctl daemon-reload
    echo "removed: ${UNITS[*]}"
    exit 0
fi

unit() {  # name, description, user, command
    cat > "/etc/systemd/system/$1.service" <<EOF
[Unit]
Description=$2
After=multi-user.target

[Service]
User=$3
WorkingDirectory=$REPO
ExecStart=$4
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
}

mkdir -p "$OUT"
chown "$OWNER" "$OUT"
unit gpu-link-counters "NVIDIA PCIe link counters (scripts/pcie_nvml_counters.py watch)" "$OWNER" \
    "/usr/bin/python3 $REPO/scripts/pcie_nvml_counters.py watch --out $OUT/link-counters.jsonl --interval 2"
unit gpu-link-watch "PCIe link error flags (scripts/pcie_link_errors.py watch)" root \
    "/usr/bin/python3 $REPO/scripts/pcie_link_errors.py watch --out $OUT/link-errors.jsonl --interval 2 --burst 0.02"
unit gpu-link-speed "PCIe link speed log (scripts/pcie_link_errors.py speed)" root \
    "/usr/bin/python3 $REPO/scripts/pcie_link_errors.py speed --log $OUT/link-speed.jsonl"
systemctl daemon-reload
systemctl enable "${UNITS[@]}"
if [ "${1:-}" = --now ]; then
    systemctl restart "${UNITS[@]}"
fi
systemctl --no-pager --lines=0 status "${UNITS[@]}" 2>/dev/null | grep -E '●|Loaded|Active' || true
