#!/usr/bin/env bash
set -euo pipefail
if [[ $EUID -ne 0 ]]; then echo "run with sudo" >&2; exit 2; fi
id mpcems >/dev/null 2>&1 || useradd --system --create-home --groups dialout mpcems
install -d -o mpcems -g mpcems /opt/mpcems /etc/mpcems /var/log/mpcems
python3 -m venv /opt/mpcems/.venv
/opt/mpcems/.venv/bin/pip install --upgrade pip pyserial pyyaml
install -m 0644 templates/rpi/mpcems-gateway.service /etc/systemd/system/mpcems-gateway.service
if [[ ! -f /etc/mpcems/rpi_gateway.yaml ]]; then
  install -m 0640 -o root -g mpcems config/rpi_gateway.yaml /etc/mpcems/rpi_gateway.yaml
fi
systemctl daemon-reload
echo "Edit /etc/mpcems/rpi_gateway.yaml, run --check, then: sudo systemctl enable --now mpcems-gateway"
