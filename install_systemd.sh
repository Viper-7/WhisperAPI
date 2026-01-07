#!/usr/bin/env bash
set -euo pipefail

SERVICE_SRC="/opt/whisper/systemd/whisper-api.service"
ENV_SRC="/opt/whisper/systemd/whisper-api.env"

SERVICE_DST="/etc/systemd/system/whisper-api.service"
ENV_DST="/etc/default/whisper-api"

install -m 0644 "$SERVICE_SRC" "$SERVICE_DST"
install -m 0644 "$ENV_SRC" "$ENV_DST"

if command -v systemctl >/dev/null 2>&1; then
  systemctl daemon-reload
  systemctl enable --now whisper-api.service
  systemctl status --no-pager whisper-api.service || true
else
  echo "systemctl not found; installed unit to $SERVICE_DST and env to $ENV_DST"
fi

