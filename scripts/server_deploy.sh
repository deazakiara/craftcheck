#!/usr/bin/env bash
# Runs ON THE SERVER (called by GitHub Actions after copying the code).
# Creates/updates the Python virtualenv and (re)starts the app with uvicorn.
#
# Settings come from ~/.craftcheck.env (the CI/CD workflow writes it from secrets):
#   CRAFTCHECK_PORT=18765                      # must match proxy_pass in the vhost
#   CRAFTCHECK_DATA_DIR=/home/<user>/craftcheck-data
#   CRAFTCHECK_ADMIN_KEY=<secret>
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$APP_DIR"

# Config lives in the home folder (outside the web root) so it is never served
ENV_FILE="${CRAFTCHECK_ENV_FILE:-$HOME/.craftcheck.env}"
[ -f "$ENV_FILE" ] || ENV_FILE="$APP_DIR/.env"
if [ -f "$ENV_FILE" ]; then
  set -a; . "$ENV_FILE"; set +a
fi
PORT="${CRAFTCHECK_PORT:-18765}"
export CRAFTCHECK_DATA_DIR="${CRAFTCHECK_DATA_DIR:-$HOME/craftcheck-data}"
mkdir -p "$CRAFTCHECK_DATA_DIR"

# Pick the newest python3 available (needs 3.10+)
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), sys.version' || {
  echo "CraftCheck needs Python 3.10+, found: $($PY --version 2>&1)"; exit 1; }

if [ ! -x .venv/bin/pip ]; then
  echo "Creating virtualenv with $($PY --version)"
  rm -rf .venv
  if ! "$PY" -m venv .venv 2>/dev/null; then
    # python3-venv not installed on the server: build a venv without pip, then bootstrap pip
    "$PY" -m venv --without-pip .venv
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip-$$.py
    .venv/bin/python /tmp/get-pip-$$.py --quiet
    rm -f /tmp/get-pip-$$.py
  fi
fi
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt

# Stop the previous instance (if any)
if [ -f "$CRAFTCHECK_DATA_DIR/app.pid" ]; then
  kill "$(cat "$CRAFTCHECK_DATA_DIR/app.pid")" 2>/dev/null || true
  sleep 2
fi
pkill -f "uvicorn app.main:app --host 127.0.0.1 --port $PORT" 2>/dev/null || true

# setsid + nohup + </dev/null: keep running after the SSH session closes
setsid nohup .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port "$PORT" \
  --workers 1 --proxy-headers --forwarded-allow-ips="*" \
  < /dev/null >> "$CRAFTCHECK_DATA_DIR/app.log" 2>&1 &
echo $! > "$CRAFTCHECK_DATA_DIR/app.pid"

# Start again automatically after a server reboot
CRON_LINE="@reboot cd $APP_DIR && bash scripts/server_deploy.sh >> $CRAFTCHECK_DATA_DIR/app.log 2>&1"
( crontab -l 2>/dev/null | grep -v 'scripts/server_deploy.sh' ; echo "$CRON_LINE" ) | crontab - || \
  echo "Note: could not install @reboot crontab entry"

# Health check
for i in $(seq 1 20); do
  if curl -fsS "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
    echo "CraftCheck is running on port $PORT"
    exit 0
  fi
  sleep 1
done
echo "App did not answer on port $PORT. Last log lines:"
tail -n 30 "$CRAFTCHECK_DATA_DIR/app.log"
exit 1
