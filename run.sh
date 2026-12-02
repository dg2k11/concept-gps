#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Prefer project-local .env.local (ignored by git), then fall back to ~/.bashrc
if [[ -f ".env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env.local"
  set +a
elif [[ -z "${GEMINI_API_KEY:-}" && -f "$HOME/.bashrc" ]]; then
  key_line="$(python3 -c '
import pathlib, re
lines = pathlib.Path.home().joinpath(".bashrc").read_text(errors="ignore").splitlines()
matches = [l for l in lines if re.match(r"^\s*export\s+GEMINI_API_KEY=", l)]
if matches:
    print(matches[-1])
')"
  if [[ -n "$key_line" ]]; then
    eval "$key_line"
  fi
fi

exec .venv/bin/streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port "${PORT:-8501}" \
  --server.headless true \
  --browser.gatherUsageStats false
