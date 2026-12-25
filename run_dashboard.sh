#!/usr/bin/env bash
# One-click macOS/Linux launcher for the Quantum ADR Streamlit Dashboard
set -e
cd "$(dirname "$0")"

if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

echo "Starting Quantum ADR Dashboard on http://localhost:8501 ..."
(sleep 2 && (xdg-open http://localhost:8501 2>/dev/null || open http://localhost:8501 2>/dev/null || true)) &
python3 -m streamlit run app.py --server.port 8501 --server.address localhost
