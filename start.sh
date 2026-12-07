#!/usr/bin/env bash
# Render başlangıç betiği: veri/backtest arka planda yenilenir, dashboard hemen açılır.
mkdir -p data
( python -u -m tahmin refresh 2>&1 | sed -u 's/^/[refresh] /' ) &
exec streamlit run dashboard.py \
  --server.port "${PORT:-8501}" --server.address 0.0.0.0 \
  --server.headless true --browser.gatherUsageStats false
