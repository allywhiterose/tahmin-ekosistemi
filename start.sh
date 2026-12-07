#!/usr/bin/env bash
# Render başlangıç betiği: veri/backtest arka planda yenilenir, dashboard hemen açılır.
mkdir -p data
nohup python -m tahmin refresh > /tmp/refresh.log 2>&1 &
exec streamlit run dashboard.py \
  --server.port "${PORT:-8501}" --server.address 0.0.0.0 \
  --server.headless true --browser.gatherUsageStats false
