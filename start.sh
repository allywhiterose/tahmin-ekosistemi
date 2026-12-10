#!/usr/bin/env bash
# Render başlangıç betiği: veri/backtest arka planda yenilenir, dashboard hemen açılır.
# Küçük CPU'da BLAS iş parçacığı çakışmasını önlemek için tek iş parçacığı.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data
( python -u -m tahmin iddaa 2>&1 | sed -u 's/^/[iddaa-tani] /' ) &
( python -u -m tahmin refresh 2>&1 | sed -u 's/^/[refresh] /'; python -u -m tahmin elo 2>&1 | sed -u 's/^/[elo-log] /'; python -u -m tahmin gunluk 2>&1 | sed -u 's/^/[gunluk-log] /'; python -u -m tahmin kornerkart 2>&1 | sed -u 's/^/[kk-log] /' ) &
exec streamlit run dashboard.py \
  --server.port "${PORT:-8501}" --server.address 0.0.0.0 \
  --server.headless true --browser.gatherUsageStats false
