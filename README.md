# Futbol Tahmin Ekosistemi

Kişisel analiz aracı: veri hattı → Dixon-Coles tahmin modeli → walk-forward backtest → value bet → dashboard.

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
# 1) Gerçek veri (football-data.co.uk): sonuçlar + oranlar + yaklaşan maçlar
python -m tahmin update --leagues E0,SP1,D1,I1,F1,T1 --seasons 6

# 2) Backtest: model piyasayı yeniyor mu? (en önemli adım)
python -m tahmin backtest --test-seasons 2

# 3) Yaklaşan maç tahminleri
python -m tahmin predict --blend 0.5 --min-edge 0.03 --only-value

# 4) Dashboard
streamlit run dashboard.py
```

İnternetsiz deneme (sentetik veri): `python -m tahmin demo` sonra
`TAHMIN_DB=data/demo.db streamlit run dashboard.py`

Testler: `python -m pytest -q tests`

## Mimari

| Dosya | Görev |
|---|---|
| `tahmin/data.py` | CSV indirme, şema normalizasyonu (Pinnacle > Bet365 > ortalama oran), SQLite |
| `tahmin/model.py` | Zaman ağırlıklı Dixon-Coles, analitik gradyan; 1X2, 2.5 üst, KG var, beklenen gol |
| `tahmin/market.py` | Marj temizleme (power / orantısal), edge, kesirli Kelly, model-piyasa harmanı |
| `tahmin/backtest.py` | Walk-forward (sızıntısız), log-loss/Brier/RPS, bahis simülasyonu, bootstrap ROI aralığı, CLV |
| `tahmin/features.py` | Sızıntısız maç öncesi özellikler: şut bazlı form, dinlenme günü, ev/deplasman formu |
| `tahmin/stacking.py` | Piyasa-çıpalı düzeltme modeli (log piyasa + ridge'li özellik düzeltmesi) |
| `tahmin/refresh.py` | İndir + backtest tek komut (sunucu başlangıcında çalışır) |
| `tahmin/predict.py` | Yaklaşan maçlar için tahmin + value bet |
| `tahmin/synth.py` | Sentetik lig: hattı gerçek veri olmadan test etmek için |
| `dashboard.py` | Streamlit: yaklaşan maçlar, backtest, takım güçleri |

## Sonuçları nasıl okumalı

1. **Log-loss farkı** (Model − kapanış piyasası): negatif ve güven aralığı 0'ın altındaysa model piyasadan iyidir.
   Çoğu zaman pozitif çıkar; bu normaldir, kapanış fiyatı çok güçlü bir tahmindir.
2. **CLV** (oynadığın oran / kapanış oranı − 1): kalıcı pozitifse edge'in en güvenilir işareti.
   ROI binlerce bahiste bile gürültülüdür; demo'da adil piyasada ROI +%12 çıkabildi, CLV ise 0 gösterdi.
3. **Harman ağırlığı**: modelin piyasadan gelen bilgiyi (sakatlık, kadro) kaçırdığı yerde sahte value'yu keser.
4. Parametreleri backtest'te tarayıp en iyisini seçmek overfit'tir; seçtiğini yeni bir sezonda doğrula.

## İki model

- **Dixon-Coles:** sadece skorlardan öğrenir.
- **Stack (piyasa+düzeltme):** `log(piyasa olasılığı)` başlangıç noktasıdır; form, dinlenme ve Dixon-Coles'un
  piyasadan ayrıştığı yer, güçlü ridge ile küçük bir düzeltme olarak öğrenilir. Veri bir şey kanıtlamıyorsa
  piyasayla aynı sonucu verir. Walk-forward: her adımda sadece geçmişle eğitilir.

CLV artık yalnızca açılış ve kapanış oranı AYNI bahisçiden olan maçlarda hesaplanır (Pinnacle/Bet365/ortalama).

## Bilinen sınırlar (bir sonraki adımlar)

- Sakatlık, kadro, hakem, hava, moral ve taraftar baskısı için veri yok (kadro/sakatlık için API anahtarı gerekir).
- Lig başına ayrı model; ligler arası güç karşılaştırması yok.
- Çok yeni/yükselen takımlar lig ortalaması varsayılır (`bilinen_takim` sütunu uyarır).
- Sadece 1X2 üzerinden value; üst/alt ve KG için oran verisi eklenebilir (football-data'da `B365>2.5` vb.).
- xG verisi (Understat/FBref) eklemek en büyük potansiyel iyileştirme.
- Yasal not: Türkiye'de yetkisiz sitelerde bahis oynamak suçtur; bu araç yalnızca analiz içindir.
