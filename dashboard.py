"""Streamlit dashboard:  streamlit run dashboard.py
Farklı bir DB için: TAHMIN_DB=data/demo.db streamlit run dashboard.py
"""
from __future__ import annotations

import hmac
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from tahmin import backtest as bt_mod
from tahmin import coupon, data, elo, iddaa, markets as mk_mod, paper, predict
from tahmin import profile_ledger, profiles
from tahmin.config import DATA_DIR, DEFAULT_DB, LEAGUES
from tahmin.predict import fit_league_models
from tahmin.refresh import refresh

st.set_page_config(page_title="Tahmin Ekosistemi", layout="wide")

# ------------------------------------------------- isteğe bağlı şifre (sunucuda)
_pw = os.environ.get("DASHBOARD_PASSWORD")
if _pw and not st.session_state.get("auth"):
    st.title("⚽ Tahmin Ekosistemi")
    entered = st.text_input("Şifre", type="password")
    if entered and hmac.compare_digest(entered, _pw):
        st.session_state["auth"] = True
        st.rerun()
    elif entered:
        st.error("Yanlış şifre")
    st.stop()

st.title("⚽ Futbol Tahmin Ekosistemi")

if st.sidebar.button("Verileri güncelle (indir + backtest)"):
    with st.spinner("Veriler indiriliyor ve backtest çalışıyor (1-3 dk)..."):
        ok = refresh(str(DEFAULT_DB))
    st.cache_data.clear()
    st.sidebar.success("Güncellendi" if ok else "Güncellenemedi (veri kaynağına ulaşılamadı?)")

# ------------------------------------------------------------------ yan menü
dbs = sorted(DATA_DIR.glob("*.db"))
env_db = Path(os.environ.get("TAHMIN_DB", DEFAULT_DB))
if env_db not in dbs and env_db.exists():
    dbs.insert(0, env_db)
if not dbs:
    st.warning("Henüz veri yok. Terminalde `python -m tahmin update` (gerçek veri) "
               "veya `python -m tahmin demo` (sentetik) çalıştır.")
    st.stop()
default_i = dbs.index(env_db) if env_db in dbs else 0
if len(dbs) > 1:
    db = st.sidebar.selectbox("Veritabanı", dbs, index=default_i, format_func=lambda p: p.name)
else:
    db = dbs[0]
if "demo" in db.name:
    st.sidebar.info("Demo DB: sentetik veri. Sonuçlar gerçek dünya hakkında bir şey söylemez.")

# --- Ayarlar: varsayılanlar sabit; değiştirmek için "Gelişmiş ayarlar" kutusunu bilerek açman gerekir
DEFAULTS = {"s_half": 365, "s_model": "Stack (piyasa+düzeltme)", "s_blend": 0.0,
            "s_edge": 0.03, "s_kelly": 0.25, "s_bank": 1000.0}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def _reset_settings():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar.expander("⚙️ Gelişmiş ayarlar (dokunmana gerek yok)", expanded=False):
    st.caption("Varsayılanlar önerilen değerlerdir. Ne yaptığını bilmiyorsan değiştirme; "
               "karıştırırsan aşağıdaki düğmeyle geri al.")
    st.button("↩️ Varsayılana dön", on_click=_reset_settings, width="stretch")
    half_life = st.slider("Unutma hızı (yarı ömür, gün)", 90, 900, step=15, key="s_half",
                          help="Model eski maçları ne kadar çabuk unutsun. 365 = bir yıl önceki "
                               "maç, yeni maçın yarısı kadar sayılır.")
    model_choice = st.selectbox(
        "Model", ["Stack (piyasa+düzeltme)", "Dixon-Coles"], key="s_model",
        help="Stack: bahisçilerin oranını başlangıç alıp form ve dinlenmeyle küçük düzeltme yapar "
             "(önerilen). Dixon-Coles: sadece skorlardan öğrenir.")
    w_market = st.slider("Piyasaya güven (harman)", 0.0, 1.0, step=0.05, key="s_blend",
                         help="Modelin tahminine bahisçilerin fikrini ne kadar karıştıralım. "
                              "0 = sadece model. Stack için 0 bırak; Dixon-Coles'ta 0.5 civarı "
                              "sahte 'fırsatları' azaltır.")
    min_edge = st.slider("Min. avantaj (edge)", 0.0, 0.20, step=0.005, format="%.3f", key="s_edge",
                         help="Bir bahsin 'değerli' sayılması için gereken en düşük beklenen getiri. "
                              "0.03 = en az %3. Yükseltirsen daha az ama daha seçici liste çıkar.")
    kelly_frac = st.slider("Bahis büyüklüğü temkini (Kelly oranı)", 0.05, 1.0, step=0.05, key="s_kelly",
                           help="Önerilen bahis büyüklüğünün ne kadarını kullanalım. "
                                "0.25 = temkinli (önerilen), 1.0 = çok riskli.")
    bankroll = st.number_input("Toplam paran (sadece stake hesabı için)", 100.0, 1_000_000.0,
                               step=100.0, key="s_bank",
                               help="Sadece 'önerilen stake' sütununu hesaplamak için kullanılır; "
                                    "hiçbir yere bağlı değil.")
prob = "stack" if model_choice.startswith("Stack") else "dc"
st.sidebar.caption(f"Aktif: {model_choice} · min avantaj %{min_edge * 100:.1f} · Kelly {kelly_frac:g}")
st.sidebar.caption("Bahis = para kaybı riski. Model piyasayı yenmeden gerçek parayla oynama.")

mtime = db.stat().st_mtime


@st.cache_data(show_spinner="Tahminler hesaplanıyor...")
def get_predictions(db_path: str, _mtime: float, half_life, w_market, min_edge, kelly_frac, prob,
                    snap_key=None, _snap=None):
    return predict.predict_fixtures(db_path, half_life=half_life, w_market=w_market,
                                    min_edge=min_edge, kelly_frac=kelly_frac, prob=prob, snap=_snap)


@st.cache_data
def get_backtest(db_path: str, _mtime: float):
    with data.connect(db_path) as con:
        try:
            df = pd.read_sql("SELECT * FROM backtest", con, parse_dates=["date"])
        except Exception:
            return pd.DataFrame()
    return df


@st.cache_data(show_spinner="Takım güçleri hesaplanıyor...")
def get_ratings(db_path: str, _mtime: float, league: str, half_life: float):
    m = data.load_matches(db_path, leagues=[league])
    models = fit_league_models(m, half_life=half_life)
    return models[league].ratings() if league in models else pd.DataFrame()


@st.cache_resource(show_spinner="Modeller hazırlanıyor...")
def get_models(db_path: str, _mtime: float):
    return fit_league_models(data.load_matches(db_path), half_life=365.0)


def compute_scan():
    """Eşleşen iç lig maçları için tüm marketlerin fiyatı (iddaa canlı verisi yoksa boş)."""
    if pred_iddaa is None or snap is None or snap.markets.empty:
        return pd.DataFrame()
    try:
        return mk_mod.scan(pred_iddaa, snap, get_models(str(db), mtime))
    except Exception as exc:
        st.caption(f"Market taraması yapılamadı: {type(exc).__name__}")
        return pd.DataFrame()


tab_km, tab_fx, tab_kp, tab_mk, tab_kr, tab_bt, tab_rt = st.tabs(["Kupon Merkezi", "Yaklaşan maçlar", "Kupon (değer)", "Tüm bahisler", "Karne", "Backtest", "Takım güçleri"])
pred_iddaa = None
snap = None


# ----------------------------------------------------------- yaklaşan maçlar
with tab_fx:
    _s0 = iddaa.get_snapshot()
    _key = str(_s0.fetched_at) if _s0.ok else None
    pred = get_predictions(str(db), mtime, half_life, w_market, min_edge, kelly_frac, prob,
                           _key, _s0 if _s0.ok else None)
    if pred.empty:
        st.caption("Bu günlerde lig fikstürü yok; iddaa'daki UEFA maçları gösteriliyor.")
    if True:
        # ---- iddaa canlı oranları (resmî olmayan kaynak; her zaman durumu gösterilir)
        c_a, c_b = st.columns([3, 1])
        if c_b.button("iddaa'yı yenile"):
            snap = iddaa.get_snapshot(force=True)
        else:
            snap = iddaa.get_snapshot()
        if snap.ok:
            age = snap.age_seconds / 60
            msg = (f"iddaa: {len(snap.events)} maçın 1X2 oranı alındı · {age:.0f} dk önce çekildi "
                   f"({snap.fetched_at:%H:%M} UTC)")
            (c_a.success if age <= 5 else c_a.warning)(msg + ("" if age <= 5 else " — ESKİ olabilir"))
            if snap.n_rejected:
                c_a.caption(f"{snap.n_rejected} maç doğrulamayı geçemediği için gösterilmedi.")
            if not pred.empty:
                pred = iddaa.attach_iddaa(pred, snap, min_edge, kelly_frac)
            try:  # UEFA kupaları: Elo+piyasa modeli (iç lig modelinin kapsamadığı maçlar)
                up = elo.uefa_predictions(snap, elo.current_ratings(), elo.EloParams.load(),
                                          min_edge + 0.02, kelly_frac)
                if not up.empty:
                    pred = (pd.concat([pred, up], ignore_index=True) if not pred.empty else up
                            ).sort_values("date").reset_index(drop=True)
                    c_a.caption(f"{len(up)} UEFA kupası maçı Elo+piyasa modeliyle eklendi "
                                "(bu model geçmişte test edilemedi, edge eşiği +2 puan yüksek).")
            except Exception as exc:
                c_a.caption(f"UEFA/Elo modeli kullanılamadı: {type(exc).__name__}")
        else:
            c_a.error(f"iddaa oranı ALINAMADI ({snap.error}). Aşağıdaki oranlar iddaa DEĞİL, "
                      "football-data kaynaklı (yurt dışı bahisçi) oranlardır.")
        if pred.empty:
            st.info("Yaklaşan maç bulunamadı (ne lig fikstürü ne iddaa'da UEFA maçı).")
        if not pred.empty and "iddaa_home" in pred.columns:
            with st.expander("iddaa eşleşme kontrolü (yanlış eşleşme var mı?)"):
                chk = pred[pred["iddaa_home"].notna()][["date", "home", "away", "iddaa_home", "iddaa_away",
                                                         "match_score"]].copy()
                chk["date"] = chk["date"].dt.strftime("%d.%m")
                st.caption(f"{len(chk)}/{len(pred)} maç eşleşti. Soldaki adlar bizim veri, "
                           "sağdakiler iddaa'daki adlar; aynı maç değilse bana söyle.")
                st.dataframe(chk, hide_index=True, width='stretch')
        pred_iddaa = pred if (snap.ok and not pred.empty) else None
        if not pred.empty:
            has_iddaa = "iddaa_h" in pred.columns and pred["iddaa_h"].notna().any()
            only_value = st.checkbox("Sadece value bet'ler", value=False)
            vcol = "iddaa_value" if has_iddaa else "value"
            view = pred[pred.get(vcol, False) == True] if only_value else pred  # noqa: E712
            if has_iddaa:
                view = view[view["iddaa_h"].notna()] if only_value else view
            st.caption(f"{len(view)} maç · value = model olasılığı × oran − 1 ≥ {min_edge:.1%}"
                       + (" · 'İddaa' sütunları canlı iddaa oranıdır; eşleşmeyen maçta boştur" if has_iddaa else ""))
            out = view.copy()
            if "s_h" in out.columns:  # Stack kullanılan satırlarda gösterilen olasılık = Stack olasılığı
                mk = out["model_kullanilan"] == "Stack"
                for a_, b_ in (("p_h", "s_h"), ("p_d", "s_d"), ("p_a", "s_a")):
                    out.loc[mk, a_] = out.loc[mk, b_]
            out["date"] = out["date"].dt.strftime("%d.%m %a")
            if "kelly" in out:
                out["stake"] = (out["kelly"] * bankroll).round(0)
            if has_iddaa:
                out["stake"] = (out["iddaa_kelly"] * bankroll).round(0)
            cols = [c for c in ["date", "league", "home", "away", "p_h", "p_d", "p_a", "m_h", "m_d", "m_a",
                                "p_over25", "p_btts", "iddaa_h", "iddaa_d", "iddaa_a", "iddaa_pick",
                                "iddaa_odds", "iddaa_edge", "pick", "pick_odds", "edge", "stake",
                                "model_kullanilan", "bilinen_takim"]
                    if c in out.columns]
            pct = {c: st.column_config.NumberColumn(format="%.1f%%") for c in
                   ["p_h", "p_d", "p_a", "m_h", "m_d", "m_a", "p_over25", "p_btts", "edge", "iddaa_edge"] if c in cols}
            for c in pct:
                out[c] = out[c] * 100
            st.dataframe(out[cols], width='stretch', hide_index=True, column_config={
                **pct,
                "p_h": st.column_config.NumberColumn("Model 1", format="%.1f%%"),
                "p_d": st.column_config.NumberColumn("Model X", format="%.1f%%"),
                "p_a": st.column_config.NumberColumn("Model 2", format="%.1f%%"),
                "m_h": st.column_config.NumberColumn("Piyasa 1", format="%.1f%%"),
                "m_d": st.column_config.NumberColumn("Piyasa X", format="%.1f%%"),
                "m_a": st.column_config.NumberColumn("Piyasa 2", format="%.1f%%"),
                "p_over25": st.column_config.NumberColumn("2.5 Üst", format="%.1f%%"),
                "p_btts": st.column_config.NumberColumn("KG Var", format="%.1f%%"),
                "edge": st.column_config.NumberColumn("Edge (yurt dışı oran)", format="%.1f%%"),
                "iddaa_h": st.column_config.NumberColumn("İddaa 1", format="%.2f"),
                "iddaa_d": st.column_config.NumberColumn("İddaa X", format="%.2f"),
                "iddaa_a": st.column_config.NumberColumn("İddaa 2", format="%.2f"),
                "iddaa_pick": st.column_config.TextColumn("İddaa seçim"),
                "iddaa_odds": st.column_config.NumberColumn("İddaa oran", format="%.2f"),
                "iddaa_edge": st.column_config.NumberColumn("İddaa Edge", format="%.1f%%"),
                "pick_odds": st.column_config.NumberColumn("Oran", format="%.2f"),
                "stake": st.column_config.NumberColumn("Önerilen stake"),
                "bilinen_takim": st.column_config.CheckboxColumn("Takımlar tanıdık"),
            })
            st.warning("Büyük 'edge' çoğu zaman modelin hatasıdır (sakatlık, kadro, motivasyon modelde yok). "
                       "Backtest sekmesinde CLV pozitif çıkmadıkça bu listeye güvenme.")

# ------------------------------------------------------------------ backtest
with tab_bt:
    bt = get_backtest(str(db), mtime)
    if bt.empty:
        st.info("Backtest sonucu yok. Çalıştır: `python -m tahmin backtest`")
    else:
        lgs = sorted(bt["league"].unique())
        lg = st.selectbox("Lig", ["Tümü"] + lgs, format_func=lambda x: LEAGUES.get(x, x))
        sub = bt if lg == "Tümü" else bt[bt["league"] == lg]
        table, stats = bt_mod.evaluate(sub)
        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader("Olasılık kalitesi")
            st.dataframe(table.round(4), hide_index=True, width='stretch')
        with c2:
            for label, stt in [("Dixon-Coles", stats)] + ([("Stack", stats["stack"])] if "stack" in stats else []):
                lo = stt["ll_diff"] - 1.96 * stt["ll_diff_se"]
                hi = stt["ll_diff"] + 1.96 * stt["ll_diff_se"]
                st.metric(f"{label} − kapanış piyasası (log-loss)", f"{stt['ll_diff']:+.4f}",
                          help="Negatif = model piyasadan iyi. Piyasayı yenmek zordur.")
                st.caption(f"%95 GA: {lo:+.4f} .. {hi:+.4f}  ·  n = {stt['n']}")

        st.subheader("Bahis simülasyonu")
        bets, s = bt_mod.simulate_bets(sub, min_edge=min_edge, w_market=w_market,
                                       kelly_frac=kelly_frac, prob=prob)
        if bets.empty:
            st.info("Bu ayarlarla hiç bahis oluşmadı. Min. edge'i düşür.")
        else:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Bahis sayısı", s["n_bets"])
            m2.metric("ROI", f"{s['roi']:+.1%}", help=f"%95 GA {s['roi_lo']:+.1%} .. {s['roi_hi']:+.1%}")
            m3.metric("Ort. CLV", "–" if pd.isna(s["avg_clv"]) else f"{s['avg_clv']:+.1%}",
                      help="Oynadığın oran / kapanış oranı − 1 (aynı bahisçinin açılış ve kapanışı). "
                           "Kalıcı pozitif CLV gerçek edge'in en güvenilir işareti.")
            m4.metric("Maks. düşüş", f"{s['max_drawdown']:.0%}")
            m5.metric("Kelly bankroll", f"{s['bankroll_end']:.0f}", help="Başlangıç 100")
            st.caption(f"ROI %95 güven aralığı: {s['roi_lo']:+.1%} .. {s['roi_hi']:+.1%}. "
                       "Aralık 0'ı içeriyorsa kâr/zarar şanstan ayırt edilemez. "
                       f"CLV {s['n_clv']} bahiste hesaplandı.")
            curve = bets.assign(birikimli_kar=bets["profit"].cumsum()).set_index("date")["birikimli_kar"]
            st.line_chart(curve)
            st.line_chart(bets.set_index("date")["bankroll"])

        with st.expander("Parametre taraması (harman × min edge)"):
            sw = bt_mod.sweep(sub, prob=prob)
            st.dataframe(sw[["harman_w", "min_edge", "n_bets", "roi", "roi_lo", "roi_hi", "avg_clv",
                             "max_drawdown"]].round(3), hide_index=True, width='stretch')
            st.caption("Çok kombinasyon deneyip en iyisini seçmek overfit'tir. "
                       "Seçtiğin ayarı backtest dışındaki yeni sezonda doğrula.")

# ------------------------------------------------------------ takım güçleri
with tab_rt:
    matches = data.load_matches(str(db))
    lgs = sorted(matches["league"].unique()) if not matches.empty else []
    if not lgs:
        st.info("Maç verisi yok.")
    else:
        lg = st.selectbox("Lig", lgs, key="rt_lg", format_func=lambda x: LEAGUES.get(x, x))
        r = get_ratings(str(db), mtime, lg, half_life)
        if r.empty:
            st.info("Bu lig için yeterli veri yok.")
        else:
            st.dataframe(r.round(3), hide_index=True, width='stretch')
            st.bar_chart(r.set_index("takim")["genel"])
            st.caption("hucum: atılan gol gücü · savunma: yüksek = az gol yer · genel = toplam.")


@st.cache_data(ttl=600, show_spinner=False)
def load_profile_ledger():
    return profile_ledger.load()


# ---------------------------------------------------------------- kupon merkezi (risk profilleri)
with tab_km:
    st.caption("Her risk seviyesi için bugünün en iyi mevcut kuponu. Olasılık = model %50 + marjsız piyasa %50 "
               "(piyasadan sapma payı: basit marketlerde 5, diğer tam maç marketlerinde 3, yarı marketlerinde 2 puan). "
               "iddaa'daki tüm fiyatlanabilen bahis türleri taranır; korner/kart skordan türetilemediği için yok. **DEĞER**: bizim olasılığımızla beklenen değer > %3. "
               "**RİSK PAYI**: oynanabilir ama uzun vadede kaybettirmesi beklenir. Kâr garantisi yoktur.")
    budget = st.number_input("Bütçen (TL)", 50.0, 10_000_000.0, 1000.0, 50.0,
                             help="Stake'ler bütçenin küçük bir yüzdesidir; tüm profillerin toplamı en fazla %5.")
    if pred_iddaa is None or snap is None or snap.markets.empty:
        st.info("Canlı iddaa verisi yok; kupon kurulamıyor.")
    else:
        scan_all = compute_scan()
        st.subheader("Keskin piyasaya göre değer (en güvenilir sinyal)")
        st.caption("iddaa oranı, keskin piyasanın (Betfair bahis borsası; varsa Pinnacle) marjsız (adil) oranından YÜKSEK olan seçimler. "
                   "Kendi modelimize dayanmaz; uzun vadede kazandırdığı akademik olarak gösterilmiş tek yöntem budur. "
                   "Keskin oranlar football-data'dan gelir ve birkaç saat eski olabilir: oynamadan önce oranın hâlâ "
                   "'Adil oran'ın üstünde olduğunu kontrol et. UEFA maçları bu kaynakta yok.")
        sv = profiles.sharp_values(scan_all, 0.02)
        if sv.empty:
            st.info("Şu an iddaa'nın keskin piyasadan pahalı fiyatladığı bir seçim yok (en sık sonuç budur).")
        else:
            x = sv[["mac", "bahis", "secim", "oran", "adil_oran", "blend_p", "blend_edge", "kickoff"]].copy()
            x["blend_p"] *= 100
            x["blend_edge"] *= 100
            x["kickoff"] = (pd.to_datetime(x["kickoff"], errors="coerce") + pd.Timedelta(hours=3)).dt.strftime("%d.%m %H:%M")
            st.dataframe(x, hide_index=True, width="stretch", column_config={
                "mac": "Maç", "bahis": "Bahis", "secim": "Seçim", "kickoff": "Başlama (TR)",
                "oran": st.column_config.NumberColumn("iddaa", format="%.2f"),
                "adil_oran": st.column_config.NumberColumn("Adil oran", format="%.2f"),
                "blend_p": st.column_config.NumberColumn("Olasılık", format="%.0f%%"),
                "blend_edge": st.column_config.NumberColumn("Değer", format="%+.1f%%")})
        st.divider()
        res = profiles.build_all(scan_all, budget)
        tot = sum(c.get("stake", 0) for c in res)
        st.metric("Bugün toplam riske atılan", f"{tot:,.0f} TL", f"bütçenin %{tot / budget * 100:.1f}'i", delta_color="off")
        for c in res:
            pr = c["profil"]
            with st.container(border=True):
                st.markdown(f"**{pr.ad}** · {pr.aciklama}")
                if not c["n"]:
                    st.write("Bugün bu profile uyan kombinasyon yok.")
                    continue
                tag = "🟢 DEĞER" if c["etiket"] == "DEĞER" else "🟠 RİSK PAYI"
                sh = c["legs"][["mac", "bahis", "secim", "oran", "blend_p", "kaynak", "tur", "kickoff"]].copy()
                sh["blend_p"] *= 100
                sh["kickoff"] = (pd.to_datetime(sh["kickoff"], errors="coerce") + pd.Timedelta(hours=3)).dt.strftime("%d.%m %H:%M")
                st.dataframe(sh, hide_index=True, width="stretch", column_config={
                    "mac": "Maç", "bahis": "Bahis türü", "secim": "Seçim", "kickoff": "Başlama (TR)", "tur": "Market sınıfı", "kaynak": "Olasılık kaynağı",
                    "oran": st.column_config.NumberColumn("Oran", format="%.2f"),
                    "blend_p": st.column_config.NumberColumn("Olasılık", format="%.0f%%")})
                a1, a2, a3 = st.columns(3)
                a1.metric("Toplam oran", f"{c['odds']:.2f}")
                a2.metric("Tutma olasılığı", f"%{c['p'] * 100:.1f}")
                a3.metric("Etiket", tag)
                b1, b2, b3 = st.columns(3)
                b1.metric("Stake", f"{c['stake']:,.0f} TL")
                b2.metric("Tutarsa", f"{c['kazanc']:,.0f} TL")
                b3.metric("Beklenen sonuç", f"{c['beklenen']:+,.1f} TL",
                          help=f"Piyasa haklıysa: {c['beklenen_piyasa']:+,.1f} TL (EV %{c['ev_piyasa'] * 100:+.1f})")
    st.divider()
    st.subheader("Profil karnesi (kağıt üzerinde, gerçek sonuçlarla)")
    st.caption("Her gün her profilin kuponu maçlar başlamadan bir kez kaydedilir ve sonradan değiştirilmez. "
               "Hangi profilin gerçekten işe yaradığını bu tablo gösterir; 50+ kupon olmadan karar verme.")
    try:
        rep = profile_ledger.report(load_profile_ledger())
        rep = rep.assign(tutma=rep["tutma"] * 100, beklenen_tutma=rep["beklenen_tutma"] * 100,
                         roi=rep["roi"] * 100, beklenen_roi_piyasa=rep["beklenen_roi_piyasa"] * 100)
        st.dataframe(rep, hide_index=True, width="stretch", column_config={
            "profil": "Profil", "kupon": "Kupon", "sonuclanan": "Sonuçlanan", "tutan": "Tutan",
            "tutma": st.column_config.NumberColumn("Tutma", format="%.0f%%"),
            "beklenen_tutma": st.column_config.NumberColumn("Beklenen tutma", format="%.0f%%"),
            "roi": st.column_config.NumberColumn("ROI", format="%+.1f%%"),
            "beklenen_roi_piyasa": st.column_config.NumberColumn("Piyasa beklentisi", format="%+.1f%%")})
    except Exception as exc:
        st.caption(f"Profil defteri okunamadı: {type(exc).__name__}")

# ----------------------------------------------------------------- kupon (değer)
with tab_kp:
    if pred_iddaa is None or "iddaa_edge" not in pred_iddaa.columns:
        st.info("Kupon için canlı iddaa oranı gerekiyor; şu an alınamadı.")
    else:
        legs_n = st.radio("En fazla kaç maç?", [1, 2, 3], index=1, horizontal=True,
                          help="Her ek maç iddaa'nın ~%20 marjını tekrar öder; az maç = daha az kayıp.")
        c = coupon.build_coupon(pred_iddaa, legs_n, min_edge, bankroll=bankroll, kelly_frac=kelly_frac)
        if c["n"] == 0:
            st.warning("Şu an uygun value bacak yok, kupon önerilmiyor. Zorla kupon yapmak zararı garantiler.")
        else:
            show = c["legs"][["date", "league", "home", "away", "secim", "iddaa_odds", "pick_p",
                              "iddaa_edge"]].copy()
            show["date"] = show["date"].dt.strftime("%d.%m %a")
            show["pick_p"] *= 100
            show["iddaa_edge"] *= 100
            st.dataframe(show, hide_index=True, width="stretch", column_config={
                "iddaa_odds": st.column_config.NumberColumn("Oran", format="%.2f"),
                "pick_p": st.column_config.NumberColumn("Model olasılığı", format="%.0f%%"),
                "iddaa_edge": st.column_config.NumberColumn("Edge", format="%+.1f%%")})
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Toplam oran", f"{c['odds']:.2f}")
            k2.metric("Birleşik olasılık", f"%{c['p'] * 100:.1f}")
            k3.metric("Beklenen değer", f"%{c['ev'] * 100:+.1f}")
            k4.metric("Önerilen stake", f"{c['stake']:.0f}")
        st.caption("Beklenen değer, maçların bağımsız olduğu ve model olasılıklarının doğru olduğu varsayımıyla "
                   "hesaplanır. Model henüz piyasayı yendiğini kanıtlamadı (Backtest sekmesine bak). "
                   "%20 üstü edge'ler 'şüpheli' sayılıp kupondan çıkarılır. Kurallar: en fazla 2 bacak, toplam oran ≤10, "
                   "bacak başına olasılık ≥%35; testsiz kaynaklarda (UEFA, ek ligler) 1X2 için edge ≥%8, "
                   "yan marketlerde ≥%10.")

        st.divider()
        st.subheader("Karma kupon (yan marketler dahil)")
        st.caption("1X2 bacaklarına ek olarak alt/üst, karşılıklı gol, çifte şans, handikap gibi tam maç marketleri de "
                   "aday olur. Yan marketlerde olasılık = modelin %50'si + marjsız piyasanın %50'si (model orada "
                   "piyasayı yendiğini kanıtlamadı), yarı marketleri hariç, bir maçtan en fazla 1 bacak.")
        scan_k = compute_scan()
        mc = coupon.build_mixed_coupon(pred_iddaa, scan_k, legs_n, min_edge, bankroll=bankroll, kelly_frac=kelly_frac)
        if mc["n"] == 0:
            st.warning("Karma listede de uygun bacak yok. Kupon önerilmiyor.")
        else:
            sh = mc["legs"][["date", "league", "mac", "market", "secim", "oran", "p", "edge", "kaynak"]].copy()
            sh["date"] = pd.to_datetime(sh["date"]).dt.strftime("%d.%m %a")
            sh["p"] *= 100
            sh["edge"] *= 100
            st.dataframe(sh, hide_index=True, width="stretch", column_config={
                "mac": "Maç", "market": "Bahis türü", "oran": st.column_config.NumberColumn("Oran", format="%.2f"),
                "p": st.column_config.NumberColumn("Olasılık", format="%.0f%%"),
                "edge": st.column_config.NumberColumn("Edge", format="%+.1f%%"), "kaynak": "Kaynak"})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Toplam oran", f"{mc['odds']:.2f}")
            m2.metric("Birleşik olasılık", f"%{mc['p'] * 100:.1f}")
            m3.metric("Beklenen değer", f"%{mc['ev'] * 100:+.1f}")
            m4.metric("Önerilen stake", f"{mc['stake']:.0f}")

# ---------------------------------------------------------------- tüm bahisler
with tab_mk:
    st.caption("iddaa'nın bu maç için sunduğu TÜM bahis türleri, modelin olasılığıyla karşılaştırılır. "
               "Tam maç marketleri Dixon-Coles skor dağılımından, yarı marketleri 'goller yarılara %45/%55 bölünür' "
               "varsayımıyla YAKLAŞIK hesaplanır. 1X2 dışındaki marketler geçmişte test edilmedi.")
    if pred_iddaa is None or snap is None or snap.markets.empty:
        st.info("Canlı iddaa verisi alınamadı veya eşleşen maç yok.")
    else:
        scan = compute_scan()
        if scan.empty:
            st.info("Modelin kapsadığı ve iddaa'da bulunan maç yok.")
        else:
            macs = list(dict.fromkeys(scan["mac"]))
            sel = st.selectbox("Maç", macs)
            t = scan[scan["mac"] == sel].copy()
            only_priced = st.checkbox("Sadece modelin fiyatlayabildiği", value=True)
            if only_priced:
                t = t[t["model_p"].notna()]
            t["model_p"] = (t["model_p"] * 100).round(1)
            t["edge"] = (t["edge"] * 100).round(1)
            t = t.sort_values("edge", ascending=False)
            st.dataframe(t[["market", "secim", "oran", "model_p", "edge", "guven"]], hide_index=True,
                         width="stretch", column_config={
                             "market": "Bahis türü", "secim": "Seçim",
                             "oran": st.column_config.NumberColumn("Oran", format="%.2f"),
                             "model_p": st.column_config.NumberColumn("Model %", format="%.1f"),
                             "edge": st.column_config.NumberColumn("Edge %", format="%+.1f"),
                             "guven": "Güven"})
            with st.expander("Tüm maçlar: en yüksek edge'ler (modelin ≥%25 verdiği, edge %35'ten küçük)"):
                top = scan[scan["model_p"].notna() & (scan["model_p"] >= 0.25) & (scan["edge"] <= 0.35)]
                top = top.sort_values("edge", ascending=False).head(25).copy()
                top["model_p"] = (top["model_p"] * 100).round(1)
                top["edge"] = (top["edge"] * 100).round(1)
                st.dataframe(top[["mac", "market", "secim", "oran", "model_p", "edge", "guven"]],
                             hide_index=True, width="stretch")
            st.warning("Edge pozitif görünmesi 'değerli' demek değildir: iddaa'nın yan marketlerdeki marjı yüksektir "
                       "ve model bu marketlerde piyasayı yendiğini kanıtlamadı.")

# ------------------------------------------------------------------ karne
with tab_kr:
    st.caption("Sistem, sen oynasan da oynamasan da her gün kendi tahminlerini ve kuponunu kaydeder, "
               "maç bitince sonuçlandırır. Kayıtlar maç başlamadan önce yazılır, sonradan değiştirilmez.")
    led = paper.load_ledger()
    (st.success if paper._state["persistent"] else st.error)(
        "Defter depolaması: " + paper._state["note"])
    rep = paper.report(led)
    st.text(paper.format_report(rep))
    if rep.get("coupons") is not None:
        st.subheader("Kuponlar")
        cdf = rep["coupons"].copy()
        cdf["p_beklenen"] = (cdf["p_beklenen"] * 100).round(1)
        st.dataframe(cdf, hide_index=True, width="stretch")
    if "ll_diff" in rep:
        lo, hi = rep["ll_diff"] - 1.96 * rep["ll_diff_se"], rep["ll_diff"] + 1.96 * rep["ll_diff_se"]
        verdict = ("Model piyasadan İSTATİSTİKSEL OLARAK daha iyi" if hi < 0 else
                   "Model piyasadan istatistiksel olarak daha KÖTÜ" if lo > 0 else
                   "Henüz fark anlamlı değil (örneklem küçük)")
        st.info(f"{verdict}: log-loss farkı {rep['ll_diff']:+.4f} (%95 GA {lo:+.4f} .. {hi:+.4f}), "
                f"{rep['n_cmp']} maç.")
    if not led.empty:
        with st.expander("Tüm kayıtlar"):
            st.dataframe(led.sort_values("date", ascending=False), hide_index=True, width="stretch")


