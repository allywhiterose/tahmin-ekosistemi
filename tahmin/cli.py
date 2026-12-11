"""Komut satırı: python -m tahmin <update|backtest|predict|demo>."""
from __future__ import annotations

import argparse

import pandas as pd

from . import backtest as bt_mod
from . import coupon, data, predict, synth
from .config import DEFAULT_DB, DEFAULT_LEAGUES, DEMO_DB, LEAGUES, last_seasons

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def _leagues(s: str | None) -> list[str]:
    return [x.strip() for x in s.split(",")] if s else DEFAULT_LEAGUES


def cmd_update(a):
    seasons = last_seasons(a.seasons)
    print(f"Veri indiriliyor: {_leagues(a.leagues)} / {seasons}")
    total = data.update_all(_leagues(a.leagues), seasons, a.db)
    print(f"Toplam {total} maç. DB: {a.db}")


def _report_backtest(bt: pd.DataFrame, a) -> None:
    def verdict(st):
        lo, hi = st["ll_diff"] - 1.96 * st["ll_diff_se"], st["ll_diff"] + 1.96 * st["ll_diff_se"]
        txt = ("piyasadan İSTATİSTİKSEL OLARAK daha iyi" if hi < 0 else
               "piyasadan istatistiksel olarak daha KÖTÜ" if lo > 0 else "farkı anlamlı değil")
        return f"{st['ll_diff']:+.4f} (%95 GA {lo:+.4f} .. {hi:+.4f}) -> {txt}"

    table, stats = bt_mod.evaluate(bt)
    print("\n=== Olasılık kalitesi (düşük = iyi) ===")
    print(table.round(4).to_string(index=False))
    print(f"\nDixon-Coles - kapanış piyasası log-loss farkı: {verdict(stats)}")
    if "stack" in stats:
        print(f"Stack - kapanış piyasası log-loss farkı:        {verdict(stats['stack'])}")

    cols = ["harman_w", "min_edge", "n_bets", "roi", "roi_lo", "roi_hi", "avg_clv", "n_clv", "max_drawdown"]
    has_stack = "stack" in stats
    for lg in sorted(bt["league"].unique()):
        sub = bt[bt["league"] == lg]
        t, s = bt_mod.evaluate(sub)
        ll = dict(zip(t["yontem"], t["logloss"]))
        line = (f"\n=== {lg}: DC {ll['Dixon-Coles']:.4f}"
                + (f" | Stack {ll['Stack (piyasa+düzeltme)']:.4f}" if "Stack (piyasa+düzeltme)" in ll else "")
                + f" | kapanış piyasası {ll['Piyasa (kapanış)']:.4f} ===")
        print(line)
        print("Bahis simülasyonu (1 birim sabit bahis; ROI = bahis başına getiri)")
        sw = bt_mod.sweep(sub, edges=(0.03, 0.05), blends=(0.0, 0.5))
        sw.insert(0, "model", "DC")
        parts = [sw]
        if has_stack:
            sw2 = bt_mod.sweep(sub, edges=(0.0, 0.02, 0.05), blends=(0.0,), prob="stack")
            sw2.insert(0, "model", "Stack")
            parts.append(sw2)
        print(pd.concat(parts)[["model"] + cols].round(3).to_string(index=False))
    print("\nNot: ROI güven aralığı (roi_lo..roi_hi) 0'ı içeriyorsa sonuç şanstan ayırt edilemez. "
          "avg_clv > 0 ve kalıcıysa asıl işaret odur (n_clv = CLV'si hesaplanabilen bahis sayısı).")


def cmd_backtest(a):
    matches = data.load_matches(a.db, leagues=_leagues(a.leagues) if a.leagues else None)
    if matches.empty:
        raise SystemExit("DB boş. Önce: python -m tahmin update")
    bt = bt_mod.run_backtest(matches, _leagues(a.leagues) if a.leagues else None,
                             a.test_seasons, a.refit_days, a.half_life)
    if bt.empty:
        raise SystemExit("Backtest sonucu boş (yeterli sezon yok).")
    out = bt.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    with data.connect(a.db) as con:
        out.to_sql("backtest", con, if_exists="replace", index=False)
    _report_backtest(bt, a)


def cmd_predict(a):
    df = predict.predict_fixtures(a.db, _leagues(a.leagues) if a.leagues else None,
                                  half_life=a.half_life, w_market=a.blend, min_edge=a.min_edge,
                                  prob=a.prob)
    if df.empty:
        raise SystemExit("Yaklaşan maç yok. Önce: python -m tahmin update")
    show = df[df.get("value", False) == True] if a.only_value else df  # noqa: E712
    cols = [c for c in ["date", "league", "home", "away", "p_h", "p_d", "p_a", "pick", "pick_odds",
                        "edge", "kelly", "model_kullanilan"] if c in show.columns]
    print(show[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def _dump_markets():
    """iddaa'daki TÜM market türlerini ve örnek bir maçın bütün oranlarını loga yazar (yapıyı öğrenmek için)."""
    import collections
    from . import iddaa
    cfg = iddaa._data(iddaa._get_json("get_market_config"))
    ms = cfg.get("m", {}) if isinstance(cfg, dict) else {}
    print(f"[pazar] config anahtarları: {list(cfg)[:12] if isinstance(cfg, dict) else type(cfg)} | market sayısı: {len(ms)}")
    for k, v in list(ms.items())[:3]:
        print(f"[pazar] ham örnek {k}: {str(v)[:400]}")
    names = [f"{k}={(v.get('n') if isinstance(v, dict) else v)}" for k, v in ms.items()]
    chunk = ""
    for n in names:
        if len(chunk) + len(n) > 900:
            print("[pazar] adlar:", chunk)
            chunk = ""
        chunk += n + " | "
    print("[pazar] adlar:", chunk)
    ev = iddaa._data(iddaa._get_json("events", {"st": 1, "type": 0, "version": 0})).get("events", [])
    cnt = collections.Counter()
    for e in ev:
        for m in e.get("m", []) or []:
            cnt[f"{m.get('t')}_{m.get('st')}"] += 1
    top = ", ".join(f"{k}:{(ms.get(k) or {}).get('n') if isinstance(ms.get(k), dict) else '?'}x{c}" for k, c in cnt.most_common(60))
    print(f"[pazar] bültendeki {len(ev)} maçta {len(cnt)} farklı market; en yaygın: {top}")
    pick = next((e for e in ev if "Manchester City" in str(e.get("an")) or "Manchester City" in str(e.get("hn"))), ev[0] if ev else None)
    if pick:
        print(f"[pazar] örnek maç: {pick.get('hn')} - {pick.get('an')} | {len(pick.get('m', []))} market")
        for m in pick.get("m", []):
            k = f"{m.get('t')}_{m.get('st')}"
            meta = ms.get(k)
            nm = meta.get("n") if isinstance(meta, dict) else meta
            outs = ", ".join(f"{o.get('n')}@{o.get('odd')}" for o in m.get("o", []))
            print(f"[pazar] {k} {nm} sov={m.get('sov')} | {outs}")


def cmd_iddaa(a):
    """iddaa erişim/yapı tanısı: sunucuda çalıştırılınca log'a ne geldiğini gösterir."""
    from . import iddaa
    try:
        _dump_markets()
    except Exception as exc:
        print("[pazar] hata:", type(exc).__name__, exc)
    snap = iddaa.fetch_snapshot()
    print(f"[iddaa] zaman={snap.fetched_at:%H:%M:%S}Z etkinlik={snap.n_events} "
          f"geçerli_1X2={len(snap.events)} reddedilen={snap.n_rejected} hata={snap.error}")
    for n in snap.notes[:10]:
        print("[iddaa] not:", n)
    if not snap.events.empty:
        print(snap.events.head(15).to_string(index=False))
    if snap.error or snap.events.empty:
        try:  # ham yapıyı göster (ayrıştırıcıyı düzeltmek için)
            ev = iddaa._get_json("events", {"st": 1, "type": 0, "version": 0})
            d = iddaa._data(ev)
            first = (d.get("events") or [None])[0] if isinstance(d, dict) else None
            print("[iddaa] ham events anahtarları:", list(d)[:10] if isinstance(d, dict) else type(d))
            print("[iddaa] ilk etkinlik:", str(first)[:1500])
            cfg = iddaa._data(iddaa._get_json("get_market_config"))
            ms = cfg.get("m", {}) if isinstance(cfg, dict) else {}
            print("[iddaa] market örnekleri:", [(k, v.get("n")) for k, v in list(ms.items())[:12]])
        except Exception as exc:
            print("[iddaa] ham veri çekilemedi:", type(exc).__name__, exc)


def cmd_kupon(a):
    from . import coupon, iddaa
    pred = predict.predict_fixtures(a.db, prob="stack", min_edge=a.min_edge)
    if pred.empty:
        raise SystemExit("[kupon] tahmin yok (fikstür/veri eksik)")
    snap = iddaa.get_snapshot(force=True)
    if not snap.ok:
        raise SystemExit(f"[kupon] iddaa verisi alınamadı: {snap.error}")
    pred = iddaa.attach_iddaa(pred, snap, a.min_edge)
    n_m = int(pred["iddaa_h"].notna().sum())
    print(f"[kupon] model {len(pred)} maç | iddaa eşleşen {n_m} | kaynak {snap.fetched_at:%H:%M}Z")
    for r in pred[pred["iddaa_h"].notna()].head(40).itertuples():
        print(f"[kupon] eşleşme {r.date:%d.%m} {r.home} - {r.away} <=> {r.iddaa_home} - {r.iddaa_away} "
              f"| model_kul={r.model_kullanilan} | iddaa {r.iddaa_h:.2f}/{r.iddaa_d:.2f}/{r.iddaa_a:.2f} "
              f"| en iyi {r.iddaa_pick} edge {r.iddaa_edge:+.3f}")
    c = coupon.build_coupon(pred, a.legs, a.min_edge)
    print("[kupon] === ÖNERİLEN KUPON ===")
    print(coupon.format_coupon(c))
    cand = coupon.candidate_legs(pred, a.min_edge)
    print(f"[kupon] aday value bacak sayısı: {len(cand)}")


def _with_uefa(pred, snap, min_edge, db=None):
    """Domestik tahminlerin yanına UEFA kupası (Elo+piyasa) tahminlerini ekler."""
    from . import elo
    try:
        up = elo.uefa_predictions(snap, elo.current_ratings(), elo.EloParams.load(), min_edge + 0.02)
        print(f"[gunluk] UEFA/Elo: {len(up)} maç tahmin edildi")
        return pd.concat([pred, up], ignore_index=True) if not pred.empty else up
    except Exception as exc:
        print(f"[gunluk] UEFA/Elo atlandı: {type(exc).__name__}: {exc}")
        try:  # ClubElo erişilemiyor: CL geçmişi (uefa.py) üzerinde Dixon-Coles + piyasa yedeği
            from . import uefa
            up = uefa.dc_predictions(snap, data.load_matches(db or DEFAULT_DB), min_edge + 0.02)
            print(f"[gunluk] UEFA yedek (DC+piyasa): {len(up)} maç tahmin edildi")
            return pd.concat([pred, up], ignore_index=True) if not pred.empty else up
        except Exception as exc2:
            print(f"[gunluk] UEFA yedek de atlandı: {type(exc2).__name__}: {exc2}")
        return pred


def _profiles_step(scan, matches):
    """Risk profili kuponları: kur, (günde bir kez) kağıt deftere yaz, sonuçlandır, karne yaz."""
    from datetime import datetime, timedelta, timezone
    from . import profile_ledger as pl, profiles
    try:
        pool = profiles.leg_pool(scan)
        if not pool.empty:
            print("[gunluk] olasılık kaynakları: " + ", ".join(f"{k} {v}" for k, v in pool["kaynak"].value_counts().items()))
        sv = profiles.sharp_values(scan, 0.02)
        print(f"[gunluk] KESKİN PİYASAYA GÖRE DEĞER (Pinnacle/Betfair borsası): {len(sv)} seçim")
        for r in sv.head(10).itertuples():
            print(f"[gunluk]   {r.mac} | {r.bahis} | {r.secim} @{r.oran:.2f} (adil {r.adil_oran:.2f}) | değer {r.blend_edge:+.1%}")
        res = profiles.build_all(scan, budget=1000.0)
        print("[gunluk] RİSK PROFİLLERİ (1000 TL örnek bütçe)")
        print("[gunluk] " + profiles.format_all(res, 1000.0).replace("\n", "\n[gunluk] "))
        led = pl.load()
        led, done = pl.settle(led, matches)
        day = (datetime.now(timezone.utc) + timedelta(hours=3)).strftime("%Y-%m-%d")
        led, n = pl.record(led, res, day)
        if n or done:
            pl.save(led)
        print(f"[gunluk] profil defteri: {n} yeni kupon, {done} bacak sonuçlandı, toplam {len(led)} bacak")
        print("[gunluk] " + pl.format_report(pl.report(led)).replace("\n", "\n[gunluk] "))
    except Exception as exc:
        print(f"[gunluk] profil adımı atlandı: {type(exc).__name__}: {exc}")


def cmd_gunluk(a):
    """Günlük döngü: sonuçlandır -> tahminleri kaydet -> kupon kur -> kaydet -> karne yaz."""
    from datetime import datetime, timedelta, timezone
    from . import iddaa, paper
    led = paper.load_ledger()
    print(f"[gunluk] depolama: {paper._state['note']} | mevcut kayıt: {len(led)}")
    matches = data.load_matches(a.db)
    led = paper.settle(led, matches)
    snap = iddaa.get_snapshot(force=True)
    print(f"[gunluk] iddaa: {'tamam' if snap.ok else 'ALINAMADI: ' + str(snap.error)}")
    pred = predict.predict_fixtures(a.db, prob="stack", min_edge=a.min_edge, snap=snap if snap.ok else None)
    if not pred.empty:
        print(f"[gunluk] lig maçı tahmini: {len(pred)} | " + ", ".join(f"{k} {v}" for k, v in pred["league"].value_counts().items()))
    if not pred.empty:
        from . import sharp
        srcs = pd.Series([(sharp.fair_from_row(r) or {}).get("src", "yok") for r in pred.to_dict("records")])
        print(f"[gunluk] fikstür keskin oran kaynağı ({len(pred)} maç): "
              + ", ".join(f"{k} {v}" for k, v in srcs.value_counts().items()))
    if snap.ok:
        if not pred.empty:
            pred = iddaa.attach_iddaa(pred, snap, a.min_edge)
        pred = _with_uefa(pred, snap, a.min_edge, a.db)
        try:  # tüm bahis türleri: doğrulama için en yüksek edge'leri logla
            from . import markets as mk_mod
            mods = predict.fit_league_models(data.load_matches(a.db), pd.Timestamp.today().normalize(), 365.0)
            scan = mk_mod.scan(pred, snap, mods)
            if not scan.empty:
                pr = scan[scan["model_p"].notna()]
                print(f"[gunluk] tüm marketler: {len(scan)} oran satırı, {len(pr)} tanesi fiyatlandı, "
                      f"{scan['mkey'].nunique()} farklı market, {scan['mac'].nunique()} maç")
                top = pr[(pr["model_p"] >= 0.25) & (pr["edge"] <= 0.35)].sort_values("edge", ascending=False).head(8)
                for r in top.itertuples():
                    print(f"[gunluk]   {r.mac} | {r.market} | {r.secim} @{r.oran:.2f} | model %{r.model_p*100:.0f} "
                          f"| edge {r.edge:+.3f} | güven {r.guven}")
                mc = coupon.build_mixed_coupon(pred, scan, a.legs, a.min_edge)
                print(f"[gunluk] karma kupon (yan marketler dahil): {mc['n']} bacak"
                      + (f", oran {mc['odds']:.2f}, EV {mc['ev']*100:+.1f}%" if mc["n"] else ""))
                for r in mc["legs"].itertuples():
                    print(f"[gunluk]   {r.mac} | {r.market} | {r.secim} @{r.oran:.2f} | p %{r.p*100:.0f} | edge {r.edge:+.3f}")
                _profiles_step(scan, matches)
            else:
                print("[gunluk] tüm marketler: fiyatlanacak eşleşen maç yok")
        except Exception as exc:
            print(f"[gunluk] market taraması atlandı: {type(exc).__name__}: {exc}")
    if pred.empty:
        print("[gunluk] tahmin yok (fikstür/veri eksik)")
    else:
        led = paper.record(led, pred)
        today = (datetime.now(timezone.utc) + timedelta(hours=3)).strftime("%Y-%m-%d")  # Türkiye günü
        if snap.ok:
            led, c = paper.make_daily_coupon(led, pred, today, a.legs, a.min_edge)
            print("[gunluk] bugünün kuponu:", "yeni kuruldu" if c else "yok / zaten vardı")
            if c:
                print(coupon.format_coupon(c).replace("\n", "\n[gunluk] "))
    paper.save_ledger(led)
    print("[gunluk] " + paper.format_report(paper.report(led)).replace("\n", "\n[gunluk] "))


def cmd_kornerkart(a):
    """Korner/kart verisi kapsamı, takım modeli testi ve iddaa'daki korner/kart marketleri."""
    from . import iddaa, kornerkart
    snap = iddaa.get_snapshot(force=True)
    print(f"[kk] iddaa: {'tamam' if snap.ok else 'ALINAMADI: ' + str(snap.error)}")
    kornerkart.run(data.load_matches(a.db), snap if snap.ok else None, log=lambda x: print(f"[kk] {x}"))


def cmd_elo(a):
    """ClubElo kalibrasyonu (iç ligde) + bugünkü UEFA maçları için tanı çıktısı."""
    from . import elo, iddaa
    matches = data.load_matches(a.db)
    params = elo.fit_params(matches) if not matches.empty else elo.EloParams()
    params.save()
    print(f"[elo] parametreler: {params}")
    snap = iddaa.get_snapshot(force=True)
    if not snap.ok:
        print(f"[elo] iddaa alınamadı: {snap.error}")
        return
    ev = snap.events[snap.events["competition"].map(elo.is_uefa_comp)]
    print(f"[elo] iddaa UEFA maçı: {len(ev)}")
    for e in ev.sort_values("start_utc").itertuples():
        print(f"[elo-iddaa] {e.start_utc:%d.%m %H:%M}Z {e.competition} | {e.home} - {e.away} | "
              f"{e.iddaa_h:.2f} / {e.iddaa_d:.2f} / {e.iddaa_a:.2f}")
    try:
        rat = elo.current_ratings()
    except Exception as exc:
        print(f"[elo] güncel ClubElo alınamadı: {type(exc).__name__}: {exc}")
        return
    print(f"[elo] güncel ClubElo: {len(rat)} kulüp")
    ix = elo.Index(rat)
    for e in ev.itertuples():
        fh, fa = ix.find(e.home), ix.find(e.away)
        print(f"[elo] {e.start_utc:%d.%m %H:%M} {e.competition} | {e.home} ({fh}) - {e.away} ({fa}) "
              f"| iddaa {e.iddaa_h:.2f}/{e.iddaa_d:.2f}/{e.iddaa_a:.2f}")
    up = elo.uefa_predictions(snap, rat, params, a.min_edge + 0.02)
    for r in up.itertuples():
        print(f"[elo] TAHMIN {r.home} - {r.away} | model %{r.p_h*100:.0f}/{r.p_d*100:.0f}/{r.p_a*100:.0f} "
              f"| piyasa %{r.m_h*100:.0f}/{r.m_d*100:.0f}/{r.m_a*100:.0f} | en iyi {r.iddaa_pick} "
              f"@{r.iddaa_odds:.2f} edge {r.iddaa_edge:+.3f}")


def cmd_demo(a):
    """İnternetsiz demo: E0 = adil piyasa, T1 = hatalı (sömürülebilir) açılış oranları."""
    print("Sentetik veri üretiliyor...")
    db = DEMO_DB
    if db.exists():
        db.unlink()
    m1, f1 = synth.generate("E0", n_seasons=4, seed=1, open_noise=0.0)
    m2, f2 = synth.generate("T1", n_seasons=4, seed=2, open_noise=0.10)
    data.save_matches(pd.concat([m1, m2]), db, replace=True)
    data.save_matches(pd.concat([f1, f2]), db, table="fixtures", replace=True)
    a.db = db
    a.leagues, a.test_seasons, a.refit_days, a.half_life = None, 2, 14, 365.0
    print("E0: piyasa adil (model yenememeli) | T1: açılış oranlarında hata var (model/CLV yakalamalı)")
    cmd_backtest(a)
    print(f"\nDemo DB: {db}\nDashboard: TAHMIN_DB={db} streamlit run dashboard.py")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tahmin", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=str(DEFAULT_DB))
    common.add_argument("--leagues", help=f"virgüllü kodlar, örn. E0,T1. Mevcut: {','.join(LEAGUES)}")

    p = sub.add_parser("update", parents=[common], help="verileri indir")
    p.add_argument("--seasons", type=int, default=6)
    p.set_defaults(fn=cmd_update)

    p = sub.add_parser("backtest", parents=[common], help="walk-forward backtest")
    p.add_argument("--test-seasons", type=int, default=2)
    p.add_argument("--refit-days", type=int, default=14)
    p.add_argument("--half-life", type=float, default=365.0)
    p.set_defaults(fn=cmd_backtest)

    p = sub.add_parser("predict", parents=[common], help="yaklaşan maç tahminleri")
    p.add_argument("--half-life", type=float, default=365.0)
    p.add_argument("--blend", type=float, default=0.5, help="piyasa harman ağırlığı 0..1")
    p.add_argument("--min-edge", type=float, default=0.03)
    p.add_argument("--only-value", action="store_true")
    p.add_argument("--prob", choices=["stack", "dc"], default="stack", help="kullanılacak model")
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("refresh", parents=[common], help="indir + backtest (sunucu için)")
    p.add_argument("--seasons", type=int, default=6)
    p.set_defaults(fn=lambda a: __import__("tahmin.refresh", fromlist=["refresh"]).refresh(
        a.db, _leagues(a.leagues), a.seasons))

    p = sub.add_parser("kupon", parents=[common], help="iddaa oranlarıyla kupon öner")
    p.add_argument("--legs", type=int, default=2)
    p.add_argument("--min-edge", type=float, default=0.03)
    p.set_defaults(fn=cmd_kupon)

    p = sub.add_parser("gunluk", parents=[common], help="paper trading: kaydet, sonuçlandır, karne")
    p.add_argument("--legs", type=int, default=2)
    p.add_argument("--min-edge", type=float, default=0.03)
    p.set_defaults(fn=cmd_gunluk)

    p = sub.add_parser("kornerkart", parents=[common], help="Korner/kart veri analizi")
    p.set_defaults(fn=cmd_kornerkart)
    p = sub.add_parser("elo", parents=[common], help="ClubElo kalibrasyonu + UEFA tanısı")
    p.add_argument("--min-edge", type=float, default=0.03)
    p.set_defaults(fn=cmd_elo)

    p = sub.add_parser("iddaa", help="iddaa bülten erişim tanısı")
    p.set_defaults(fn=cmd_iddaa)

    p = sub.add_parser("demo", help="sentetik veriyle uçtan uca demo")
    p.set_defaults(fn=cmd_demo)

    a = ap.parse_args(argv)
    a.fn(a)
