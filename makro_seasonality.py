"""Makro & Seasonality – eine Seite pro Waehrungspaar.

Oben die fundamentale Richtung aus dem Makro-Dashboard (macro_dashboard.py),
direkt darunter die Saisonalitaet desselben Paares fuer die naechsten 1-4 Wochen
(gleiche Rechenlogik wie im Seasonality Lab). Ein Paar auswaehlen -> beides
aktualisiert sich. Alles Weitere (Tagesplan komplett, Carry-Ampel, Daily Bias,
Detail-Tabs, alle 28 Paare) liegt eingeklappt darunter.

Abhaengigkeiten aus taco_web_app.py kommen als ``season_deps``-Dict, damit dieses
Modul die App nicht importieren muss (wie bei macro_dashboard.py).
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from math import comb

import numpy as np
import pandas as pd

try:
    import streamlit as st
except Exception:  # Tests ohne Streamlit
    st = None

# Index-Futures neben den 28 Paaren: Kurzname -> (Makro-Schluessel, MT5-Symbol, Yahoo-Symbol)
INDEX_MARKETS = {
    "NQ": ("Nasdaq 100", "US100", "^NDX"),
    "ES": ("S&P 500", "US500", "^GSPC"),
    "DAX": ("DAX", "GER40", "^GDAXI"),
}


def macro_key(choice: str) -> str:
    """Auswahl im Paar-Feld -> Schluessel in data["results"]."""
    return INDEX_MARKETS[choice][0] if choice in INDEX_MARKETS else choice


HORIZONS = {"1 Woche": 7, "2 Wochen": 14, "4 Wochen": 28}
LOOKBACKS = {"5 J": 5, "10 J": 10, "15 J": 15, "20 J": 20, "Max": None}
MIN_SEASON_YEARS = 5
HIT_LONG, HIT_SHORT = 60.0, 40.0          # Trefferquote fuer Saison-Bias (unvalidiert)
HIT_STRONG_LONG, HIT_STRONG_SHORT = 70.0, 30.0

_C = {"pos": "#22c55e", "neg": "#ef4444", "neu": "#94a3b8", "warn": "#eab308",
      "bg": "#0f1724", "border": "rgba(148,163,184,.18)", "text": "#e2e8f0", "muted": "#94a3b8"}


# ── Reine Berechnungen (ohne st.*) ───────────────────────────────────────────
def binom_p_two_sided(k: int, n: int) -> float | None:
    """Exakter zweiseitiger Binomialtest gegen 50 % (Muenzwurf)."""
    if n <= 0:
        return None
    probs = [comb(n, i) / 2 ** n for i in range(n + 1)]
    pk = probs[k]
    return float(min(1.0, sum(p for p in probs if p <= pk + 1e-12)))


def season_bias(returns: pd.Series) -> dict:
    """Richtung der Saison aus den Jahresrenditen (in %) des Fensters."""
    r = pd.Series(returns, dtype=float).dropna()
    n = int(len(r))
    if n < MIN_SEASON_YEARS:
        return {"label": "n/a", "strong": False, "n": n, "ups": int((r > 0).sum()), "hit": np.nan,
                "avg": r.mean() if n else np.nan, "median": r.median() if n else np.nan, "p": None,
                "reason": f"Nur {n} Jahre im Fenster – zu wenig für eine Aussage."}
    ups = int((r > 0).sum())
    hit = ups / n * 100
    avg, med = float(r.mean()), float(r.median())
    if hit >= HIT_LONG and med > 0:
        label, strong = "LONG", hit >= HIT_STRONG_LONG
    elif hit <= HIT_SHORT and med < 0:
        label, strong = "SHORT", hit <= HIT_STRONG_SHORT
    else:
        label, strong = "NEUTRAL", False
    return {"label": label, "strong": strong, "n": n, "ups": ups, "hit": hit, "avg": avg,
            "median": med, "p": binom_p_two_sided(ups, n), "reason": ""}


def _direction(label: str | None) -> str | None:
    return label if label in ("LONG", "SHORT") else None


def combine(macro_label: str | None, season_label: str | None) -> dict:
    """Ampel aus Makro-Fazit und Saison-Bias."""
    m, s = _direction(macro_label), _direction(season_label)
    if m and s and m == s:
        return {"state": "einig", "color": _C["pos"], "icon": "✅",
                "title": f"Makro & Saison einig: {m}",
                "text": f"Beide sprechen für {m}. Einstieg nur mit deinem H4/H1-Setup in diese Richtung."}
    if m and s:
        return {"state": "konflikt", "color": _C["neg"], "icon": "⚠️",
                "title": f"Widerspruch: Makro {m} · Saison {s}",
                "text": "Makro und Saison zeigen in verschiedene Richtungen – kleiner handeln oder auslassen."}
    if m:
        return {"state": "nur_makro", "color": _C["warn"], "icon": "➖",
                "title": f"Nur Makro gibt Richtung: {m}",
                "text": "Die Saison ist in diesem Zeitraum neutral – kein Rückenwind, aber auch kein Gegenwind."}
    if s:
        return {"state": "nur_saison", "color": _C["warn"], "icon": "➖",
                "title": f"Nur Saison gibt Richtung: {s}",
                "text": "Makro ist neutral/gemischt – Saison allein ist ein schwacher Filter."}
    return {"state": "neutral", "color": _C["neu"], "icon": "●", "title": "Keine klare Richtung",
            "text": "Weder Makro noch Saison zeigen eine eindeutige Richtung – Paar eher meiden."}


def window_markers(start: date, days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Fenster auf das Dummy-Jahr 2001 abbilden (wie im Seasonality Lab, ohne 29.02.)."""
    end = start + timedelta(days=days)

    def m(d: date) -> pd.Timestamp:
        day = 28 if (d.month == 2 and d.day == 29) else d.day
        return pd.Timestamp(year=2001, month=d.month, day=day)
    return m(start), m(end)


# ── Daten ────────────────────────────────────────────────────────────────────
def _load_mt5(symbol: str, sd: dict) -> tuple[pd.DataFrame | None, str]:
    try:
        raw, used, _fell_back = sd["load_price_data"](symbol, sd.get("price_source", "Pepperstone"))
        if raw is not None:
            df = sd["normalize_loader_ohlc"](raw)
            if df is not None and not df.empty:
                return df, used
    except Exception:
        pass
    return None, ""


def _usd_value(cur: str, sd: dict) -> tuple[pd.DataFrame | None, str]:
    """Kurs einer Waehrung in USD (Open/Close) aus XXXUSD oder USDXXX."""
    df, used = _load_mt5(f"{cur}USD", sd)
    if df is not None:
        return df[["open", "close"]], used
    df, used = _load_mt5(f"USD{cur}", sd)
    if df is not None:
        return 1.0 / df[["open", "close"]], used
    return None, ""


def synth_cross(base_usd: pd.DataFrame, quote_usd: pd.DataFrame) -> pd.DataFrame:
    """Kreuzkurs aus zwei USD-Legs (nur gemeinsame Handelstage). High/Low = max/min(Open, Close)."""
    both = base_usd.join(quote_usd, how="inner", lsuffix="_b", rsuffix="_q").dropna()
    out = pd.DataFrame(index=both.index)
    out["open"] = both["open_b"] / both["open_q"]
    out["close"] = both["close_b"] / both["close_q"]
    out["high"] = out[["open", "close"]].max(axis=1)
    out["low"] = out[["open", "close"]].min(axis=1)
    return out[["open", "high", "low", "close"]]


def load_pair_df(pair: str, sd: dict) -> tuple[pd.DataFrame | None, str]:
    """MT5-CSV (Pepperstone/Dukascopy laut Sidebar). Fehlt das Paar (z. B. GBPCHF),
    wird es aus den beiden USD-Paaren berechnet; erst danach Yahoo als Fallback.
    Indizes (NQ/ES/DAX): MT5-CSV (US100/US500/GER40), sonst Yahoo-Index."""
    if pair in INDEX_MARKETS:
        _key, mt5_sym, yahoo_sym = INDEX_MARKETS[pair]
        df, used = _load_mt5(mt5_sym, sd)
        if df is not None:
            return df, f"{used} MT5 ({mt5_sym})"
        try:
            df = sd["load_seasonality_data"](yahoo_sym)
            if df is not None and not df.empty:
                return df, f"Yahoo Finance ({yahoo_sym})"
        except Exception:
            pass
        return None, "–"
    df, used = _load_mt5(pair, sd)
    if df is not None:
        return df, f"{used} MT5"
    base, quote = pair[:3], pair[3:]
    if "USD" not in (base, quote):
        b, used_b = _usd_value(base, sd)
        q, _ = _usd_value(quote, sd)
        if b is not None and q is not None:
            cross = synth_cross(b, q)
            if len(cross) > 250:
                return cross, f"{used_b} MT5 (berechnet aus {base}/USD und {quote}/USD)"
    try:
        df = sd["load_seasonality_data"](f"{pair}=X")
        if df is not None and not df.empty:
            return df, "Yahoo Finance"
    except Exception:
        pass
    return None, "–"


# ── Caches (prozessweit, fuer alle Besucher und alle Klicks geteilt) ─────────
MACRO_TTL = 10 * 60        # Makro-Daten hoechstens 10 Min. alt; danach im Hintergrund erneuern
MACRO_STUCK = 150          # laeuft ein Hintergrund-Abruf laenger, gilt er als haengend -> neu starten
MACRO_OFFER_DIRECT = 75    # ab hier auf der Seite "direkt laden" anbieten
SEASON_TTL = 6 * 60 * 60   # Tageskurse aendern sich nur einmal am Tag
_macro_cache: dict = {"data": None, "t": 0.0, "refreshing": False, "started": 0.0, "gen": 0, "error": None}
_macro_lock = threading.Lock()
_season_cache: dict = {}


def _prefetch_network(deps: dict) -> None:
    """CFTC-Abrufe parallel anstossen (landen im st.cache_data von macro_dashboard, compute_all
    liest sie dann sofort). Yahoo laeuft bewusst NICHT parallel: yfinance ist nicht thread-sicher
    (haengende Abrufe / vertauschte Kurse) – das erledigt compute_all nacheinander."""
    import macro_dashboard as md
    markets = set()
    for label in set(md.CURRENCY_COT_LABELS.values()) | {f["cot"] for f in md.FUTURES.values() if f.get("cot")}:
        try:
            m = md.COT_EXACT_MARKETS.get(label) or (deps["cot_market_label"](label) if "cot_market_label" in deps else None)
        except Exception:
            m = None
        if m:
            markets.add(m)
    ex = ThreadPoolExecutor(max_workers=8)
    futures = [ex.submit(md.fetch_cot_net_pct, m, md.CONFIG["cot_years"]) for m in markets]
    deadline = time.time() + 45
    for f in futures:
        try:
            f.result(timeout=max(0.1, deadline - time.time()))
        except Exception:
            pass
    # Nicht auf haengende Abrufe warten (frueher blockierte hier das 'with', ohne Ende)
    ex.shutdown(wait=False, cancel_futures=True)


def _compute_fresh(deps: dict) -> dict:
    from macro_dashboard import compute_all
    try:
        _prefetch_network(deps)
    except Exception:
        pass
    return compute_all(deps)


def _refresh_in_background(deps: dict) -> None:
    with _macro_lock:
        _macro_cache["gen"] += 1
        gen = _macro_cache["gen"]
        _macro_cache.update(refreshing=True, started=time.time())

    def run():
        try:
            data = _compute_fresh(deps)
            with _macro_lock:
                _macro_cache.update(data=data, t=time.time(), error=None)
        except Exception as exc:
            _macro_cache["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            with _macro_lock:
                if _macro_cache["gen"] == gen:   # ein neuerer Abruf hat uebernommen -> Flag nicht anfassen
                    _macro_cache["refreshing"] = False
    # Bewusst OHNE Script-Kontext: der Thread soll weiterlaufen, auch wenn die Seite neu
    # gerendert oder verlassen wird (st.cache_data funktioniert auch ohne Kontext).
    threading.Thread(target=run, daemon=True, name=f"makro-refresh-{gen}").start()


def _refresh_stuck() -> bool:
    return _macro_cache["refreshing"] and time.time() - _macro_cache["started"] > MACRO_STUCK


def ensure_refresh(deps: dict) -> None:
    """Hintergrund-Abruf starten, falls keiner laeuft – oder der laufende haengt."""
    if not _macro_cache["refreshing"] or _refresh_stuck():
        if _refresh_stuck():
            _macro_cache["error"] = f"Abruf hing laenger als {MACRO_STUCK} s – neuer Versuch gestartet"
        _refresh_in_background(deps)


def get_macro_data(deps: dict, force: bool = False, wait: bool = True) -> tuple[dict | None, float]:
    """Makro-Daten aus dem geteilten Cache. Ist er aelter als MACRO_TTL, werden die alten Daten
    sofort angezeigt und im Hintergrund erneuert (kein Warten bei jedem Klick)."""
    now = time.time()
    data, t = _macro_cache["data"], _macro_cache["t"]
    if data is None and not force and not wait:
        # Kalter Start (nach Neustart/Deploy): Seite sofort zeigen, Makro im Hintergrund laden
        ensure_refresh(deps)
        return None, 0.0
    if data is None or force:
        fresh = _compute_fresh(deps)
        with _macro_lock:
            _macro_cache.update(data=fresh, t=time.time(), error=None)
        return _macro_cache["data"], _macro_cache["t"]
    if now - t > MACRO_TTL:
        ensure_refresh(deps)
    return data, t


def cached_pair_df(pair: str, sd: dict) -> tuple[pd.DataFrame | None, str]:
    key = (pair, sd.get("price_source", "Pepperstone"))
    hit = _season_cache.get(key)
    if hit and time.time() - hit[2] < SEASON_TTL:
        return hit[0], hit[1]
    df, src = load_pair_df(pair, sd)
    if df is not None:
        _season_cache[key] = (df, src, time.time())
    return df, src


@(st.cache_data(ttl=SEASON_TTL, show_spinner=False, max_entries=500) if st else (lambda f: f))
def season_result(_df: pd.DataFrame, key: tuple, _sd: dict) -> tuple[list, pd.DataFrame, pd.DataFrame]:
    """Kurve + Fenster-Trades; Cache-Schluessel = (Paar, Quelle, Historie, Start, Tage)."""
    _pair, _src, lookback, sm, sd_, em, ed = key
    years = _sd["filter_years"](_df, lookback, "Alle Jahre")
    if not years:
        return [], pd.DataFrame(), pd.DataFrame()
    trades = _sd["analyze_window"](_df, sm, sd_, em, ed, years)
    curve = _sd["build_curve"](_df, years)
    return years, trades, curve


# ── UI ───────────────────────────────────────────────────────────────────────
def _css() -> None:
    st.markdown(
        """
        <style>
        .ms-box{background:#0f1724;border:1px solid rgba(148,163,184,.18);border-radius:10px;padding:12px 16px}
        .ms-k{font-size:.7rem;color:#94a3b8;text-transform:uppercase;letter-spacing:.05em}
        .ms-v{font-size:1.15rem;font-weight:700;color:#e2e8f0}
        .ms-sec{font-size:1.05rem;font-weight:700;color:#e2e8f0;margin:18px 0 6px 0}
        .ms-sub{color:#94a3b8;font-size:.82rem}
        .season-panel{background:#141c28;border:1px solid rgba(148,163,184,.13);border-radius:6px;padding:9px 12px;margin-bottom:8px}
        .season-panel-title{color:#9fb0c7;text-transform:uppercase;letter-spacing:.03em;font-size:.68rem;font-weight:700;text-align:center;margin-bottom:7px}
        .season-stat-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
        .season-stat{text-align:center;color:#9fb0c7;font-size:.68rem;line-height:1.15}
        .season-stat strong{display:block;color:#63c7e8;font-size:.90rem;line-height:1.1;margin-bottom:2px}
        .season-stat.negative strong{color:#e36d5c}
        .season-stat.neutral strong{color:#d6e3f3}
        .ms-badge{display:inline-block;background:#62c8e8;color:#0f172a;border-radius:4px;padding:4px 10px;font-size:.8rem;font-weight:800}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _label_color(label: str | None) -> str:
    return {"LONG": _C["pos"], "SHORT": _C["neg"], "GEMISCHT": _C["warn"]}.get(label or "", _C["neu"])


def _overview_strip(data: dict, pairs: list[str]) -> None:
    """Eine Zeile Marktueberblick: Regime + Watchlist (klickbar)."""
    from macro_dashboard import _REGIME_COL
    plan = data.get("plan") or {}
    reg = plan.get("regime") or {}
    eff = reg.get("effective", reg.get("zone", "unbekannt"))
    rcol = _REGIME_COL.get(eff, _C["neu"])
    vix = f"VIX {reg['vix']:.1f}" if reg.get("vix") is not None else "VIX n/a"
    risk = f"{reg['risk_pct']:.2g} % Risiko je Trade" if reg.get("risk_pct") is not None else ""
    watch = [w for w in plan.get("watchlist", []) if w.get("pair") in pairs]

    c1, c2 = st.columns([1.1, 3])
    c1.markdown(
        f'<div class="ms-box" style="border-left:5px solid {rcol}">'
        f'<div class="ms-k">Marktregime</div>'
        f'<div class="ms-v" style="color:{rcol}">{str(eff).upper()}</div>'
        f'<div class="ms-sub">{vix} · {risk}</div></div>',
        unsafe_allow_html=True,
    )
    with c2:
        st.markdown('<div class="ms-k" style="margin-bottom:4px">Watchlist der Woche – Klick wählt das Paar</div>',
                    unsafe_allow_html=True)
        if not watch:
            st.caption("Heute keine Makro-Favoriten (kein Paar mit klarem Abstand stark vs. schwach).")
        else:
            cols = st.columns(min(len(watch), 6))
            for col, item in zip(cols, watch[:6]):
                arrow = "▲" if item["direction"] == "LONG" else "▼"
                mark = {"handelbar": "", "Hinweis": " ⚠️", "gesperrt": " ⛔"}.get(item.get("status"), "")
                col.button(f"{item['pair']} {arrow}{mark}", key=f"ms_watch_{item['pair']}",
                           width="stretch", on_click=_set_pair, args=(item["pair"],),
                           help=f"nur {item['direction']} · {item['strong']} stark vs. {item['weak']} schwach")


def _set_pair(pair: str) -> None:
    st.session_state["ms_pair"] = pair


def _combined_banner(pair: str, macro_v: dict, sb: dict, horizon_label: str) -> None:
    c = combine(macro_v.get("label"), sb["label"])
    p = sb.get("p")
    p_txt = ""
    if p is not None and sb["label"] in ("LONG", "SHORT"):
        ok = p <= 0.05
        p_txt = (f' <span style="color:{_C["pos"] if ok else _C["muted"]};font-size:.85rem">'
                 f'(p {p:.2f}{"" if ok else " – Zufall nicht ausgeschlossen"})</span>')
    st.markdown(
        f'<div style="background:{_C["bg"]};border:1px solid {c["color"]};border-left:7px solid {c["color"]};'
        f'border-radius:12px;padding:14px 20px;margin:10px 0 4px 0">'
        f'<div style="display:flex;flex-wrap:wrap;gap:16px;align-items:baseline">'
        f'<span style="font-size:1.7rem;font-weight:800;color:{_C["text"]}">{pair}</span>'
        f'<span style="font-size:1.35rem;font-weight:800;color:{c["color"]}">{c["icon"]} {c["title"]}</span></div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:22px;margin-top:6px;color:#cbd5e1">'
        f'<span>Makro (1–4 Wo.): <b style="color:{_label_color(macro_v.get("label"))}">'
        f'{macro_v.get("display", macro_v.get("label", "n/a"))}</b></span>'
        f'<span>Saison ({horizon_label}): <b style="color:{_label_color(sb["label"])}">'
        f'{("stark " if sb.get("strong") else "") + sb["label"]}</b>{p_txt}</span>'
        f'<span style="color:{_C["muted"]}">{c["text"]}</span></div></div>',
        unsafe_allow_html=True,
    )


def _season_chart(curve: pd.DataFrame, start_m: pd.Timestamp, end_m: pd.Timestamp, title: str,
                  base_layout=None):
    """Ganzes Jahr (Jan–Dez) wie im Seasonality Lab: Flaeche + Linie, heute-Linie, markierter
    Zeitraum mit Werten; mit der Maus ein Rechteck aufziehen waehlt einen neuen Zeitraum."""
    import plotly.graph_objects as go
    cv = curve.copy()
    cv["y"] = cv["indexed"].rolling(7, center=True, min_periods=1).mean()
    floor, ceil = min(float(cv["y"].min()), 100.0), max(float(cv["y"].max()), 100.0)
    pad = max((ceil - floor) * 0.16, 1.5)
    label_y = ceil + pad * 0.58

    def val(m: pd.Timestamp) -> float:
        return float(cv.loc[(cv["plot_date"] - m).abs().idxmin(), "y"])

    t = date.today()
    today_m = pd.Timestamp(year=2001, month=t.month, day=28 if (t.month == 2 and t.day == 29) else t.day)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cv["plot_date"], y=cv["y"], mode="lines", line={"width": 0},
                             fill="tozeroy", fillcolor="rgba(98,200,232,.13)", hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=cv["plot_date"], y=cv["y"], mode="lines",
                             line={"color": "#62c8e8", "width": 2.1, "shape": "spline", "smoothing": 0.55},
                             hovertemplate="%{x|%d. %b}<br>Index %{y:.2f}<extra></extra>", showlegend=False))
    fig.add_vline(x=today_m, line_color="#c0267a", line_width=2)
    fig.add_annotation(x=today_m, y=1.0, yref="paper", yanchor="bottom", text="heute", showarrow=False,
                       font={"size": 10, "color": "#f0abfc"})
    for m in (start_m, end_m):
        fig.add_vline(x=m, line_color="rgba(226,232,240,.82)", line_width=1.3)
    spans = [(start_m, end_m)] if end_m >= start_m else [
        (start_m, pd.Timestamp("2001-12-31")), (pd.Timestamp("2001-01-01"), end_m)]
    for a, b in spans:
        fig.add_vrect(x0=a, x1=b, fillcolor="#62c8e8", opacity=0.11, line_width=0)
    for m in (start_m, end_m):
        fig.add_annotation(x=m, y=label_y, text=f"{m:%d %b}: {val(m):.2f}", showarrow=False,
                           bgcolor="rgba(31,41,55,.92)", bordercolor="rgba(226,232,240,.22)", borderpad=4,
                           font={"size": 10, "color": "#dbeafe"})
    fig.add_annotation(text="seasonality", xref="paper", yref="paper", x=0.5, y=0.52, showarrow=False,
                       font={"size": 54, "color": "rgba(148,163,184,.105)"})
    if base_layout is not None:
        fig.update_layout(**base_layout(title, 640))
    else:
        fig.update_layout(template="plotly_dark", height=640, title=title, showlegend=False)
    fig.update_layout(dragmode="select", uirevision="ms_full_year", hovermode="x unified")
    fig.update_xaxes(tickformat="%b", dtick="M1", showspikes=False, fixedrange=True,
                     range=[pd.Timestamp("2001-01-01"), pd.Timestamp("2001-12-31")])
    fig.update_yaxes(title="", fixedrange=True, range=[floor - pad, ceil + pad])
    return fig


def parse_box_selection(state) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Rechteck-Auswahl aus st.plotly_chart (on_select) -> (Start, Ende) im Dummy-Jahr 2001."""
    if not state:
        return None
    sel = state.get("selection") if isinstance(state, dict) else getattr(state, "selection", None)
    if not sel:
        return None
    boxes = sel.get("box") if isinstance(sel, dict) else getattr(sel, "box", None)
    for box in boxes or []:
        xs = box.get("x") if isinstance(box, dict) else getattr(box, "x", None)
        if xs and len(xs) >= 2:
            a, b = sorted([pd.Timestamp(xs[0]), pd.Timestamp(xs[1])])
            a = pd.Timestamp(year=2001, month=a.month, day=a.day) if a.year == 2001 else pd.Timestamp("2001-01-01")
            b = pd.Timestamp(year=2001, month=b.month, day=b.day) if b.year == 2001 else pd.Timestamp("2001-12-31")
            if (b - a).days >= 1:
                return a, b
    return None


def _reset_window() -> None:
    st.session_state.pop("ms_sel", None)
    st.session_state.pop("ms_season_chart", None)


def _year_bars(trades: pd.DataFrame):
    import plotly.graph_objects as go
    t = trades.sort_values("Year")
    colors = [_C["pos"] if v > 0 else _C["neg"] for v in t["Profit %"]]
    fig = go.Figure(go.Bar(x=t["Year"].astype(str), y=t["Profit %"], marker_color=colors,
                           hovertemplate="%{x}: %{y:+.2f} %<extra></extra>"))
    fig.update_layout(template="plotly_dark", height=190, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=10, b=24, l=44, r=12),
                      yaxis=dict(ticksuffix=" %", gridcolor="rgba(148,163,184,.10)", zerolinecolor="#475569"),
                      xaxis=dict(type="category", showgrid=False))
    return fig


def _stat_card(sb: dict, years: list[int], source: str) -> str:
    def f(v, suffix=" %"):
        return "–" if v is None or pd.isna(v) else f"{v:+.2f}{suffix}"
    hit = "–" if pd.isna(sb["hit"]) else f"{sb['hit']:.0f} %"
    p = sb.get("p")
    p_txt = "–" if p is None else f"{p:.3f}"
    p_col = _C["pos"] if p is not None and p <= 0.05 else _C["warn"] if p is not None and p <= 0.10 else _C["muted"]
    col = _label_color(sb["label"])
    span = f"{min(years)}–{max(years)}" if years else "–"
    rows = [
        ("Trefferquote (steigt)", f"{hit} <span class='ms-sub'>({sb['ups']}/{sb['n']} Jahre)</span>"),
        ("Ø Rendite", f(sb["avg"])),
        ("Median", f(sb["median"])),
        ("p-Wert (vs. Zufall)", f"<span style='color:{p_col}'>{p_txt}</span>"),
    ]
    body = "".join(f'<div style="display:flex;justify-content:space-between;padding:5px 0;'
                   f'border-top:1px solid rgba(148,163,184,.10)"><span class="ms-sub">{k}</span>'
                   f'<span style="color:#e2e8f0;font-weight:600">{v}</span></div>' for k, v in rows)
    return (f'<div class="ms-box" style="border-left:5px solid {col};height:100%">'
            f'<div class="ms-k">Saison-Bias</div>'
            f'<div style="font-size:1.6rem;font-weight:800;color:{col};margin-bottom:6px">'
            f'{("stark " if sb.get("strong") else "") + sb["label"]}</div>{body}'
            f'<div class="ms-sub" style="margin-top:8px">{span} · {source}</div></div>')


def render_makro_seasonality(deps: dict, season_deps: dict) -> None:
    from macro_dashboard import (CONFIG, FUTURE_SYMBOLS, PAIRS, _render_overview, _render_verdict,
                                 _tab_calendar, _tab_cot, _tab_method, _tab_rates, _tab_risk,
                                 _tab_surprise, compute_all, render_tagesplan)
    _css()
    st.markdown("## 🧭 Makro & Seasonality")

    data, data_t = get_macro_data(deps, wait=False)
    loading = data is None

    if loading:
        waited = int(time.time() - _macro_cache["started"]) if _macro_cache["started"] else 0
        st.info(f"⏳ Makro-Daten werden im Hintergrund geladen (seit {waited} s, normal 30–60 s nach einem "
                "Neustart). Die Saisonalität siehst du schon jetzt – der Makro-Teil erscheint automatisch.")
        if _macro_cache.get("error"):
            st.caption(f"Letzter Ladefehler: {_macro_cache['error']}")
        if waited >= MACRO_OFFER_DIRECT or _macro_cache.get("error"):
            if st.button("⚡ Makro jetzt direkt laden", key="ms_load_direct",
                         help="Lädt die Makro-Daten sofort im Vordergrund (dauert ca. 30–60 s)"):
                with st.spinner("Lade Makro-Daten …"):
                    try:
                        get_macro_data(deps, force=True)
                    except Exception as exc:
                        _macro_cache["error"] = f"{type(exc).__name__}: {exc}"
                st.rerun()

        @st.fragment(run_every=3)
        def _wait_for_macro():
            if _macro_cache["data"] is not None:
                st.rerun(scope="app")
            # Abruf mit Fehler beendet oder haengt -> neu anstossen, statt ewig zu warten
            idle = not _macro_cache["refreshing"] and time.time() - _macro_cache["started"] > 30
            if idle or _refresh_stuck():
                ensure_refresh(deps)
                st.rerun(scope="app")
        _wait_for_macro()

    exported = deps["exported_at"]() if not loading else None
    cal = data.get("calendar") if not loading else None
    if cal is not None and not cal.empty:
        last_actual = cal[cal["actual"].notna()]["time_utc"].max()
        if pd.notna(last_actual) and (data["now"] - last_actual).days > CONFIG["mt5_stale_days"]:
            st.warning(f"⚠️ MT5-Kalender veraltet: letzter Actual-Wert vom {last_actual:%d.%m.%Y}.")
    c_btn = None
    if not loading:
        age_min = int((time.time() - data_t) // 60)
        c_cap, c_btn = st.columns([6, 1])
        c_cap.caption(f"Fundamentale Richtung (1–4 Wochen) + Saisonalität je Paar · Stand MT5-Export: "
                      f"{exported or 'unbekannt'} · Makro-Daten vor {age_min} Min. geladen · "
                      "unvalidierte Heuristik, kein Finanzrat")
    if c_btn is not None and c_btn.button("🔄 Neu laden", key="ms_reload", help="Makro-Daten sofort neu abrufen (dauert ein paar Sekunden)"):
        with st.spinner("Lade Makro-Daten neu …"):
            data, data_t = get_macro_data(deps, force=True)

    # 1) Marktueberblick in einer Zeile
    if not loading:
        _overview_strip(data, PAIRS)

    # 2) Paar + Zeitraum
    choices = list(PAIRS) + list(INDEX_MARKETS)
    if st.session_state.get("ms_pair") not in choices:
        watch = ((data or {}).get("plan") or {}).get("watchlist") or []
        st.session_state["ms_pair"] = next((w["pair"] for w in watch if w.get("pair") in PAIRS), "GBPJPY")
    c_pair, c_hor, c_lb = st.columns([1.4, 1.3, 1.3])
    pair = c_pair.selectbox("Paar / Index", choices, key="ms_pair",
                            format_func=lambda c: f"{c} · {INDEX_MARKETS[c][0]}" if c in INDEX_MARKETS else c,
                            help="28 Forex-Paare plus die Index-Futures NQ, ES und DAX")
    horizon_label = c_hor.radio("Saison-Zeitraum ab heute", list(HORIZONS), index=2, horizontal=True,
                                key="ms_horizon", on_change=_reset_window,
                                help="Standard-Zeitraum. Im Chart kannst du mit der Maus jeden anderen Zeitraum aufziehen.")
    lb_label = c_lb.radio("Saison-Historie", list(LOOKBACKS), index=2, horizontal=True, key="ms_lookback")
    days = HORIZONS[horizon_label]

    r = data["results"].get(macro_key(pair)) if not loading else None
    if not loading and r is None:
        st.info(f"Für {pair} liegen noch keine Makro-Daten vor – bitte oben „🔄 Neu laden“ klicken.")
        loading = True
    code = r.get("code", macro_key(pair)) if r else macro_key(pair)

    # Saison berechnen (vor dem Banner, damit die Ampel beides kennt)
    df, source = cached_pair_df(pair, season_deps)
    sb = season_bias(pd.Series(dtype=float))
    trades = pd.DataFrame()
    curve = pd.DataFrame()
    years: list[int] = []
    today = date.today()
    picked = parse_box_selection(st.session_state.get("ms_season_chart"))
    if picked:
        st.session_state["ms_sel"] = (picked[0].isoformat(), picked[1].isoformat())
    if st.session_state.get("ms_sel"):
        start_m, end_m = (pd.Timestamp(x) for x in st.session_state["ms_sel"])
        window_label = f"{start_m:%d.%m.}–{end_m:%d.%m.}"
    else:
        start_m, end_m = window_markers(today, days)
        window_label = horizon_label
    if df is not None:
        key = (pair, source, LOOKBACKS[lb_label], start_m.month, start_m.day, end_m.month, end_m.day)
        years, trades, curve = season_result(df, key, season_deps)
        if not trades.empty:
            sb = season_bias(trades["Profit %"])

    # 3) Gesamtampel
    if not loading:
        _combined_banner(pair, r["verdict"], sb, window_label)

        # 4) Makro
        st.markdown('<div class="ms-sec">🌐 Makro</div>', unsafe_allow_html=True)
        _render_verdict(pair, r, code)

    # 5) Saison – Layout wie im Seasonality Lab
    st.markdown('<div class="ms-sec">📅 Saisonalität</div>', unsafe_allow_html=True)
    if df is None:
        st.info(f"Keine Kursdaten für {pair} gefunden (weder MT5-CSV noch Yahoo).")
    elif curve.empty or trades.empty:
        st.info("Für diese Auswahl reichen die Jahre nicht für eine saisonale Kurve.")
    else:
        own = bool(st.session_state.get("ms_sel"))
        cb1, cb2 = st.columns([5, 1])
        cb1.markdown(
            f'<span class="ms-badge">{start_m:%d %b} – {end_m:%d %b}</span> '
            f'<span class="ms-sub">&nbsp;{"eigene Auswahl" if own else "Standard ab heute (" + horizon_label + ")"} · '
            f'{len(years)} Jahre ({min(years)}–{max(years)}) · {source} · '
            'Zeitraum ändern: im Chart mit der Maus ein Rechteck aufziehen</span>',
            unsafe_allow_html=True)
        if own:
            cb2.button("↺ ab heute", key="ms_reset_sel", on_click=_reset_window, width="stretch",
                       help="Zurück zum Standard-Zeitraum ab heute")
        c_chart, c_stats = st.columns([4.35, 1.2])
        with c_chart:
            st.plotly_chart(
                _season_chart(curve, start_m, end_m, f"Saisonaler Verlauf {pair} · {len(years)} Jahre",
                              season_deps.get("base_layout")),
                width="stretch", key="ms_season_chart", on_select="rerun", selection_mode=("box",),
                config={"displayModeBar": False, "scrollZoom": False, "doubleClick": "reset"},
            )
        with c_stats:
            all_years = sorted(pd.Index(df.index.year).unique().astype(int).tolist())
            if "stats_panel" in season_deps and "compute_stats" in season_deps:
                season_deps["stats_panel"](season_deps["compute_stats"](df, trades, years, all_years), key_suffix="ms")
            else:
                st.markdown(_stat_card(sb, years, source), unsafe_allow_html=True)
            p = sb.get("p")
            if p is not None:
                pc = _C["pos"] if p <= 0.05 else _C["warn"] if p <= 0.10 else _C["muted"]
                st.markdown(f'<div class="season-panel"><div class="season-panel-title">Signifikanz</div>'
                            f'<div class="season-stat neutral"><strong style="color:{pc}">p = {p:.3f}</strong>'
                            f'Binomialtest gegen 50 %</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="ms-sub" style="margin:2px 0 0 4px">Rendite im Zeitraum {start_m:%d.%m.}–{end_m:%d.%m.} '
                    f'je Jahr (Einstieg Close am ersten, Ausstieg Close am letzten Handelstag)</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(_year_bars(trades), width="stretch", key="ms_year_bars")
        if sb.get("reason"):
            st.caption(sb["reason"])
        st.caption(f"Saison-Bias: LONG ab {HIT_LONG:.0f} % Trefferquote und positivem Median, SHORT bis "
                   f"{HIT_SHORT:.0f} % und negativem Median, „stark“ ab 70 / 30 %. p ≤ 0,05 gilt als belastbar. "
                   "Keine Kosten, kein Out-of-Sample – Info, kein Signal.")

    if loading:
        return

    # 6) Alles Weitere eingeklappt
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="ms-sub" style="margin:4px 0">Mehr anzeigen (wird erst beim Einschalten geladen):</div>',
                unsafe_allow_html=True)
    t1, t2, t3 = st.columns(3)
    show_det = t1.toggle(f"🔎 Makro-Details {pair}", key="ms_show_details")
    show_plan = t2.toggle("🗓️ Tagesplan, Carry & Daily Bias", key="ms_show_plan")
    show_all = t3.toggle("📋 Alle 28 Paare", key="ms_show_all")

    if show_det:
        st.markdown(f'<div class="ms-sec">🔎 Makro-Details {pair}</div>', unsafe_allow_html=True)
        tabs = st.tabs(["Zinsen & Notenbanken", "Risikostimmung", "Daten-Überraschungen",
                        "Positionierung (COT)", "Kalender 4 Wochen", "KI-Einschätzung", "Methodik"])
        with tabs[0]:
            _tab_rates(code, r)
        with tabs[1]:
            _tab_risk(data, code, r, pair)
        with tabs[2]:
            _tab_surprise(data, code, r)
        with tabs[3]:
            _tab_cot(code, r)
        with tabs[4]:
            _tab_calendar(code, r, deps.get("tz", "Europe/Berlin"))
        with tabs[5]:
            render_ki = deps.get("render_ki")
            if render_ki is None:
                st.caption("KI-Analyse nicht verfügbar.")
            else:
                flag = f"ms_ki_on_{pair}"
                if st.button(f"🤖 KI-Analyse für {pair} laden", key=f"ms_ki_btn_{pair}"):
                    st.session_state[flag] = True
                if st.session_state.get(flag):
                    render_ki(code if pair in INDEX_MARKETS else pair,
                              FUTURE_SYMBOLS.get(code, f"{pair}=X"))
        with tabs[6]:
            _tab_method()

    if show_plan:
        render_tagesplan(data)
        try:
            from carry_ampel import render_carry_ampel
            render_carry_ampel(data)
        except Exception as exc:
            st.warning(f"Carry-Ampel konnte nicht geladen werden: {exc}")
        try:
            from daily_bias import render_daily_bias
            render_daily_bias(data)
        except Exception as exc:
            st.warning(f"Daily Bias konnte nicht geladen werden: {exc}")

    if show_all:
        st.markdown('<div class="ms-sec">📋 Alle 28 Paare</div>', unsafe_allow_html=True)
        _render_overview(data, PAIRS, "Paar")
