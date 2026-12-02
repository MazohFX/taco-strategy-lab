"""
Baut aus einem Backtest-Ergebnis die interaktive Replay-Seite (eine HTML-Datei).

    from replay_engine.build import build_replay
    build_replay(payload, "ergebnis.html")

Aufbau von `payload` (alle Zahlen netto nach Kosten):
  meta      : title, finding, hypothesis, market, timeframe, data_source, unit ("R" oder "%"),
              costs (Text), splits {IS:[von,bis], OOS:[...], HO:[...]}, risk, n_trials, notes[]
  params    : [{key, label, values:[...]}]       -> Schalter oben (wie im Video)
  setups    : [{id, label, params{key:wert}, rank_is, stats{IS,OOS,HO}, equity:[[datum, kum]],
               trades:[{seg, dir, et, ep, xt, xp, sl, tp, r, c, ei, xi}] }]
              trades nur für die Setups, die man abspielen können soll (Top-5 + Beispiel)
  example_id: Id des "Beispiel-Regelwerks" (die Hypothese genau wie formuliert)
  top_ids   : Ids der besten 5 aus dem In-Sample
  chunks    : {c: {t:[...], o:[...], h:[...], l:[...], cl:[...], ov:[{n, col, v:[...]}]}}
              Kursdaten, auf die sich Trades per c/ei/xi beziehen (bei Intraday: ein Chunk je Tag)
  benchmark : {name, equity:[[datum, kum]]}
  wfa       : {folds:[...], equity:[[datum, kum]], share_pos}
  mc        : {summary{...}, hist_ret:[[x,n]], hist_dd:[[x,n]]}
  stress    : [{szenario, IS, OOS, HO, note}]
  mtest     : {n_trials, dsr{IS,OOS,HO}, bh_sig, bh_total, pbo}
  verdict   : {label, level ("gruen"|"gelb"|"rot"), reasons:[...]}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).with_name("template.html")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return 1e9 if f > 0 else -1e9
        return round(f, 6)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def thin(series, max_points=1500):
    """Equity-Reihe [[datum, wert], ...] auf max_points ausdünnen (letzter Punkt bleibt)."""
    if len(series) <= max_points:
        return series
    step = math.ceil(len(series) / max_points)
    out = series[::step]
    if out[-1] is not series[-1]:
        out.append(series[-1])
    return out


def build_replay(payload: dict, out_path: str | Path, title: str | None = None) -> Path:
    html = TEMPLATE.read_text(encoding="utf-8")
    data = json.dumps(_clean(payload), ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</", "<\\/")  # nie ein </script> im JSON
    html = html.replace("/*__PAYLOAD__*/null", data)
    html = html.replace("__TITLE__", (title or payload["meta"].get("title", "Backtest")).replace("<", ""))
    out = Path(out_path)
    out.write_text(html, encoding="utf-8")
    return out
