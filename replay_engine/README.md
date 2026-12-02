# Replay-Engine

Interaktive Backtest-Auswertung als eine HTML-Seite (nach Vorbild Luis Trompeter „Globex Traps“):
Regeln/Parameter als Schalter, Trades Kerze für Kerze abspielen (Schritt / Abspielen / Tempo),
Equity IS/OOS/Holdout mit Top 5 aus dem In-Sample, Kennzahlen mit Ampel, Multiple Testing
(Benjamini-Hochberg, Deflated Sharpe, PBO), Walk-Forward, Monte Carlo, Stresstest.

## Dateien
- `validation.py` – Kennzahlen, Wilson-CI, t/p, Wilcoxon, BH, Deflated Sharpe, PBO, WFA, Monte Carlo, Stresstest
- `verdict.py` – Gesamturteil nach den Schwellen (OOS-Sharpe ≥ 1,0 / p ≤ 0,05 / Holdout positiv)
- `build.py` – `build_replay(payload, "seite.html")` baut die Seite; Aufbau von `payload` steht oben in der Datei
- `template.html` – die Seite selbst
- `demo/demo_ibs_spy.py` – vollständiges Beispiel (IBS auf SPY 2000–2019)

## Nutzung
```bash
cd ~/Claude
python3 replay_engine/demo/demo_ibs_spy.py      # erzeugt replay_engine/demo/IBS_Replay_SPY.html
```
Für eine neue Hypothese: Backtest liefert je Variante eine Trade-Liste (seg, dir, et, ep, xt, xp, sl, tp, r, c, ei, xi),
dann wie in der Demo Kennzahlen, WFA, Monte Carlo, Stresstest rechnen und `build_replay` aufrufen.
Bei Intraday-Daten einen Chunk je Handelstag in `chunks` ablegen und `meta.intraday = True` setzen.

Standard-Aufteilung: IS bis 2020 / OOS 2021–2023 / Holdout ab 2024. Alle Werte netto nach Kosten
(Spread, Kommission, Slippage, Swap je Markt getrennt).
