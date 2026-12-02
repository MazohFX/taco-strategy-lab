"""
Demo: IBS-Mean-Reversion auf SPY (Tagesdaten 2000–2019) durch die Replay-Engine.

Hypothese (Beispiel-Regelwerk): Schließt SPY im unteren 20 % der Tagesrange (IBS < 0,2),
zum Schluss kaufen; verkaufen, sobald IBS > 0,8 schließt, spätestens nach 10 Tagen.
Getestet: 5 Entry-Schwellen x 4 Exit-Schwellen x Trendfilter an/aus x 3 Haltedauern = 120 Varianten.
Kosten: 2 bp pro Seite (Market-on-Close), Dividenden nicht enthalten (Kursdaten unbereinigt).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from replay_engine import validation as V
from replay_engine.build import build_replay, thin
from replay_engine.verdict import verdict

D = Path(__file__).parent / "data"
SPLITS = {"IS": ("2000-01-01", "2012-12-31"), "OOS": ("2013-01-01", "2016-12-31"), "HO": ("2017-01-01", "2019-12-31")}
COST = 0.04  # % pro Round-Turn (2 bp je Seite)

# ------------------------------------------------------------------ Daten
a = pd.read_csv(D / "quantstart.csv", parse_dates=["Date"]).rename(columns=str.lower).rename(columns={"date": "date"})
b = pd.read_csv(D / "chrisconlan.csv", parse_dates=["date"])
a = a[a.date < "2010-01-01"][["date", "open", "high", "low", "close"]]
b = b[["date", "open", "high", "low", "close"]]
df = pd.concat([a, b]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
df = df[(df.date >= "2000-01-01")].reset_index(drop=True)
rng = (df.high - df.low).replace(0, np.nan)
df["ibs"] = ((df.close - df.low) / rng).fillna(0.5)
df["sma200"] = df.close.rolling(200).mean()
O, H, L, C, IBS, SMA = (df[k].to_numpy() for k in ["open", "high", "low", "close", "ibs", "sma200"])
DATES = df.date.dt.strftime("%Y-%m-%d").to_numpy()
N = len(df)


def seg_of(d):
    for k, (s, e) in SPLITS.items():
        if s <= d <= e:
            return k
    return None


def backtest(ent, ex, trend, hold, delay=0):
    tr, i = [], 200
    while i < N - 1 - delay:
        if IBS[i] < ent and (trend == "Aus" or C[i] > SMA[i]):
            ei = i + delay
            j = ei + 1
            while j < N - 1 and not (IBS[j] > ex or j - ei >= hold):
                j += 1
            xi = min(j + delay, N - 1)
            r = (C[xi] / C[ei] - 1) * 100 - COST
            tr.append(dict(seg=seg_of(DATES[xi]), dir=1, et=DATES[ei], ep=C[ei], xt=DATES[xi], xp=C[xi],
                           sl=None, tp=None, r=r, c="SPY", ei=ei, xi=xi))
            i = xi + 1
        else:
            i += 1
    return tr


ENT, EXI, TRD, HLD = [0.10, 0.15, 0.20, 0.25, 0.30], [0.5, 0.6, 0.7, 0.8], ["Aus", "Close > SMA200"], [3, 5, 10]
PARAMS = [dict(key="ent", label="Einstieg: IBS unter", values=ENT), dict(key="ex", label="Ausstieg: IBS über", values=EXI),
          dict(key="trend", label="Trendfilter", values=TRD), dict(key="hold", label="Max. Haltedauer (Tage)", values=HLD)]
years = {k: (pd.Timestamp(e) - pd.Timestamp(s)).days / 365.25 for k, (s, e) in SPLITS.items()}

setups, tdfs = [], {}
for ent, ex, trd, hold in itertools.product(ENT, EXI, TRD, HLD):
    sid = f"e{ent}_x{ex}_{'T' if trd != 'Aus' else 'A'}_h{hold}"
    tr = backtest(ent, ex, trd, hold)
    t = pd.DataFrame(tr)
    t["exit_time"] = pd.to_datetime(t.xt)
    st = {k: V.metrics(t.r[t.seg == k].to_numpy(), years[k]) for k in SPLITS}
    setups.append(dict(id=sid, label=f"IBS < {ent} · raus > {ex} · {trd} · max {hold} T",
                       params=dict(ent=ent, ex=ex, trend=trd, hold=hold), stats=st, _tr=tr))
    tdfs[sid] = t

# ------------------------------------------------------------------ IS-Ranking (vorab: ≥ 100 Trades, Sharpe)
elig = [s for s in setups if s["stats"]["IS"]["trades"] >= 100]
elig.sort(key=lambda s: -s["stats"]["IS"]["sharpe"])
for r, s in enumerate(elig, 1):
    s["rank_is"] = r
top = [s["id"] for s in elig[:5]]
EX_ID = "e0.2_x0.8_A_h10"

# Equity je Setup (kumuliert über alle Tage)
idx = pd.to_datetime(pd.Series(DATES))
for s in setups:
    t = tdfs[s["id"]]
    daily = t.groupby("exit_time").r.sum().reindex(idx, fill_value=0).cumsum()
    s["equity"] = thin([[d.strftime("%Y-%m-%d"), float(v)] for d, v in daily.items()], 500)
    s["trades"] = s.pop("_tr") if (s["id"] in top or s["id"] == EX_ID) else None
    if s["trades"] is None:
        s.pop("_tr", None)

bm = thin([[DATES[i], float((C[i] / C[200] - 1) * 100)] for i in range(200, N)], 500)

# ------------------------------------------------------------------ Multiple Testing
pis = [s["stats"]["IS"]["p"] for s in setups]
sig = V.benjamini_hochberg([p if p == p else 1 for p in pis])
trial_sr = []
for s in setups:
    x = tdfs[s["id"]]; x = x.r[x.seg == "IS"]
    trial_sr.append(x.mean() / x.std(ddof=1) if len(x) > 2 else np.nan)
best = tdfs[top[0]]
dsr = {k: V.deflated_sharpe(best.r[best.seg == k].to_numpy(), np.array(trial_sr), len(setups)) for k in SPLITS}
mat = np.column_stack([tdfs[s["id"]].groupby("exit_time").r.sum().reindex(idx, fill_value=0).to_numpy()[200:] for s in setups])
pbo = V.pbo_cscv(mat, S=8)

# ------------------------------------------------------------------ Walk-Forward
folds, oos, share = V.rolling_wfa(tdfs, list(range(2008, 2020)), train_years=8, min_trades=100)
wd = oos.groupby("exit_time").r.sum().sort_index().cumsum()
wfa_eq = [[d.strftime("%Y-%m-%d"), float(v)] for d, v in wd.items()]

# ------------------------------------------------------------------ Monte Carlo (OOS-Trades IS-Rang 1, volle Position)
ro = best.r[best.seg == "OOS"].to_numpy()
mc = V.monte_carlo(ro, trades_per_year=len(ro) / years["OOS"], unit="%")
hr, hd = mc.pop("hist_ret"), mc.pop("hist_dd")
mc_out = dict(summary=mc, hist_ret=[[float((hr[1][i] + hr[1][i + 1]) / 2), int(hr[0][i])] for i in range(len(hr[0]))])

# ------------------------------------------------------------------ Stresstest
segr = {k: best.r[best.seg == k].to_numpy() for k in SPLITS}
p1 = byp = next(s for s in setups if s["id"] == top[0])["params"]
dl = pd.DataFrame(backtest(p1["ent"], p1["ex"], p1["trend"], p1["hold"], delay=1))
stress = V.stress_table(segr, COST, rerun_delayed={k: dl.r[dl.seg == k].to_numpy() for k in SPLITS})
for name, (s, e) in {"Finanzkrise 2008": ("2008-01-01", "2008-12-31"), "Euro-Krise Aug–Okt 2011": ("2011-08-01", "2011-10-31"),
                     "Q4 2018": ("2018-10-01", "2018-12-31")}.items():
    m = (best.xt >= s) & (best.xt <= e)
    row = dict(szenario=f"{name} (Summe)", IS=None, OOS=None, HO=None, note=f"{int(m.sum())} Trades")
    row[seg_of(s)] = float(best.r[m].sum())
    stress.append(row)

payload = dict(
    meta=dict(title="IBS-Replay SPY", market="SPY (S&P-500-ETF)", timeframe="D1", unit="%",
              data_source="öffentliche SPY-Tagesdaten (GitHub), unbereinigt, 2000–2019",
              hypothesis="Beispiel-Regelwerk: Schließt SPY im unteren 20 % seiner Tagesrange (IBS < 0,2), zum Schluss kaufen; "
                         "verkaufen, sobald ein Tag mit IBS > 0,8 schließt, spätestens nach 10 Handelstagen. Nur Long.",
              splits={k: list(v) for k, v in SPLITS.items()}, n_trials=len(setups),
              costs="Kosten: 2 bp pro Seite (0,04 % je Round-Turn) für Market-on-Close-Orders. Keine Swaps (ETF ohne Hebel), "
                    "keine Steuern, Dividenden nicht enthalten.",
              notes=["Aufteilung abweichend vom Standard (IS bis 2020 / OOS 2021–2023 / Holdout ab 2024), weil die frei verfügbaren "
                     "Daten 2019 enden: IS 2000–2012, OOS 2013–2016, Holdout 2017–2019.",
                     "Auswahlregel vorab: mindestens 100 Trades im IS, Rang nach annualisiertem Sharpe im IS.",
                     "Monte Carlo: Bootstrap der OOS-Trades von IS-Rang 1 mit voller Positionsgröße, Drawdown-Linie trailing.",
                     "Diese Seite ist eine Demo der Replay-Engine mit öffentlichen Daten, kein Test auf deinen Broker-Daten."],
              replay_pre=25, replay_post=6, context_bars=160, intraday=False),
    params=PARAMS, setups=setups, example_id=EX_ID, top_ids=top,
    chunks={"SPY": dict(t=list(DATES), o=O.round(3).tolist(), h=H.round(3).tolist(), l=L.round(3).tolist(), cl=C.round(3).tolist(),
                        ov=[dict(n="SMA 200", col="#e08a00", v=[None if v != v else round(float(v), 2) for v in SMA])])},
    benchmark=dict(name="Buy & Hold SPY", equity=bm),
    wfa=dict(folds=folds, equity=wfa_eq, share_pos=share), mc=mc_out, stress=stress,
    mtest=dict(n_trials=len(setups), dsr=dsr, bh_sig=int(sig.sum()), bh_total=len(setups), pbo=pbo),
)
ex_stats = next(s for s in setups if s["id"] == top[0])["stats"]
payload["verdict"] = verdict(ex_stats, dsr["IS"], share)
payload["verdict"]["reasons"].insert(0, "Urteil für IS-Rang 1: " + next(s for s in setups if s["id"] == top[0])["label"])
s1 = ex_stats
payload["meta"]["finding"] = (f"IBS-Umkehr auf SPY: IS-Rang 1 verdient auch im Out-of-Sample "
                              f"({s1['OOS']['avg']:+.2f} % je Trade nach Kosten)".replace(".", ","))
if s1["HO"]["avg"] <= 0 < s1["OOS"]["avg"]:
    payload["meta"]["finding"] = "IBS-Umkehr auf SPY: trägt im Out-of-Sample knapp, im Holdout nicht mehr"
elif s1["OOS"]["avg"] <= 0:
    payload["meta"]["finding"] = "IBS-Umkehr auf SPY: Die Top-Varianten aus dem In-Sample tragen im Out-of-Sample nicht"

out = build_replay(payload, Path(__file__).parent / "IBS_Replay_SPY.html", title="IBS-Replay SPY")
print(out, out.stat().st_size // 1024, "KB")
print("Top:", top)
for k in SPLITS:
    print(k, {m: round(ex_stats[k][m], 3) for m in ["trades", "avg", "sharpe", "p"]})
print("DSR", dsr, "PBO", pbo, "BH", sig.sum(), "WFA", share, "MC", {k: round(v, 3) for k, v in mc.items() if isinstance(v, float)})
