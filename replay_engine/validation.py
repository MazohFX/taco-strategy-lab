"""
Tobis Validierungsstandard als wiederverwendbare Funktionen.

Jede Hypothese läuft durch dieselben Schritte:
  Kennzahlen je Segment (IS / OOS / Holdout), netto nach Kosten
  -> Multiple-Testing (Benjamini-Hochberg, Deflated Sharpe, PBO)
  -> rollierende Walk-Forward-Analyse mit Plateau-Wahl
  -> Monte Carlo (10.000 Pfade, Prop-Linien)
  -> Stresstest (Kosten x2/x3, Break-even-Kosten, Verspätung, beste Trades raus, Krisen)

Konvention: ein Trade-Ergebnis `r` ist entweder in R (Vielfache des Risikos) oder in
Prozent der Positionsgröße. Die Einheit steht in meta["unit"].
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------- Schwellen
SHARPE_OK, SHARPE_BORDER = 1.0, 0.7
P_OK, P_BORDER = 0.05, 0.10


def ampel_sharpe(s):
    if s is None or not np.isfinite(s):
        return "rot"
    return "gruen" if s >= SHARPE_OK else ("gelb" if s >= SHARPE_BORDER else "rot")


def ampel_p(p):
    if p is None or not np.isfinite(p):
        return "rot"
    return "gruen" if p <= P_OK else ("gelb" if p <= P_BORDER else "rot")


# ---------------------------------------------------------------- Kennzahlen
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def metrics(r, years: float | None = None, unit="R"):
    """r: Trade-Ergebnisse (netto). years: Länge des Segments in Jahren (für Annualisierung)."""
    r = np.asarray(r, float)
    n = len(r)
    out = dict(trades=n)
    if n < 2:
        out.update(win=np.nan, win_lo=np.nan, win_hi=np.nan, avg=np.nan, sum=float(r.sum()) if n else 0.0,
                   pf=np.nan, sharpe=np.nan, sortino=np.nan, calmar=np.nan, sqn=np.nan, maxdd=np.nan,
                   t=np.nan, p=np.nan, p_wilcoxon=np.nan)
        return out
    wins = int((r > 0).sum())
    lo, hi = wilson_ci(wins, n)
    gp, gl = r[r > 0].sum(), -r[r < 0].sum()
    sd = r.std(ddof=1)
    tpy = n / years if years and years > 0 else n  # Trades pro Jahr
    sharpe = (r.mean() / sd) * math.sqrt(tpy) if sd > 0 else np.nan
    dn = r[r < 0]
    dsd = math.sqrt((dn ** 2).sum() / n) if len(dn) else np.nan
    sortino = (r.mean() / dsd) * math.sqrt(tpy) if dsd and dsd > 0 else np.nan
    eq = np.cumsum(r)
    dd = eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]
    maxdd = float(dd.min())
    annual = r.sum() / years if years else r.sum()
    calmar = annual / abs(maxdd) if maxdd < 0 else np.nan
    t, p = stats.ttest_1samp(r, 0.0)
    try:
        pw = stats.wilcoxon(r[r != 0]).pvalue
    except ValueError:
        pw = np.nan
    sqn = math.sqrt(min(n, 100)) * r.mean() / sd if sd > 0 else np.nan  # Van Tharp, gedeckelt auf 100 Trades
    out.update(win=wins / n, win_lo=lo, win_hi=hi, avg=float(r.mean()), sum=float(r.sum()),
               pf=float(gp / gl) if gl > 0 else np.inf, sharpe=float(sharpe), sortino=float(sortino),
               calmar=float(calmar), sqn=float(sqn), maxdd=maxdd, t=float(t), p=float(p), p_wilcoxon=float(pw))
    return out


# ---------------------------------------------------------------- Multiple Testing
def benjamini_hochberg(pvals, alpha=0.05):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = p[order] <= thresh
    k = np.where(passed)[0].max() + 1 if passed.any() else 0
    sig = np.zeros(m, bool)
    sig[order[:k]] = True
    return sig


def deflated_sharpe(r, trial_sharpes, n_trials):
    """Bailey & López de Prado (2014). r = Trade-Ergebnisse der gewählten Variante,
    trial_sharpes = nicht annualisierte Sharpes aller Varianten (pro Trade)."""
    r = np.asarray(r, float)
    n = len(r)
    if n < 10:
        return np.nan
    sr = r.mean() / r.std(ddof=1)
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    v = np.nanvar(trial_sharpes, ddof=1) if len(trial_sharpes) > 1 else 0.0
    emc = 0.5772156649
    N = max(n_trials, 2)
    sr0 = math.sqrt(v) * ((1 - emc) * stats.norm.ppf(1 - 1 / N) + emc * stats.norm.ppf(1 - 1 / (N * math.e)))
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr * sr))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n - 1) / den))


def pbo_cscv(returns_matrix: np.ndarray, S: int = 8):
    """Probability of Backtest Overfitting (CSCV). returns_matrix: Zeitraster x Varianten
    (z. B. tägliche Renditen je Variante). Gibt Anteil der Kombinationen zurück, in denen der
    IS-Sieger im OOS unter dem Median landet."""
    from itertools import combinations
    T, N = returns_matrix.shape
    if N < 4 or T < S * 10:
        return np.nan
    blocks = np.array_split(np.arange(T), S)
    logits = []
    for c in combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[i] for i in c])
        os_idx = np.concatenate([blocks[i] for i in range(S) if i not in c])
        def sh(x):
            sd = x.std(axis=0)
            return np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1), -np.inf)
        best = np.argmax(sh(returns_matrix[is_idx]))
        oos = sh(returns_matrix[os_idx])
        rank = (stats.rankdata(oos)[best]) / (N + 1)
        logits.append(math.log(rank / (1 - rank)))
    return float(np.mean(np.array(logits) <= 0))


def plateau_pick(score_grid: np.ndarray):
    """Bester Durchschnitt der 3x3-Nachbarschaft statt Einzelspitze (für 2-D-Grids)."""
    from scipy.ndimage import uniform_filter
    g = np.nan_to_num(score_grid, nan=-1e9)
    sm = uniform_filter(g, size=3, mode="nearest")
    return np.unravel_index(np.argmax(sm), sm.shape)


# ---------------------------------------------------------------- Monte Carlo
def monte_carlo(r, trades_per_year, n_paths=10_000, risk=0.01, unit="R", daily_limit=0.05,
                total_limit=0.10, trailing=True, seed=7):
    """Bootstrap von Trade-Ergebnissen über ein Jahr. Bei unit=='R' wird r*risk verbucht,
    bei '%' wird r (Prozent der Position) direkt verbucht (Positionsgröße 100 %).
    trailing=True: Drawdown-Linie läuft mit dem Equity-Hoch (FundedNext als Worst Case)."""
    rng = np.random.default_rng(seed)
    r = np.asarray(r, float)
    k = max(1, int(round(trades_per_year)))
    pick = rng.choice(r, size=(n_paths, k), replace=True)
    step = pick * risk if unit == "R" else pick / 100.0
    eq = np.cumprod(1 + step, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((n_paths, 1)), eq], axis=1), axis=1)[:, 1:]
    ref = peak if trailing else np.ones_like(eq)
    dd = eq / ref - 1
    maxdd = dd.min(axis=1)
    ret = eq[:, -1] - 1
    breach = (maxdd <= -total_limit) | (step.min(axis=1) <= -daily_limit)
    return dict(
        paths=n_paths, trades_per_year=k,
        median_ret=float(np.median(ret)), p5_ret=float(np.percentile(ret, 5)), p95_ret=float(np.percentile(ret, 95)),
        loss_year=float((ret < 0).mean()), target10=float((ret >= 0.10).mean()),
        median_dd=float(np.median(maxdd)), p95_dd=float(np.percentile(maxdd, 5)), dd_gt10=float((maxdd <= -0.10).mean()),
        breach=float(breach.mean()),
        hist_ret=np.histogram(ret * 100, bins=40),
        hist_dd=np.histogram(maxdd * 100, bins=40),
    )


# ---------------------------------------------------------------- Walk-Forward
def rolling_wfa(trades_by_setup: dict, years: list[int], train_years=8, score="sharpe", min_trades=30):
    """trades_by_setup: id -> DataFrame mit Spalten exit_time, r.
    Jedes Jahr: Sieger nur aus den train_years Vorjahren (Plateau über Rang-Mittel nicht möglich
    ohne Grid -> Score = Sharpe pro Trade mit Mindest-Trades), danach blind im Testjahr."""
    folds, oos = [], []
    for y in years:
        tr0, tr1 = y - train_years, y - 1
        best, bid = -np.inf, None
        for sid, df in trades_by_setup.items():
            yr = df.exit_time.dt.year
            x = df.r[(yr >= tr0) & (yr <= tr1)].to_numpy()
            if len(x) < min_trades or x.std(ddof=1) == 0:
                continue
            s = x.mean() / x.std(ddof=1)
            if s > best:
                best, bid = s, sid
        if bid is None:
            continue
        df = trades_by_setup[bid]
        te = df[df.exit_time.dt.year == y]
        folds.append(dict(train=f"{tr0}–{tr1}", test=str(y), pick=bid, is_score=float(best),
                          oos_n=int(len(te)), oos_sum=float(te.r.sum()), oos_avg=float(te.r.mean()) if len(te) else np.nan))
        oos.append(te[["exit_time", "r"]])
    oos = pd.concat(oos) if oos else pd.DataFrame(columns=["exit_time", "r"])
    share = float(np.mean([f["oos_sum"] > 0 for f in folds])) if folds else np.nan
    return folds, oos, share


# ---------------------------------------------------------------- Stresstest
def stress_table(segments: dict, cost_per_trade: float, rerun_delayed=None, crises=None, unit="R"):
    """segments: name -> np.array netto-r. cost_per_trade: Kosten je Trade in derselben Einheit.
    rerun_delayed: optional dict name -> r mit verspätetem Ein-/Ausstieg.
    crises: dict Krisenname -> (Serie exit_time, r) Ergebnis."""
    rows = []
    def row(label, f, note=""):
        rows.append(dict(szenario=label, **{k: f(v) for k, v in segments.items()}, note=note))
    row("Basis (netto)", lambda r: float(np.mean(r)) if len(r) else np.nan)
    row("Kosten ×2", lambda r: float(np.mean(r - cost_per_trade)) if len(r) else np.nan)
    row("Kosten ×3", lambda r: float(np.mean(r - 2 * cost_per_trade)) if len(r) else np.nan)
    row("Ohne beste 10 Trades", lambda r: float(np.mean(np.sort(r)[:-10])) if len(r) > 20 else np.nan)
    row("Ohne beste 20 Trades", lambda r: float(np.mean(np.sort(r)[:-20])) if len(r) > 40 else np.nan)
    gross = {k: v + cost_per_trade for k, v in segments.items()}
    rows.append(dict(szenario="Break-even-Kosten je Trade", **{k: float(np.mean(g)) for k, g in gross.items()},
                     note="so hoch dürften die Kosten pro Trade sein, bis der Ø Trade null ist"))
    if rerun_delayed:
        rows.append(dict(szenario="Verspätung (1 Bar rein & raus)",
                         **{k: float(np.mean(v)) if len(v) else np.nan for k, v in rerun_delayed.items()}, note=""))
    return rows
