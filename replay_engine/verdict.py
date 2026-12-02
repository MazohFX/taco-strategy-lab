"""Gesamturteil nach Tobis Schwellen."""
import numpy as np


def verdict(st: dict, dsr_is: float, wfa_share: float, unit: str = "R"):
    o, h = st.get("OOS", {}), st.get("HO", {})
    s, p = o.get("sharpe"), o.get("p")
    s = s if s is not None and np.isfinite(s) else -9
    p = p if p is not None and np.isfinite(p) else 1
    ho_ok = (h.get("avg") or -1) > 0
    reasons = [
        f"OOS-Sharpe {s:.2f} ({'≥ 1,0' if s >= 1 else '0,7–1,0' if s >= .7 else '< 0,7'})".replace(".", ","),
        f"OOS-p-Wert {p:.3f} ({'≤ 0,05' if p <= .05 else '≤ 0,10' if p <= .10 else '> 0,10'})".replace(".", ","),
        "Holdout bestätigt (Ø Trade > 0)" if ho_ok else "Holdout bestätigt nicht",
        f"Deflated Sharpe IS {dsr_is * 100:.0f} % (Hürde 95 %)" if dsr_is == dsr_is else "Deflated Sharpe nicht berechenbar",
        f"Walk-Forward: {wfa_share * 100:.0f} % profitable Folds" if wfa_share == wfa_share else "",
    ]
    if s >= 1 and p <= .05 and ho_ok:
        lvl, lab = "gruen", "Handelbar"
    elif s >= .7 and p <= .10 and ho_ok:
        lvl, lab = "gelb", "Grenzwertig"
    else:
        lvl, lab = "rot", "Nicht handelbar"
    return dict(level=lvl, label=lab, reasons=[r for r in reasons if r])
