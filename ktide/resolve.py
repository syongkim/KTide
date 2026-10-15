"""Which constituents can be trusted at the record length actually reached.

KTide fits the whole named list from the first sample, because the final record
length is not known when the update starts. Whether a name is separated from its
neighbours depends on the valid samples received so far. Two diagnostics are given
for every constituent, at any time (terminal state or a checkpoint):

1. Rayleigh criterion: the closest partner in the fitted list and its Rayleigh
   period T_R = 1 / |f_i - f_j|, against the span T of the valid samples.
2. Variance inflation from the state: the variance of each coefficient in P,
   divided by the variance it would have if its basis column were orthogonal to
   all others with the same samples, 1 / (1/P0 + sum G^2 / R). It is near 1 for a
   separated name and grows without bound for a name that the samples cannot tell
   from its partner. It accounts for gaps and irregular times. A column that the
   samples barely see (sum G^2 below 1e-3 of the median over columns) is given an
   infinite inflation; e.g. at 3-hourly sampling the sine column of S4 (4 cpd, the
   Nyquist frequency) vanishes at every sample.
3. Aliases: for a regular interval dt, the partner search also includes the apparent
   frequencies +-f_j + k/dt. The partner is then marked with '*'; e.g. at 3-hourly
   sampling 2SM6 (5.93 cpd) lands on 2SM2 (2.07 cpd), and no record length separates them.

Status (thresholds on the larger inflation of the cosine and sine coefficients):
    resolved    inflation <= 2
    marginal    2 < inflation <= 10
    unresolved  inflation > 10
In the D1 ensemble (sigma = 2 cm, 1000 realizations) the S2-K2 pair is spread
1.3 times the isolated value (variance 1.7) at T = 90 d, half its T_R.
"""
from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np

VIF_OK = 2.0
VIF_BAD = 10.0
NOINFO = 1e-3


def _nearest(f, i, dt_days):
    """Closest partner (index, frequency gap, alias flag); aliases need a regular dt_days."""
    d = np.abs(f - f[i])
    d[i] = np.inf
    j = int(np.argmin(d))
    best, alias = d[j], False
    if dt_days:
        fs = 1.0 / dt_days
        for sgn in (1.0, -1.0):
            x = f[i] - sgn * f
            r = np.abs(x - np.round(x / fs) * fs)
            if sgn > 0:
                r[i] = np.inf
                r[np.round(x / fs) == 0] = np.inf     # k = 0 is the Rayleigh partner
            elif f[i] == 0.0:
                r[i] = np.inf
            k = int(np.argmin(r))
            if r[k] < best:
                j, best, alias = k, r[k], True
    return j, best, alias


def resolvability(result=None, *, names: Optional[Sequence[str]] = None, speed_cpd=None,
                  P=None, gtg_diag=None, R=None, P0=None, t_first=None, t_last=None,
                  vif_ok: float = VIF_OK, vif_bad: float = VIF_BAD, warn: bool = True,
                  dt_days: Optional[float] = None):
    """Per-constituent resolvability of a KTide state.

    Pass a ``KTideResult`` (from ``fit_ktide``) or the pieces of a shared-P state.
    Returns a list of dicts: name, speed_cpd, T_days, partner, T_R_days, T_over_TR,
    inflation, status. Emits a warning naming unresolved and marginal constituents.
    dt_days: regular sampling interval in days; enables the alias partner search.
    """
    if result is not None:
        names = result.names
        speed_cpd = result.speed_cpd
        P = result.posterior_covariance
        gtg_diag = result.gtg_diag
        R, P0 = result.R, result.P0
        t_first, t_last = result.t_first_valid, result.t_last_valid
    names = list(names)
    f = np.asarray(speed_cpd, dtype=float)
    P = np.asarray(P, dtype=float)
    g = np.asarray(gtg_diag, dtype=float)
    T = float(t_last - t_first) if np.isfinite(t_first) and np.isfinite(t_last) else 0.0
    iso = 1.0 / (1.0 / P0 + g / R)                # variance of an orthogonal column
    infl = np.diag(P) / iso
    infl[g < NOINFO * np.median(g)] = np.inf      # column not seen by the samples
    infl[1::2][f == 0.0] = 1.0                    # Z0 sine column is zero by definition
    out = []
    for i, n in enumerate(names):
        j, dj, alias = _nearest(f, i, dt_days)
        TR = 1.0 / dj if dj > 1e-12 else np.inf
        vif = float(max(infl[2 * i], infl[2 * i + 1]))
        status = "resolved" if vif <= vif_ok else ("marginal" if vif <= vif_bad else "unresolved")
        out.append({"name": n, "speed_cpd": float(f[i]), "T_days": T,
                    "partner": names[j] + ("*" if alias else ""),
                    "T_R_days": float(TR), "T_over_TR": T / TR,
                    "inflation": vif, "status": status})
    if warn:
        bad = [r["name"] for r in out if r["status"] == "unresolved"]
        mid = [r["name"] for r in out if r["status"] == "marginal"]
        if bad or mid:
            warnings.warn(
                f"KTide record of {T:.1f} d: unresolved {bad or '-'}; marginal {mid or '-'}. "
                "Their amplitudes and phases are not separated from the listed partner; "
                "drop them from the list or extend the record (see resolvability()).",
                stacklevel=2)
    return out


def format_table(rows) -> str:
    """Plain-text table of ``resolvability`` output."""
    lines = [f"{'name':6s} {'partner':7s} {'T (d)':>8s} {'T_R (d)':>9s} {'T/T_R':>7s} {'inflation':>10s}  status"]
    for r in rows:
        tr = "inf" if not np.isfinite(r["T_R_days"]) else f"{r['T_R_days']:.1f}"
        lines.append(f"{r['name']:6s} {r['partner']:7s} {r['T_days']:8.1f} {tr:>9s} "
                     f"{r['T_over_TR']:7.2f} {r['inflation']:10.3g}  {r['status']}")
    return "\n".join(lines)
