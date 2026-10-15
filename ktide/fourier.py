"""KTide on the Fourier grid f_k = k/T of a window whose length T is known.

The named tidal list is replaced by the bins k/T (cycles per day), all of them or a
band. Two paths give the same least-squares coefficients on the same basis:

* Regular and complete samples (t_n = t_0 + n dt, n = 0..N-1, T = N dt): the bins
  are orthogonal over the window, so with Q = 0 the terminal P is diagonal and known
  before the first sample, P_jj = (1/P0 + sum_n G_nj^2 / R)^-1. Only the running sums
  b_j = sum_n G_nj d_n / R are kept (``streaming_fourier``); m = P b. For large P0/R
  this is the discrete Fourier transform of the window, and keeping only a band of
  bins and summing them back is the rectangular band-pass of an FFT.

* Gaps or irregular times: the bins are not orthogonal over the samples, P is full,
  and the ordinary KTide update (``fit_ktide``) gives the least-squares answer for the
  bins in the list. Energy at frequencies outside the list is no longer orthogonal to
  the basis and leaks into it (as in a Lomb-Scargle periodogram), so the band series
  is a band-limited least-squares fit, not an ideal band-pass. ``ktide.resolve`` gives
  the variance inflation of every bin for the samples actually received.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .fit import fit_ktide


def freq_grid(T_days: float, dt_days: Optional[float] = None, band: Optional[Sequence[float]] = None,
              k_max: Optional[int] = None):
    """Bins k/T (cpd) and names 'F0000', 'F0001', ...

    T_days : window length (for regular samples, N dt).
    dt_days : sample interval; sets the Nyquist bin k = floor(T / (2 dt)).
    band : (f_lo, f_hi) in cpd, inclusive; None keeps every bin up to Nyquist (or k_max).
    """
    if k_max is None:
        if dt_days is None:
            raise ValueError("give dt_days or k_max")
        k_max = int(np.floor(T_days / (2.0 * dt_days) + 1e-9))
    k = np.arange(0, k_max + 1)
    f = k / float(T_days)
    if band is not None:
        lo, hi = band
        keep = (f >= lo - 1e-12) & (f <= hi + 1e-12)
        k, f = k[keep], f[keep]
    return [f"F{kk:04d}" for kk in k], f, k


def _basis(t_rel, f):
    """Columns cos, sin interleaved (KTide order), float64."""
    th = 2.0 * np.pi * np.outer(np.asarray(t_rel, dtype=np.float64), f)
    G = np.empty((th.shape[0], 2 * len(f)))
    G[:, 0::2] = np.cos(th)
    G[:, 1::2] = np.sin(th)
    return G


def streaming_fourier(time_dnum, data, speed_cpd, *, R=1e-3, P0=1e5, chunk=4096):
    """Diagonal-P path for regular, complete windows: running sums only.

    data : (nt,) or (nt, n_cells), no NaN. Returns dict with m (2M, n), P_diag (2M,),
    amp, phase_deg, gtg_diag, t_first_valid, t_last_valid, R, P0.
    Memory is 2M numbers per cell, independent of nt.
    """
    t = np.asarray(time_dnum, dtype=np.float64).ravel()
    y = np.asarray(data, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if not np.isfinite(y).all():
        raise ValueError("streaming_fourier needs complete samples; use fit_band for gaps")
    f = np.asarray(speed_cpd, dtype=np.float64)
    b = np.zeros((2 * len(f), y.shape[1]))
    gtg = np.zeros(2 * len(f))
    for s in range(0, len(t), chunk):                  # stands for one map at a time
        G = _basis(t[s:s + chunk] - t[0], f)
        b += G.T @ y[s:s + chunk] / R
        gtg += (G * G).sum(axis=0)
    p = 1.0 / (1.0 / P0 + gtg / R)
    m = p[:, None] * b
    # sine columns of k = 0 and of the Nyquist bin vanish at every sample (round-off
    # only): keep the prior mean 0 and variance P0 there
    dead = gtg < 1e-12 * gtg.max()
    p[dead] = P0
    m[dead] = 0.0
    a, s_ = m[0::2], m[1::2]
    return {"m": m, "P_diag": p, "amp": np.hypot(a, s_),
            "phase_deg": np.mod(np.degrees(np.arctan2(s_, a)), 360.0),
            "gtg_diag": gtg, "t_first_valid": float(t[0]), "t_last_valid": float(t[-1]),
            "R": R, "P0": P0}


def fit_band(time_dnum, data, speed_cpd, names=None, *, R=1e-3, P0=1e5, epoch_dnum=None):
    """Full-P KTide update on the listed bins (gaps as NaN, any time stamps)."""
    f = np.asarray(speed_cpd, dtype=np.float64)
    if names is None:
        names = [f"F{i:04d}" for i in range(len(f))]
    return fit_ktide(time_dnum, data, list(names), f, nodal_mode="none", R=R, P0=P0,
                     epoch_dnum=epoch_dnum)


def synthesize(m, speed_cpd, time_dnum, t0):
    """Band series sum_j G_j(t) m_j at the given times (m: (2M,) or (2M, n))."""
    G = _basis(np.asarray(time_dnum, dtype=np.float64) - t0, np.asarray(speed_cpd, dtype=np.float64))
    return G @ m


# ---------------------------------------------------------------------------
# Windowed band coefficients and cross-spectra for many stations (EGF use)
# ---------------------------------------------------------------------------

def window_band_coeffs(t_days, Y, T_win, band, dt_days, *, R=1e-3, P0=1e5, min_valid=0.8, vif_bad=10.0):
    """Band coefficients X (complex) of every station in consecutive windows of length T_win.

    t_days : (nt,) sample times in days (any origin; regular grid of step dt_days, NaN = missing in Y).
    Y : (nt, n_st) series (e.g. tide residual), NaN for missing.
    T_win : window length in days (e.g. 1.0). band : (f_lo, f_hi) in cycles per day.
    Within a window the bins f_k = k / T_win in the band are fitted by least squares on the valid
    samples of each station (Q = 0 KTide terminal state, done in closed form). Complete windows give the
    DFT coefficients of the window; windows with gaps give the band-limited least-squares fit, and the
    variance inflation gamma of every bin says whether the gaps let the bins be separated.

    Returns dict:
      f : (nb,) bin frequencies (cpd); t0 : (nw,) window starts (days)
      X : (nw, n_st, nb) complex, x(t) = Re[X exp(i 2 pi f (t - t0))]; NaN where the window is rejected
      gamma_max : (nw, n_st) largest inflation over the bins; frac : (nw, n_st) valid fraction
      ok : (nw, n_st) bool, frac >= min_valid and gamma_max <= vif_bad
    """
    t = np.asarray(t_days, dtype=np.float64).ravel()
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n_per = int(round(T_win / dt_days))
    _, f, _ = freq_grid(T_win, dt_days=dt_days, band=band)
    nb, ns = len(f), Y.shape[1]
    nw = len(t) // n_per
    X = np.full((nw, ns, nb), np.nan + 1j * np.nan)
    gmax = np.full((nw, ns), np.inf)
    frac = np.zeros((nw, ns))
    t0s = np.empty(nw)
    for w in range(nw):
        sl = slice(w * n_per, (w + 1) * n_per)
        tw = t[sl]
        t0s[w] = tw[0]
        G = _basis(tw - tw[0], f)
        for s in range(ns):
            y = Y[sl, s]
            v = np.isfinite(y)
            frac[w, s] = v.mean()
            if frac[w, s] < min_valid:
                continue
            Gv = G[v]
            A = np.eye(2 * nb) / P0 + Gv.T @ Gv / R
            b = Gv.T @ y[v] / R
            try:
                P = np.linalg.inv(A)
            except np.linalg.LinAlgError:
                continue
            m = P @ b
            g = (Gv * Gv).sum(axis=0)
            iso = 1.0 / (1.0 / P0 + g / R)
            infl = np.diag(P) / iso
            infl[g < 1e-3 * np.median(g)] = np.inf
            gmax[w, s] = float(infl.max())
            X[w, s] = m[0::2] - 1j * m[1::2]
    ok = (frac >= min_valid) & (gmax <= vif_bad)
    X[~ok] = np.nan
    return {"f": f, "t0": t0s, "X": X, "gamma_max": gmax, "frac": frac, "ok": ok}


def band_cross_spectra(X, *, whiten=False, eps=0.0):
    """Window-averaged cross-spectra S_ij(f) = < conj(X_i) X_j > over windows where both i and j are ok.

    X : (nw, n_st, nb) from window_band_coeffs. whiten : divide each X by |X| (per window, station, bin)
    before averaging (spectral whitening). Returns S (n_st, n_st, nb) complex, N (n_st, n_st) windows used,
    and coherence-squared coh2 (n_st, n_st, nb) = |S_ij|^2 / (S_ii S_jj).
    """
    Xw = X / (np.abs(X) + eps) if whiten else X
    ok = np.isfinite(Xw).all(axis=2)                           # (nw, n_st)
    Z = np.where(ok[:, :, None], Xw, 0.0)
    S = np.einsum('wif,wjf->ijf', np.conj(Z), Z)
    N = ok.T.astype(float) @ ok.astype(float)
    S = S / np.maximum(N, 1)[:, :, None]
    d = np.real(np.einsum('iif->if', S))
    coh2 = np.abs(S) ** 2 / np.maximum(d[:, None, :] * d[None, :, :], 1e-300)
    return S, N, coh2


def band_ccf(S, f, lags_days):
    """Band-limited cross-correlation C_ij(tau) = 1/2 sum_k Re[S_ij(f_k) exp(i 2 pi f_k tau)].

    With S_ij = <conj(X_i) X_j>, C_ij(tau) = < x_i(t) x_j(t + tau) >: a peak at tau > 0 means the signal
    at j lags the signal at i (travel from i to j). lags_days : (nl,). Returns (n_st, n_st, nl).
    """
    ph = np.exp(2j * np.pi * np.outer(f, np.asarray(lags_days, dtype=np.float64)))   # (nb, nl)
    return 0.5 * np.real(np.einsum('ijf,fl->ijl', S, ph))
