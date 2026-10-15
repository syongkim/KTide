"""Foreman (1977) constituent table and satellite nodal corrections, for any location.

The table (146 constituents, satellite and shallow-water definitions) is the one distributed with
T_TIDE (Pawlowicz et al. 2002) and UTide (Codiga 2011); ``data/foreman_constants.npz`` was exported from
UTide 0.3.1 (MIT license, see data/README). ``fuv`` follows UTide ``harmonics.FUV`` (from T_TIDE
``t_vuf.m``) for the nodal/satellite factor F and phase U; the astronomical argument V is not used,
because KTide phases are local at the epoch of the fit.

``standard_constituents()`` returns the 69 names that T_TIDE/UTide consider for automatic selection
(the Foreman standard list: long-period, diurnal, semidiurnal, ter- to eighth-diurnal and the main
shallow-water compounds). KTide fits the whole list from the first sample and reports which names the
record separates (``ktide.resolve``); no regional pre-selection is made.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "foreman_constants.npz")
_T = None

# Explanatory Supplement coefficients (deg, deg/day, ...), as in T_TIDE t_astron / UTide ut_astron
_COEFS = np.array([
    [270.434164, 13.1763965268, -0.0000850, 0.000000039],    # s
    [279.696678, 0.9856473354, 0.00002267, 0.000000000],     # h
    [334.329556, 0.1114040803, -0.0007739, -0.00000026],     # p
    [-259.183275, 0.0529539222, -0.0001557, -0.000000050],   # np (negative node longitude)
    [281.220844, 0.0000470684, 0.0000339, 0.000000070],      # pp
])


def _table():
    global _T
    if _T is None:
        z = np.load(_DATA)
        _T = {k: z[k] for k in z.files}
        name = [str(n) for n in _T["name"]]
        _T["index"] = {n: i for i, n in enumerate(name)}
        ish = _T["ishallow"]
        k = np.flatnonzero(np.isfinite(ish))
        _T["kshallow"] = k
        _T["ishallow0"] = ish[k].astype(int) - 1
        _T["nshallow_k"] = _T["nshallow"][k].astype(int)
    return _T


def astron(dnum):
    """Astronomical arguments (tau, s, h, p, np, pp) in cycles at MATLAB datenums (UTC). (6, nt)"""
    jd = np.atleast_1d(np.asarray(dnum, dtype=np.float64)).ravel() - 366.0   # MATLAB -> Python ordinal
    d = jd - 693595.5
    D = d / 10000.0
    args = np.vstack((np.ones_like(jd), d, D * D, D ** 3))
    a = np.fmod(_COEFS @ args / 360.0, 1.0)
    tau = jd % 1 + a[1] - a[0]
    return np.vstack((tau, a))


def fuv(names: Sequence[str], dnum, lat: float = 30.0):
    """Nodal/satellite amplitude factor F (nt, nc) and phase U (nt, nc, radians) at MATLAB datenums.

    lat : latitude (deg N) for the satellites with a latitude factor (|lat| < 5 is set to 5, as T_TIDE).
    For a grid sharing one covariance, use one representative latitude (the basis must be common).
    """
    T = _table()
    idx = [T["index"][str(n).strip().upper()] if str(n).strip().upper() in T["index"] else None for n in names]
    missing = [n for n, i in zip(names, idx) if i is None]
    if missing:
        raise KeyError(f"not in the Foreman table: {missing}")
    t = np.atleast_1d(np.asarray(dnum, dtype=np.float64)).ravel()
    astro = astron(t)
    if abs(lat) < 5:
        lat = np.sign(lat) * 5 if lat != 0 else 5.0
    slat = np.sin(np.deg2rad(lat))
    rr = T["sat_amprat"].copy()
    j = T["sat_ilatfac"] == 1
    rr[j] *= 0.36309 * (1.0 - 5.0 * slat ** 2) / slat
    j = T["sat_ilatfac"] == 2
    rr[j] *= 2.59808 * slat
    uu = T["sat_deldood"] @ astro[3:6, :] + T["sat_phcorr"][:, None]
    uu = np.fmod(uu, 1.0)
    mat = rr[:, None] * np.exp(1j * 2 * np.pi * uu)
    nfreq = len(T["isat"])
    F = np.ones((nfreq, len(t)), dtype=complex)
    ic = T["sat_iconst"] - 1
    for ii in np.unique(ic):
        F[ii] = 1 + mat[ic == ii].sum(axis=0)
    U = np.angle(F) / (2 * np.pi)
    F = np.abs(F)
    for i0, nsh, k in zip(T["ishallow0"], T["nshallow_k"], T["kshallow"]):
        ik = i0 + np.arange(nsh)
        jj = T["sh_iname"][ik] - 1
        e1 = T["sh_coef"][ik, None]
        F[k] = np.prod(F[jj] ** np.abs(e1), axis=0)
        U[k] = np.sum(U[jj] * e1, axis=0)
    sel = np.array(idx)
    return F[sel].T, (2 * np.pi * U[sel]).T


@dataclass
class StandardSet:
    names: List[str]
    speed_cpd: np.ndarray
    speed_cph: np.ndarray
    nodal: str = "foreman"
    lat_ref: float = 30.0
    source: str = "Foreman (1977) standard list (T_TIDE/UTide automatic-selection candidates)"
    amp_m: Optional[np.ndarray] = field(default=None)
    phase_deg: Optional[np.ndarray] = field(default=None)


def standard_constituents(lat_ref: float = 30.0, extra: Sequence[str] = ()) -> StandardSet:
    """The 69 Foreman standard names (Z0 ... M8), plus any ``extra`` names from the 146-name table."""
    T = _table()
    names = [str(n) for n, k in zip(T["name"], T["kmpr"]) if str(k).strip() != ""]
    for e in extra:
        e = str(e).strip().upper()
        if e not in T["index"]:
            raise KeyError(e)
        if e not in names:
            names.append(e)
    cph = np.array([T["freq_cph"][T["index"][n]] for n in names], dtype=np.float64)
    # KTide convention (ConstituentSet): speed_cph is the angular speed in deg/h (M2 = 28.984)
    return StandardSet(names=names, speed_cpd=cph * 24.0, speed_cph=cph * 360.0, lat_ref=float(lat_ref))


def speed_cpd(names: Sequence[str]) -> np.ndarray:
    T = _table()
    return np.array([T["freq_cph"][T["index"][str(n).strip().upper()]] * 24.0 for n in names])
