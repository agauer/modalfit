#!/usr/bin/env python3
"""
Model Predictor
===============
Generates predicted spectra for SE, XRR, and QCM from a slab-model JSON file.
"""

import json
import os
import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from scipy.interpolate import interp1d

# ── Optional: pandas for experimental data loaders ───────────────────────────
try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

# ── Third-party physics backends ──────────────────────────────────────────────
try:
    from refellips.dispersion import RI as RE_RI, load_material as RE_load_material
    from refellips.reflect_modelSE import ReflectModelSE as RE_ModelSE
    from refellips.structureSE import SlabSE as RE_Slab
    _HAS_REFELLIPS = True
except ImportError:
    _HAS_REFELLIPS = False

try:
    import periodictable
    from refnx.reflect import SLD, MaterialSLD, Structure, ReflectModel, Slab as RN_Slab
    _HAS_REFNX = True
except ImportError:
    _HAS_REFNX = False

# ── Physical constants ────────────────────────────────────────────────────────
HC_EV_NM   = 1239.84193
C_LIGHT    = 2.99792458e8
H_BAR      = 1.05457e-34


# ═══════════════════════════════════════════════════════════════════════════════
# 0.  VALIDATION INFRASTRUCTURE
# ═══════════════════════════════════════════════════════════════════════════════

class ModelInputError(ValueError):
    """Raised when a slab model JSON is missing data required for a prediction."""


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  OPTICAL DISPERSION
# ═══════════════════════════════════════════════════════════════════════════════

def _param_val(p):
    if isinstance(p, dict):
        return p.get("value")
    return p

def nk_scalar(entry, wl_nm):
    params = entry.get("optical", {}).get("params", {})
    n = float(params.get("n") or 1.0)
    k = float(params.get("k") or 0.0)
    return np.full(len(wl_nm), n + 1j * k)

def nk_cauchy(params, wl_nm):
    wl_um = wl_nm / 1000.0
    A  = float(_param_val(params.get("A",   {"value": 1.5})) or 1.5)
    B  = float(_param_val(params.get("B",   {"value": 0.0})) or 0.0)
    C  = float(_param_val(params.get("C",   {"value": 0.0})) or 0.0)
    kA = float(_param_val(params.get("k_A", {"value": 0.0})) or 0.0)
    kB = float(_param_val(params.get("k_B", {"value": 0.0})) or 0.0)
    n = A + B / wl_um**2 + C / wl_um**4
    k = kA + kB / wl_um**2
    return n + 1j * k

def nk_sellmeier(params, wl_nm):
    wl_um  = wl_nm / 1000.0
    lam2   = wl_um**2
    n2     = np.ones(len(wl_nm), dtype=complex)
    for term in params.get("terms", []):
        Bv = float(_param_val(term.get("B", {"value": 0.0})) or 0.0)
        Cv = float(_param_val(term.get("C", {"value": 0.0})) or 0.0)
        denom = lam2 - Cv
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        n2 += Bv * lam2 / denom
    return np.sqrt(n2.astype(complex))

def nk_lorentz(params, wl_nm):
    E       = HC_EV_NM / wl_nm
    eps_inf = float(params.get("eps_inf") or 1.0)
    eps     = np.full(len(wl_nm), eps_inf, dtype=complex)
    for osc in params.get("oscillators", []):
        Av  = float(_param_val(osc.get("amplitude",    {"value": 0.0})) or 0.0)
        E0v = float(_param_val(osc.get("resonance_eV", {"value": 1.0})) or 1.0)
        Gv  = float(_param_val(osc.get("broadening_eV",{"value": 0.1})) or 0.1)
        eps += Av * E0v**2 / (E0v**2 - E**2 - 1j * Gv * E)
    return np.sqrt(eps)

def nk_tabulated(params, wl_nm, label="<unknown>"):
    fpath = params.get("file", "")
    if not fpath:
        raise ModelInputError(
            f"Layer '{label}': optical model is 'Tabulated n,k' but no file path is set.")
    resolved = _resolve_nk_path(fpath, "")
    if not os.path.isfile(resolved):
        raise ModelInputError(
            f"Layer '{label}': tabulated n,k file not found:\n  {fpath}")
    fpath = resolved
    try:
        data = np.loadtxt(fpath, delimiter=",", skiprows=1)
    except Exception as exc:
        raise ModelInputError(
            f"Layer '{label}': could not read n,k file '{fpath}'.\n"
            f"Expected CSV with header and three columns: wavelength_nm, n, k.\n"
            f"Parser error: {exc}") from exc
    if data.ndim != 2 or data.shape[1] < 3:
        raise ModelInputError(
            f"Layer '{label}': n,k file must have at least three columns (wavelength_nm, n, k).")
    wl_ref, n_ref, k_ref = data[:, 0], data[:, 1], data[:, 2]
    fn = interp1d(wl_ref, n_ref, kind="linear",
                  bounds_error=False, fill_value=(n_ref[0], n_ref[-1]))
    fk = interp1d(wl_ref, k_ref, kind="linear",
                  bounds_error=False, fill_value=(k_ref[0], k_ref[-1]))
    return fn(wl_nm) + 1j * fk(wl_nm)

def get_nk(entry, wl_nm):
    label   = entry.get("label", "<unknown>")
    optical = entry.get("optical", {})
    model   = optical.get("model", "scalar")
    params  = optical.get("params", {})
    if model == "scalar":
        return nk_scalar(entry, wl_nm)
    elif model == "Cauchy":
        return nk_cauchy(params, wl_nm)
    elif model == "Sellmeier":
        return nk_sellmeier(params, wl_nm)
    elif model == "Lorentz":
        return nk_lorentz(params, wl_nm)
    elif model == "Tabulated n,k":
        return nk_tabulated(params, wl_nm, label=label)
    else:
        n = float(params.get("n") or entry.get("n") or 1.0)
        k = float(params.get("k") or entry.get("k") or 0.0)
        return np.full(len(wl_nm), n + 1j * k)


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  SE
# ═══════════════════════════════════════════════════════════════════════════════

def _layer_thickness_A(entry):
    st  = entry.get("structural", {})
    val = _param_val(st.get("thickness", {}) if isinstance(st, dict) else {})
    return float(val) if val is not None else 0.0

def _resolve_nk_path(fpath, json_dir=""):
    if not fpath:
        return fpath
    if os.path.isfile(fpath):
        return fpath
    if json_dir:
        candidate = os.path.join(json_dir, fpath)
        if os.path.isfile(candidate):
            return candidate
    return fpath

def _make_refellips_ri(entry, wl_nm):
    label   = entry.get("label", "<unknown>")
    optical = entry.get("optical", {}) or {}
    model   = optical.get("model", "scalar")
    params  = optical.get("params", {}) or {}

    if model == "scalar":
        n_val = float(params.get("n") or entry.get("n") or 1.0)
        k_val = float(params.get("k") or entry.get("k") or 0.0)
        return RE_RI((n_val, k_val))

    if model == "Tabulated n,k":
        fpath    = params.get("file", "")
        json_dir = entry.get("_json_dir", "")
        fpath    = _resolve_nk_path(fpath, json_dir)
        try:
            data = np.loadtxt(fpath, delimiter=",", skiprows=1)
        except Exception as exc:
            raise ModelInputError(
                f"Layer '{label}': could not read n,k file '{fpath}': {exc}") from exc
        wl_um = data[:, 0]
        n_col = data[:, 1]
        k_col = data[:, 2] if data.shape[1] > 2 else np.zeros_like(n_col)
        return RE_RI((wl_um, n_col, k_col))

    nk_arr = get_nk(entry, wl_nm)
    wl_um  = wl_nm / 1000.0
    return RE_RI((wl_um, np.real(nk_arr), np.imag(nk_arr)))

def validate_se_stack(stack):
    errors = []
    if len(stack) < 1:
        raise ModelInputError("SE: stack is empty.")
    se_entries = [e for e in stack if e.get("role") != "substrate"]
    for entry in se_entries:
        role  = entry.get("role", "layer")
        label = entry.get("label", "<unknown>")
        opt   = entry.get("optical", {}) or {}
        model = opt.get("model", "scalar")
        params = opt.get("params", {}) or {}
        if model == "Tabulated n,k":
            fpath    = params.get("file", "")
            json_dir = entry.get("_json_dir", "")
            resolved = _resolve_nk_path(fpath, json_dir)
            if not fpath:
                errors.append(f"  • [{role}] '{label}': optical model is 'Tabulated n,k' but no file path is set.")
            elif not os.path.isfile(resolved):
                errors.append(f"  • [{role}] '{label}': tabulated n,k file not found:\n      {fpath}\n      (looked in: {resolved})")
        elif model == "Cauchy":
            A_val = _param_val(params.get("A", {}))
            if A_val is None:
                errors.append(f"  • [{role}] '{label}': Cauchy model requires the 'A' coefficient.")
        elif model == "Lorentz":
            if not params.get("oscillators"):
                errors.append(f"  • [{role}] '{label}': Lorentz model has no oscillators defined.")
        if role == "layer":
            d = _layer_thickness_A(entry)
            if d <= 0:
                errors.append(f"  • [layer] '{label}': thickness is zero or missing.")
    if errors:
        raise ModelInputError("SE model validation failed — fix the following before running:\n" + "\n".join(errors))

def compute_se(stack, wl_nm, aoi_deg=70.0):
    if not _HAS_REFELLIPS:
        raise ImportError("refellips is required for SE predictions.\nInstall with:  pip install refellips")
    if not _HAS_REFNX:
        raise ImportError("refnx is required for SE predictions.\nInstall with:  pip install refnx")
    validate_se_stack(stack)
    ri_ambient   = _make_refellips_ri(stack[0], wl_nm)
    ri_substrate = _make_refellips_ri(stack[-1], wl_nm)
    film_layers  = [e for e in stack if e.get("role") == "layer"]
    slabs = []
    for layer in film_layers:
        d_A   = _layer_thickness_A(layer)
        st    = layer.get("structural", {}) or {}
        rvd   = st.get("roughness", {})
        rough = float(_param_val(rvd) if isinstance(rvd, dict) else (rvd or 0.0))
        ri    = _make_refellips_ri(layer, wl_nm)
        slabs.append(RE_Slab(d_A, ri, rough, name=layer.get("label", "layer")))
    # Create stack with ambient | layer1 | layer2 | ... | substrate
    structure = ri_ambient
    for slab in slabs:
        slab.thick.setp(vary=True, bounds=(0, 1000))    # Allow thickness to vary in fits
        slab.rough.setp(vary=True, bounds=(0, 100))     # Allow roughness to vary in fits
        structure = structure | slab
    structure = structure | ri_substrate
    se_model = RE_ModelSE(structure)
    psi, delta = se_model(np.c_[wl_nm, np.full_like(wl_nm, aoi_deg)])
    return np.asarray(psi, dtype=float), np.asarray(delta, dtype=float) % 360


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  XRR
# ═══════════════════════════════════════════════════════════════════════════════

def _get_sld(entry):
    role  = entry.get("role", "layer")
    label = entry.get("label", "<unknown>")
    sc    = entry.get("scattering", {}) or {}
    sld_r_d = sc.get("sld_real", {})
    sld_i_d = sc.get("sld_imag", {})
    sld_rv  = _param_val(sld_r_d) if isinstance(sld_r_d, dict) else sld_r_d
    sld_iv  = _param_val(sld_i_d) if isinstance(sld_i_d, dict) else sld_i_d
    if sld_rv is None:
        if role == "ambient":
            return 0.0, 0.0
        raise ModelInputError(
            f"XRR [{role}] '{label}': 'sld_real' is missing.\n"
            f"Typical values: air=0, water=9.46, SiO₂=18.9, Si=20.1, Au=119.")
    return float(sld_rv), float(sld_iv or 0.0)

def validate_xrr_stack(stack):
    errors = []
    if len(stack) < 2:
        raise ModelInputError("XRR: stack must have at least an ambient and substrate entry.")
    for entry in stack:
        role  = entry.get("role", "layer")
        label = entry.get("label", "<unknown>")
        sc    = entry.get("scattering", {}) or {}
        sld_r_d = sc.get("sld_real", {})
        sld_rv  = _param_val(sld_r_d) if isinstance(sld_r_d, dict) else sld_r_d
        if sld_rv is None and role != "ambient":
            errors.append(f"  • [{role}] '{label}': sld_real is missing.")
        if role == "layer":
            d = _layer_thickness_A(entry)
            if d <= 0:
                errors.append(f"  • [layer] '{label}': thickness is zero or missing.")
    if errors:
        raise ModelInputError("XRR model validation failed:\n" + "\n".join(errors))

def compute_xrr(stack, Q_arr, energy_keV=8.04):
    if not _HAS_REFNX:
        raise ImportError("refnx is required for XRR predictions.\nInstall with:  pip install refnx")
    sld_ambient = SLD(_get_sld(stack[0])[0], name=stack[0].get("label", "bulk_medium"))
    sld_substrate = SLD(_get_sld(stack[-1])[0], name=stack[-1].get("label", "substrate"))
    validate_xrr_stack(stack)
    film_layers  = [e for e in stack if e.get("role") == "layer"]
    slabs = []
    for entry in film_layers:
        role  = entry.get("role", "layer")
        label = entry.get("label", role)
        sld_r, sld_i = _get_sld(entry)
        sld_obj = SLD(sld_r+sld_i*1j, name=label)
        st    = entry.get("structural", {}) or {}
        rvd   = st.get("roughness", {})
        rough = float(_param_val(rvd) if isinstance(rvd, dict) else (rvd or 0.0))
        d_A = _layer_thickness_A(entry)
        slabs.append(sld_obj(d_A, rough))
    # Create stack with ambient | layer1 | layer2 | ... | substrate
    structure = sld_substrate
    for layer in reversed(slabs):
        layer.thick.setp(vary=True, bounds=(0, 1000))   # Allow thickness to vary in fits
        layer.rough.setp(vary=True, bounds=(0, 100))    # Allow roughness to vary in fits
        structure = structure | layer
    structure = structure | sld_ambient
    model = ReflectModel(structure, scale=1, bkg=3.0e-6, dq=1.0)
    print(model)
    return np.asarray(model(Q_arr), dtype=float)


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  QCM
# ═══════════════════════════════════════════════════════════════════════════════

def _qcm_substrate_params(stack):
    for entry in stack:
        if entry.get("role") == "substrate":
            qcm_s = entry.get("qcm_substrate") or {}
            rho_q = float(qcm_s.get("density",   2648.0) or 2648.0)
            Z_q   = float(qcm_s.get("impedance", 8.80e6) or 8.80e6)
            return rho_q, Z_q
    return 2648.0, 8.80e6

def _qcm_ambient_params(stack):
    for entry in stack:
        if entry.get("role") == "ambient":
            ve = entry.get("viscoelastic", {}) or {}
            rho_d = ve.get("density",   {})
            eta_d = ve.get("viscosity", {})
            rho_f = _param_val(rho_d) if isinstance(rho_d, dict) else rho_d
            eta_f = _param_val(eta_d) if isinstance(eta_d, dict) else eta_d
            return (float(rho_f) if rho_f is not None else 1.2,
                    float(eta_f) if eta_f is not None else 1.81e-5)
    return 1.2, 1.81e-5

def _voigt_layer_impedance(f, entry):
    ve  = entry.get("viscoelastic", {}) or {}
    rho_d = ve.get("density",   {})
    eta_d = ve.get("viscosity", {})
    Gp_d  = ve.get("modulus_storage", {})
    Gpp_d = ve.get("modulus_loss",    {})
    rho  = _param_val(rho_d  if isinstance(rho_d,  dict) else rho_d)
    eta  = _param_val(eta_d  if isinstance(eta_d,  dict) else eta_d)
    Gp   = _param_val(Gp_d   if isinstance(Gp_d,  dict) else Gp_d)
    Gpp  = _param_val(Gpp_d  if isinstance(Gpp_d, dict) else Gpp_d)
    rho  = float(rho)  if rho  is not None else 1200.0
    Gp   = float(Gp)   if Gp   is not None else 1e6
    Gpp  = float(Gpp)  if Gpp  is not None else Gp * 0.1
    eta  = float(eta)  if eta  is not None else Gpp / (2 * np.pi * f + 1e-30)
    omega = 2 * np.pi * f
    G_star = Gp + 1j * (Gpp + omega * eta)
    Z_L = np.sqrt(rho * G_star + 0j)
    if np.real(Z_L) < 0:
        Z_L = -Z_L
    return Z_L

def validate_qcm_stack(stack):
    errors = []
    for entry in stack:
        role  = entry.get("role", "layer")
        label = entry.get("label", "<unknown>")
        if role != "layer":
            continue
        ve = entry.get("viscoelastic", {}) or {}
        gp_d = ve.get("modulus_storage", {})
        gp   = _param_val(gp_d) if isinstance(gp_d, dict) else gp_d
        if gp is None:
            errors.append(f"  • [layer] '{label}': viscoelastic.modulus_storage (G′) is missing.")
        rho_d = ve.get("density", {})
        rho   = _param_val(rho_d) if isinstance(rho_d, dict) else rho_d
        if rho is None:
            errors.append(f"  • [layer] '{label}': viscoelastic.density (ρ) is missing.")
        d = _layer_thickness_A(entry)
        if d <= 0:
            errors.append(f"  • [layer] '{label}': structural.thickness is zero or missing.")
    if errors:
        raise ModelInputError("QCM model validation failed:\n" + "\n".join(errors))

SARK_R1_DEFAULT = 6.9
SARK_C0_DEFAULT = 56.8e-12

def _bvd_series_impedance(freq, R1, L1, C1):
    """
    Series impedance of the BVD motional arm: Zs = R1 + jωL1 + 1/(jωC1).

    This is what the SARK-110 measures after removing the static capacitance C0
    via open-circuit calibration.  At series resonance Xs = 0 and Rs = R1 (minimum).

    Returns complex Zs = Rs + j·Xs  (Ω)
    """
    omega = 2.0 * np.pi * freq
    return R1 + 1j * (omega * L1 - 1.0 / (omega * C1))


def compute_qcm(stack, f_fund=5e6, overtones=None, f_span_rel=2e-4, n_pts=500,
                C0=SARK_C0_DEFAULT, R1_base=SARK_R1_DEFAULT):
    """
    Compute the BVD series impedance Zs = Rs + j·Xs for each overtone.

    The SARK-110 outputs series resistance Rs and series reactance Xs.
    Rs has a minimum at resonance; Xs crosses zero (neg→pos) at resonance.

    Film loads shift the resonance frequency (via L1_eff) and increase Rs
    (via R1_eff) through the acoustic impedance mismatch at each interface.
    """
    if overtones is None:
        overtones = list(range(1, 18, 2))
    validate_qcm_stack(stack)
    rho_q, Z_q = _qcm_substrate_params(stack)
    rho_f, eta_f = _qcm_ambient_params(stack)
    film_layers = [e for e in stack if e.get("role") not in ("ambient", "substrate")]
    results = {}
    for n in overtones:
        fn      = n * f_fund
        omega_n = 2 * np.pi * fn
        # Motional capacitance from electromechanical coupling (k² ≈ 7.74e-3 for AT-cut)
        k2  = 7.74e-3
        C1  = 8 * C0 * k2 / (n**2 * np.pi**2)
        L1  = 1.0 / (omega_n**2 * C1)

        # ── Acoustic load from film layers (transfer-matrix) ──────────────────
        Z_load = 0.0 + 0j
        for layer in film_layers:
            d_A   = _layer_thickness_A(layer)
            d_m   = d_A * 1e-10                          # Å → m
            Z_L   = _voigt_layer_impedance(fn, layer)
            if abs(Z_L) < 1e-30:
                continue
            rho_l = _layer_density(layer)
            k_L   = omega_n * np.sqrt(rho_l / (Z_L + 1e-30j))
            Z_load += 1j * Z_L * np.tan(k_L * d_m + 1e-30j)

        # ── Semi-infinite fluid load (Kanazawa–Gordon) ────────────────────────
        Z_fluid = (1 + 1j) * np.sqrt(rho_f * eta_f * omega_n / (2 * np.pi))
        Z_load += Z_fluid

        # ── Perturb motional L1 and R1 via the normalised load impedance ──────
        # dZ = Z_load / (Z_q · π · n)  (dimensionless complex perturbation)
        dZ     = Z_load / (Z_q * np.pi * n)
        L1_eff = L1 / (1.0 - 2.0 * np.imag(dZ))
        R1_eff = R1_base + 2.0 * np.real(dZ) * omega_n * L1

        # ── Loaded resonance and quality factor ───────────────────────────────
        f0_eff = 1.0 / (2 * np.pi * np.sqrt(L1_eff * C1))

        # ── Frequency sweep around the loaded resonance ───────────────────────
        f_lo  = f0_eff * (1 - f_span_rel)
        f_hi  = f0_eff * (1 + f_span_rel)
        f_arr = np.linspace(f_lo, f_hi, n_pts)

        # ── Full admittance Y = G + jB ───────────────────────────────────────────
        # The SARK-110 measures Zs = Rs + jXs (series impedance of the full
        # resonator including the static capacitance C0 in parallel).
        # We convert to admittance for plotting, which has the more intuitive
        # shape: G has a peak at resonance, B crosses zero at resonance.
        #
        # The full admittance:
        #   Y_total = 1/Zs_motional + jωC0   (C0 in parallel)
        #   G = Re(Y_total),  B = Im(Y_total)
        #
        # From measured Rs/Xs the same conversion applies:
        #   G = Rs/(Rs²+Xs²),   B = -Xs/(Rs²+Xs²)
        Zs_motional = _bvd_series_impedance(f_arr, R1_eff, L1_eff, C1)
        omega_arr   = 2.0 * np.pi * f_arr
        Y_total     = 1.0 / Zs_motional + 1j * omega_arr * C0
        G_model = np.real(Y_total)   # S — peak at resonance
        B_model = np.imag(Y_total)   # S — zero-crossing at resonance

        results[n] = {
            "f":     f_arr,
            "f_off": (f_arr - f0_eff) * 1e-3,   # kHz offset from loaded resonance
            "G":     G_model,                    # S — conductance, peak at resonance
            "B":     B_model,                    # S — susceptance, zero at resonance
            "Rs":    np.real(1.0 / Y_total),     # Ω — stored for reference
            "Xs":    np.imag(1.0 / Y_total),     # Ω — stored for reference
            "f0":    f0_eff,
            "R1":    R1_eff,
            "L1":    L1_eff,
            "C1":    C1,
        }
    return results

def _layer_density(entry):
    ve   = entry.get("viscoelastic", {}) or {}
    rho_d = ve.get("density", {})
    rho   = _param_val(rho_d) if isinstance(rho_d, dict) else rho_d
    return float(rho) if rho is not None else 1200.0


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  LOAD & NORMALISE SLAB MODEL JSON
# ═══════════════════════════════════════════════════════════════════════════════

def load_slab_model(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    stack = data.get("stack")
    if stack is None:
        ambient   = data.get("ambient",   {})
        substrate = data.get("substrate", {})
        layers    = data.get("layers",    [])
        ambient.setdefault("role",  "ambient")
        substrate.setdefault("role", "substrate")
        for i, lay in enumerate(layers):
            lay.setdefault("role", "layer")
            lay.setdefault("index", i + 1)
        stack = [ambient] + layers + [substrate]
    if stack:
        stack[0].setdefault("role", "ambient")
        stack[-1].setdefault("role", "substrate")
        for e in stack[1:-1]:
            e.setdefault("role", "layer")
    for e in stack:
        if "role" not in e:
            idx = e.get("index", 0)
            if idx == 0:
                e["role"] = "ambient"
            elif idx == -1:
                e["role"] = "substrate"
            else:
                e["role"] = "layer"
    json_dir = os.path.dirname(os.path.abspath(path))
    data["_json_dir"] = json_dir
    for e in stack:
        e["_json_dir"] = json_dir
    return stack, data


# ═══════════════════════════════════════════════════════════════════════════════
# 5.5  EXPERIMENTAL DATA LOADERS
# ═══════════════════════════════════════════════════════════════════════════════
#
# Each loader returns (data, metadata) where:
#   SE  — data: pd.DataFrame  columns: wavelength (nm), aoi (deg), psi (deg),
#                                       delta (deg), [psi_err], [delta_err]
#   XRR — data: pd.DataFrame  columns: angle (deg), intensity (counts), [err]
#               The plotting code converts 2θ → Q using  Q = 4π sin(θ)/λ_x
#               where λ_x comes from the metadata key MEAS_COND_WAVELENGTH_1
#               (Rigaku) or falls back to Cu-Kα = 1.5406 Å.
#   QCM — data: dict  n1 → pd.DataFrame(frequency Hz, conductance mS, susceptance mS)
#
# All loaders require pandas.  A clear ImportError is raised if it is missing.

def _require_pandas():
    if not _HAS_PANDAS:
        raise ImportError(
            "pandas is required to load experimental data files.\n"
            "Install it with:  pip install pandas"
        )


def loadJAW(filepath):
    """
    Load SE data from a JA Woollam VASE .dat file.

    The file contains three-line blocks per measurement point:
        line 0 (data)   : wavelength  aoi  psi  delta  psi_err  delta_err
        line 1 (unused) : same values in different units
        line 2 (unused) : same values in different units

    Returns
    -------
    data : pd.DataFrame
        columns: wavelength (nm), aoi (deg), psi (deg), delta (deg),
                 psi_err (deg), delta_err (deg)
    metadata : dict
    """
    _require_pandas()
    filepath = Path(filepath)
    data = pd.read_csv(
        filepath,
        delimiter='\t',
        skiprows=lambda x: x % 3 != 0,
        names=['wavelength (nm)', 'aoi (deg)', 'psi (deg)', 'delta (deg)',
               'psi_err (deg)', 'delta_err (deg)']
    )
    metadata = {}
    with open(filepath) as f:
        next(f)                         # skip blank first line
        metadata_line = f.readline().strip()
    meta_str  = metadata_line.replace("VASEmethod[", "").rstrip("]")
    meta_items = re.findall(r'([^=,\[]+)=([^,]+)', meta_str)
    metadata   = {k.strip(): v.strip() for k, v in meta_items}
    print(f"loadJAW: read {filepath.name}  "
          f"(start: {metadata.get('Measurement Start Time', 'unknown')})")
    return data, metadata


def loadRigaku(filepath):
    """
    Load XRR data from a Rigaku .ras file.

    Rigaku .ras files contain metadata lines starting with '*' AND section
    markers '*RAS_INT_START' / '*RAS_INT_END' that bracket the numeric data.
    This parser collects metadata first, then extracts only the numeric rows.

    Returns
    -------
    data : pd.DataFrame
        columns: angle (deg), intensity (counts), intensity_err (counts)
    metadata : dict
    """
    _require_pandas()
    filepath = Path(filepath)

    # ── Pass 1: collect metadata and locate data block ────────────────────────
    metadata   = {}
    data_lines = []
    inside     = False
    with open(filepath, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s == "*RAS_INT_START":
                inside = True
                continue
            if s == "*RAS_INT_END":
                inside = False
                continue
            if inside:
                if s and not s.startswith("*"):
                    data_lines.append(s)
                continue
            if s.startswith("*"):
                kv = s[1:].strip().split(" ", 1)
                if len(kv) == 2:
                    metadata[kv[0].strip()] = kv[1].strip()

    # ── Fallback: no RAS_INT_START marker — use all non-comment lines ─────────
    if not data_lines:
        with open(filepath, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("*"):
                    data_lines.append(s)

    # ── Pass 2: parse to float rows, skip any non-numeric leftovers ───────────
    rows = []
    for line in data_lines:
        parts = line.split()
        try:
            row = [float(p) for p in parts[:3]]
            if len(row) == 2:
                row.append(0.0)   # no error column in this file
            rows.append(row)
        except ValueError:
            continue   # skip section markers or other non-numeric lines

    if not rows:
        raise ValueError(
            f"loadRigaku: no numeric data found in {filepath.name}.\n"
            f"Check that the file is a valid Rigaku .ras file."
        )

    data = pd.DataFrame(
        rows,
        columns=["angle (deg)", "intensity (counts)", "intensity_err (counts)"]
    )
    print(f"loadRigaku: read {filepath.name}  ({len(rows)} points)  "
          f"(start: {metadata.get('MEAS_SCAN_START_TIME', 'unknown')})")
    return data, metadata


def loadIMES(filepath):
    """
    Load QCM conductance/susceptance data from an IMES directory.

    Expects a folder containing CSV files whose stems end with 'n<N>'
    (e.g. '20240101_sample_n1.csv', '...n3.csv', etc.).  Each CSV has
    a one-row header followed by columns:
        frequency (Hz), Rs (Ω), Xs (Ω)

    where Rs = series resistance  (minimum at resonance)
          Xs = series reactance   (zero-crossing at resonance, negative→positive)

    Returns
    -------
    data : dict  { 'n1': pd.DataFrame, 'n3': pd.DataFrame, … }
    metadata : None  (IMES CSVs carry no standard metadata block)
    """
    _require_pandas()
    filepath = Path(filepath)
    csv_files = sorted(filepath.glob('*.csv'))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {filepath.resolve()}")
    data = {}
    for fp in csv_files:
        # Read with the actual header row, rename columns by position.
        # IMES format: col 0 = frequency (Hz), col 1 = Rs (Ω), col 2 = Xs (Ω)
        df_raw = pd.read_csv(fp, delimiter=',', header=0)
        df_raw = df_raw.dropna(axis=1, how='all')   # drop ghost columns

        if df_raw.shape[1] < 3:
            raise ValueError(
                f"loadIMES: '{fp.name}' has only {df_raw.shape[1]} columns; "
                f"expected at least 3 (frequency, Rs, Xs)."
            )

        # Rename first three columns to canonical names
        col_map = {
            df_raw.columns[0]: 'frequency (Hz)',
            df_raw.columns[1]: 'Rs (Ohm)',
            df_raw.columns[2]: 'Xs (Ohm)',
        }
        df = df_raw.rename(columns=col_map)[
            ['frequency (Hz)', 'Rs (Ohm)', 'Xs (Ohm)']
        ].copy()

        # Coerce to numeric — stray header/footer lines become NaN and are dropped
        df = df.apply(pd.to_numeric, errors='coerce').dropna().reset_index(drop=True)

        if df.empty:
            raise ValueError(
                f"loadIMES: '{fp.name}' contains no numeric data after parsing."
            )

        match = re.search(r'(n\d+)$', fp.stem)
        if not match:
            raise ValueError(
                f"Filename '{fp.name}' does not end with an n# suffix "
                f"(e.g. _n1, _n3).  Cannot determine overtone number."
            )
        key = match.group(1)
        data[key] = df
        print(f"loadIMES: {fp.name}  ({len(df)} rows)  -> data['{key}']")
    return data, None


def angle_deg_to_Q(angle_deg, wavelength_A=1.5406):
    """
    Convert Rigaku 2θ angle (degrees) to momentum transfer Q (Å⁻¹).

    Q = 4π sin(θ) / λ   where θ = 2θ/2, λ in Å.

    The Rigaku metadata key 'MEAS_COND_WAVELENGTH_1' holds λ in Å if present.
    Falls back to Cu-Kα = 1.5406 Å.
    """
    theta_rad = np.radians(np.asarray(angle_deg) / 2.0)
    return 4.0 * np.pi * np.sin(theta_rad) / wavelength_A


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  GUI
# ═══════════════════════════════════════════════════════════════════════════════

OVERTONES = list(range(1, 18, 2))

DARK    = "#F2F2F2"
MID     = "#FFFFFF"
PANEL   = "#005228"
ACC1    = "#00853E"
ACC2    = "#005228"
ACC3    = "#C8A951"
TEXT    = "#1A1A1A"
SUBTEXT = "#4A4A4A"
BORDER  = "#BDBDBD"

SE_COLOR    = "#00853E"
XRR_COLOR   = "#007A87"
QCM_G_COLOR = "#C8A951"
QCM_B_COLOR = "#B84A2B"

OVERTONE_CMAP = plt.cm.viridis


class ModelPredictorApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("ORNL Model Predictor  —  SE · XRR · QCM")
        self.geometry("1700x900")
        self.configure(bg=DARK)
        self.resizable(True, True)

        self._stack    = None
        self._metadata = {}
        self._json_path = tk.StringVar(value="No model loaded")

        # Parameter adjuster widgets — rebuilt whenever a model is loaded
        self._param_widgets = {}   # label -> {thick_var, rough_var}
        self._update_after_id = None   # debounce handle

        # Experimental data — populated by _load_data()
        # Keys: "SE", "XRR", "QCM"
        # SE  → pd.DataFrame (wavelength nm, aoi deg, psi deg, delta deg …)
        # XRR → (pd.DataFrame, metadata_dict)
        # QCM → (dict{n-key → pd.DataFrame}, None)
        self._exp_data: dict = {}

        self._build_ui()
        self._apply_dark_style()
        self._check_dependencies()

    def _check_dependencies(self):
        missing = []
        if not _HAS_REFELLIPS:
            missing.append("refellips  (SE predictions: pip install refellips)")
        if not _HAS_REFNX:
            missing.append("refnx  (XRR + SE Slab: pip install refnx)")
        if missing:
            messagebox.showwarning(
                "Missing packages",
                "The following packages are not installed:\n\n"
                + "\n".join(f"  • {m}" for m in missing)
            )

    # ── Style ────────────────────────────────────────────────────────────────

    def _apply_dark_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".",
                         background=DARK, foreground=TEXT,
                         fieldbackground=MID, troughcolor=BORDER,
                         bordercolor=BORDER, darkcolor=BORDER,
                         lightcolor=MID, selectbackground=ACC1,
                         selectforeground="#ffffff", font=("Segoe UI", 9))
        style.configure("TFrame",      background=DARK)
        style.configure("TLabelframe", background=DARK, foreground=TEXT,
                         bordercolor=BORDER, relief="solid")
        style.configure("TLabelframe.Label", background=DARK, foreground=ACC1,
                         font=("Segoe UI", 9, "bold"))
        style.configure("TLabel",      background=DARK, foreground=TEXT)
        style.configure("TButton",     background=BORDER, foreground=TEXT,
                         padding=(8, 4), relief="flat")
        style.map("TButton",
                  background=[("active", ACC1)],
                  foreground=[("active", "#ffffff")])
        style.configure("TEntry",      fieldbackground=MID, foreground=TEXT,
                         insertcolor=TEXT, bordercolor=BORDER, relief="solid")
        style.configure("TSpinbox",    fieldbackground=MID, foreground=TEXT,
                         bordercolor=BORDER)
        style.configure("TCombobox",   fieldbackground=MID, foreground=TEXT,
                         bordercolor=BORDER)
        style.configure("TCheckbutton", background=DARK, foreground=TEXT)
        style.configure("TNotebook",   background=DARK, tabmargins=[2, 5, 2, 0],
                         bordercolor=BORDER)
        style.configure("TNotebook.Tab",
                         background=BORDER, foreground=SUBTEXT,
                         padding=[12, 4])
        style.map("TNotebook.Tab",
                  background=[("selected", ACC1)],
                  foreground=[("selected", "#ffffff")])
        style.configure("TScale",      background=DARK)
        style.configure("Accent.TButton", background=ACC1, foreground="#ffffff",
                         font=("Segoe UI", 9, "bold"))
        style.configure("TPanedwindow", background=DARK)
        self.configure(bg=DARK)

    # ── UI Layout ────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top bar ───────────────────────────────────────────────────────────
        top = ttk.Frame(self)
        top.pack(fill="x", padx=12, pady=(10, 4))

        # Left side: file controls
        left_top = ttk.Frame(top)
        left_top.pack(side="left", fill="x", expand=True)
        ttk.Label(left_top, text="Slab Model JSON:", font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Label(left_top, textvariable=self._json_path,
                  foreground=ACC1, width=55).pack(side="left", padx=(8, 16))
        ttk.Button(left_top, text="Load Model…",
                   command=self._load_model).pack(side="left", padx=4)
        ttk.Button(left_top, text="Load Data…",
                   command=self._load_data).pack(side="left", padx=4)
        ttk.Button(left_top, text="Clear Data",
                   command=self._clear_data).pack(side="left", padx=2)
        ttk.Button(left_top, text="▶  Run Predictions",
                   style="Accent.TButton",
                   command=self._run_all).pack(side="left", padx=8)

        # Status label showing which experimental datasets are loaded
        self._data_status = tk.StringVar(value="")
        ttk.Label(left_top, textvariable=self._data_status,
                  foreground=ACC3, font=("Segoe UI", 8)).pack(side="left", padx=8)

        # Right side: logo
        self._load_logo(top)

        # ── Main panes: controls | plots | [params+diagram] ──────────────────
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=12, pady=6)

        # Left: technique controls
        ctrl_outer = ttk.Frame(paned, width=270)
        ctrl_outer.pack_propagate(False)
        paned.add(ctrl_outer, weight=0)

        # Centre: plots
        plot_frame = ttk.Frame(paned)
        paned.add(plot_frame, weight=1)

        # Right: parameter adjuster + stack diagram (stacked vertically)
        right_outer = ttk.Frame(paned, width=280)
        right_outer.pack_propagate(False)
        paned.add(right_outer, weight=0)

        self._build_controls(ctrl_outer)
        self._build_plots(plot_frame)
        self._build_right_panel(right_outer)

    def _load_logo(self, parent):
        """Try to load images/logo.png and display in top-right corner."""
        logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images", "logo.png")
        try:
            from PIL import Image, ImageTk
            img = Image.open(logo_path)
            # Scale to fit nicely in top bar (max 120×48)
            img.thumbnail((120, 48), Image.LANCZOS)
            self._logo_img = ImageTk.PhotoImage(img)
            tk.Label(parent, image=self._logo_img, bg=DARK).pack(side="right", padx=8)
        except Exception:
            # PIL not available or file missing — show text fallback
            tk.Label(parent, text="ORNL", font=("Segoe UI", 14, "bold"),
                     fg=ACC1, bg=DARK).pack(side="right", padx=8)

    # ── Right panel: parameter adjuster + stack diagram ───────────────────────

    def _build_right_panel(self, parent):
        """Build the right-side panel containing the parameter adjuster (top)
        and the stack diagram (bottom), stacked vertically."""

        # Parameter adjuster occupies top portion
        param_hdr = ttk.Label(parent, text="Layer Parameters",
                              font=("Segoe UI", 10, "bold"), foreground=ACC1)
        param_hdr.pack(anchor="w", padx=10, pady=(8, 2))

        # Scrollable container for per-layer controls
        self._param_frame_outer = ttk.Frame(parent)
        self._param_frame_outer.pack(fill="x", padx=6, pady=(0, 4))
        self._build_param_adjuster()   # initially empty

        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=6, pady=4)

        # Stack diagram below
        diag_hdr = ttk.Label(parent, text="Stack Diagram",
                             font=("Segoe UI", 10, "bold"), foreground=ACC1)
        diag_hdr.pack(anchor="w", padx=10, pady=(2, 2))

        self._diag_canvas = tk.Canvas(
            parent, bg=MID, highlightthickness=1,
            highlightbackground=BORDER
        )
        self._diag_canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._diag_canvas.bind("<Configure>", lambda e: self._draw_diagram())
        self._draw_diagram()

    def _build_param_adjuster(self):
        """(Re)build the per-layer thickness/roughness spinboxes."""
        # Destroy old widgets
        for w in self._param_frame_outer.winfo_children():
            w.destroy()
        self._param_widgets.clear()

        if self._stack is None:
            ttk.Label(self._param_frame_outer,
                      text="Load a model to adjust parameters.",
                      foreground=SUBTEXT).pack(anchor="w", padx=4, pady=4)
            return

        film_layers = [e for e in self._stack if e.get("role") == "layer"]
        if not film_layers:
            ttk.Label(self._param_frame_outer,
                      text="No film layers in model.",
                      foreground=SUBTEXT).pack(anchor="w", padx=4, pady=4)
            return

        for layer in film_layers:
            lbl  = layer.get("label", "layer")
            st   = layer.get("structural", {}) or {}
            t_d  = st.get("thickness", {})
            r_d  = st.get("roughness", {})
            t_v  = _param_val(t_d) if isinstance(t_d, dict) else t_d
            r_v  = _param_val(r_d) if isinstance(r_d, dict) else r_d
            t_min = float((t_d.get("min") or 1.0)  if isinstance(t_d, dict) else 1.0)
            t_max = float((t_d.get("max") or 9999.) if isinstance(t_d, dict) else 9999.)
            r_min = float((r_d.get("min") or 0.0)   if isinstance(r_d, dict) else 0.0)
            r_max = float((r_d.get("max") or 500.)  if isinstance(r_d, dict) else 500.)

            lf = ttk.LabelFrame(self._param_frame_outer, text=lbl)
            lf.pack(fill="x", padx=4, pady=3)
            lf.columnconfigure(1, weight=1)

            thick_var = tk.DoubleVar(value=float(t_v) if t_v is not None else 100.0)
            rough_var = tk.DoubleVar(value=float(r_v) if r_v is not None else 0.0)

            ttk.Label(lf, text="d (Å):", foreground=TEXT).grid(
                row=0, column=0, sticky="w", padx=4, pady=2)
            t_sb = ttk.Spinbox(lf, textvariable=thick_var,
                               from_=t_min, to=t_max, increment=1.0, width=9)
            t_sb.grid(row=0, column=1, sticky="ew", padx=4, pady=2)

            ttk.Label(lf, text="σ (Å):", foreground=TEXT).grid(
                row=1, column=0, sticky="w", padx=4, pady=2)
            r_sb = ttk.Spinbox(lf, textvariable=rough_var,
                               from_=r_min, to=r_max, increment=0.5, width=9)
            r_sb.grid(row=1, column=1, sticky="ew", padx=4, pady=2)

            # Trace changes → write back to stack dict → schedule auto-update
            def _make_trace(lay, tv, rv):
                def _on_change(*_):
                    st_ = lay.get("structural", {}) or {}
                    # Write new thickness back into the stack entry
                    try:
                        new_t = tv.get()
                    except tk.TclError:
                        new_t = None
                    try:
                        new_r = rv.get()
                    except tk.TclError:
                        new_r = None
                    if new_t is not None:
                        if isinstance(st_.get("thickness"), dict):
                            st_["thickness"]["value"] = new_t
                        else:
                            st_["thickness"] = {"value": new_t}
                    if new_r is not None:
                        if isinstance(st_.get("roughness"), dict):
                            st_["roughness"]["value"] = new_r
                        else:
                            st_["roughness"] = {"value": new_r}
                    lay["structural"] = st_
                    self._schedule_update()
                    self._draw_diagram()
                return _on_change

            cb = _make_trace(layer, thick_var, rough_var)
            thick_var.trace_add("write", cb)
            rough_var.trace_add("write", cb)

            self._param_widgets[lbl] = {"thick": thick_var, "rough": rough_var}

    def _schedule_update(self):
        """Debounce: wait 600 ms after the last change then re-run predictions."""
        if self._update_after_id is not None:
            self.after_cancel(self._update_after_id)
        self._update_after_id = self.after(600, self._run_all_silent)

    def _run_all_silent(self):
        """Run predictions without showing messagebox on success (for live updates)."""
        self._update_after_id = None
        if self._stack is None:
            return
        for name, fn in [("SE", self._plot_se),
                         ("XRR", self._plot_xrr),
                         ("QCM", self._plot_qcm)]:
            try:
                fn()
            except ModelInputError:
                pass   # silent; user already sees the empty plot
            except Exception:
                pass

    # ── Stack Diagram ─────────────────────────────────────────────────────────

    def _draw_diagram(self):
        c = self._diag_canvas
        c.delete("all")
        c.update_idletasks()
        W = c.winfo_width()  or 224
        H = c.winfo_height() or 400
        if W < 20: W = 224
        if H < 50: H = 400

        CLR_AMBIENT    = "#D6EAF8"
        CLR_AMB_TEXT   = "#1A3C5E"
        CLR_SUBSTRATE  = "#D5D8DC"
        CLR_SUB_TEXT   = "#424242"
        CLR_ARROW      = "#C8A951"
        CLR_BORDER     = "#9E9E9E"
        CLR_NOTE       = "#757575"
        LAYER_PALETTE = [
            ("#2E86AB", "#FFFFFF"),
            ("#A23B72", "#FFFFFF"),
            ("#F18F01", "#1A1A1A"),
            ("#C73E1D", "#FFFFFF"),
            ("#3B1F2B", "#FFFFFF"),
            ("#44BBA4", "#1A1A1A"),
            ("#E94F37", "#FFFFFF"),
            ("#7B2D8B", "#FFFFFF"),
            ("#00853E", "#FFFFFF"),
        ]
        MARGIN    = 14
        BLOCK_W   = W - 2 * MARGIN
        FONT_LBL  = ("Segoe UI", 8, "bold")
        FONT_SUB  = ("Segoe UI", 7)
        FONT_NOTE = ("Segoe UI", 7, "italic")

        stack = self._stack
        if stack is None:
            c.create_text(W // 2, H // 2,
                          text="Load a model to\nsee the stack diagram",
                          fill=CLR_NOTE, font=("Segoe UI", 9), justify="center")
            return

        ambient   = next((e for e in stack if e.get("role") == "ambient"),   None)
        substrate = next((e for e in stack if e.get("role") == "substrate"), None)
        layers    = [e for e in stack if e.get("role") == "layer"]

        ARROW_H     = 38
        AMBIENT_H   = 44
        SUBSTRATE_H = 46
        NOTE_H      = 24
        layers_pool = max(50, H - ARROW_H - AMBIENT_H - SUBSTRATE_H - NOTE_H - 8)
        thicknesses = [max(_layer_thickness_A(e), 1) for e in layers] if layers else [1]
        total_t     = sum(thicknesses)
        layer_heights = [max(30, int(layers_pool * t / total_t)) for t in thicknesses]
        if layers:
            diff = layers_pool - sum(layer_heights)
            layer_heights[-1] = max(30, layer_heights[-1] + diff)

        y = ARROW_H
        cx = W // 2

        c.create_line(cx - 36, 4, cx - 12, ARROW_H - 7,
                      fill=CLR_ARROW, width=2, arrow="last", arrowshape=(7, 9, 4))
        c.create_text(cx - 39, 3, text="hν", fill=CLR_ARROW,
                      font=("Segoe UI", 8, "bold"), anchor="e")
        c.create_line(cx + 12, ARROW_H - 7, cx + 36, 4,
                      fill=CLR_ARROW, width=2, arrow="last", arrowshape=(7, 9, 4))

        lbl_a = (ambient.get("label") or "ambient") if ambient else "ambient"
        opt_a = (ambient.get("optical", {}) or {}).get("model", "scalar") if ambient else "scalar"
        c.create_rectangle(MARGIN, y, MARGIN + BLOCK_W, y + AMBIENT_H,
                           fill=CLR_AMBIENT, outline=CLR_BORDER, width=1)
        c.create_text(MARGIN + BLOCK_W // 2, y + AMBIENT_H // 2 - 7,
                      text=lbl_a, fill=CLR_AMB_TEXT, font=FONT_LBL)
        c.create_text(MARGIN + BLOCK_W // 2, y + AMBIENT_H // 2 + 7,
                      text=f"({opt_a})", fill=CLR_AMB_TEXT, font=FONT_SUB)
        y += AMBIENT_H

        if layers:
            for i, (layer, lh) in enumerate(zip(layers, layer_heights)):
                bg, fg = LAYER_PALETTE[i % len(LAYER_PALETTE)]
                lbl_l  = layer.get("label") or f"Layer {i+1}"
                d_A    = _layer_thickness_A(layer)
                opt_l  = (layer.get("optical", {}) or {}).get("model", "")
                rough_d = (layer.get("structural", {}) or {}).get("roughness", {})
                rough_v = _param_val(rough_d) if isinstance(rough_d, dict) else rough_d
                dim_txt = f"d = {d_A:.0f} Å" if d_A > 0 else "d = ?"
                if rough_v:
                    dim_txt += f"  σ={rough_v:.0f}Å"
                c.create_rectangle(MARGIN, y, MARGIN + BLOCK_W, y + lh,
                                   fill=bg, outline=CLR_BORDER, width=1)
                name_y = y + lh // 2 - (7 if lh >= 44 else 0)
                c.create_text(MARGIN + BLOCK_W // 2, name_y,
                              text=lbl_l, fill=fg, font=FONT_LBL)
                if lh >= 44:
                    c.create_text(MARGIN + BLOCK_W // 2, y + lh // 2 + 6,
                                  text=dim_txt, fill=fg, font=FONT_SUB)
                if lh >= 58 and opt_l:
                    c.create_text(MARGIN + BLOCK_W // 2, y + lh // 2 + 16,
                                  text=opt_l, fill=fg, font=FONT_SUB)
                y += lh
        else:
            c.create_rectangle(MARGIN, y, MARGIN + BLOCK_W, y + 36,
                               fill="#F5F5F5", outline=CLR_BORDER, width=1, dash=(4, 3))
            c.create_text(MARGIN + BLOCK_W // 2, y + 18,
                          text="(no film layers)", fill=CLR_NOTE, font=FONT_SUB)
            y += 36

        lbl_s = (substrate.get("label") or "substrate") if substrate else "substrate"
        opt_s = (substrate.get("optical", {}) or {}).get("model", "") if substrate else ""
        c.create_rectangle(MARGIN, y, MARGIN + BLOCK_W, y + SUBSTRATE_H,
                           fill=CLR_SUBSTRATE, outline=CLR_BORDER, width=1)
        c.create_text(MARGIN + BLOCK_W // 2, y + SUBSTRATE_H // 2 - 7,
                      text=lbl_s, fill=CLR_SUB_TEXT, font=FONT_LBL)
        c.create_text(MARGIN + BLOCK_W // 2, y + SUBSTRATE_H // 2 + 7,
                      text=f"({opt_s})" if opt_s else "",
                      fill=CLR_SUB_TEXT, font=FONT_SUB)
        y += SUBSTRATE_H

        if layers:
            total_d = sum(_layer_thickness_A(e) for e in layers)
            if total_d > 0:
                c.create_text(MARGIN + BLOCK_W // 2, y + 8,
                              text=f"Total: {total_d:.0f} Å  ({total_d/10:.1f} nm)",
                              fill=CLR_NOTE, font=FONT_SUB)
        c.create_text(MARGIN + BLOCK_W // 2, H - 5,
                      text="SE prediction excludes substrate",
                      fill=CLR_NOTE, font=FONT_NOTE)

    # ── Control panel ─────────────────────────────────────────────────────────

    def _build_controls(self, parent):
        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True)
        se_tab  = ttk.Frame(nb); nb.add(se_tab,  text="  SE  ")
        xrr_tab = ttk.Frame(nb); nb.add(xrr_tab, text="  XRR  ")
        qcm_tab = ttk.Frame(nb); nb.add(qcm_tab, text="  QCM  ")
        self._build_se_controls(se_tab)
        self._build_xrr_controls(xrr_tab)
        self._build_qcm_controls(qcm_tab)

    def _spin(self, parent, label, var, from_, to, increment, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
        sb = ttk.Spinbox(parent, textvariable=var, from_=from_, to=to,
                         increment=increment, width=10)
        sb.grid(row=row, column=1, sticky="w", padx=6, pady=3)

    def _build_se_controls(self, parent):
        g = ttk.LabelFrame(parent, text="SE Parameters")
        g.pack(fill="x", padx=8, pady=8)
        g.columnconfigure(1, weight=1)
        self.se_aoi    = tk.DoubleVar(value=70.0)
        self.se_wl_min = tk.DoubleVar(value=200.0)
        self.se_wl_max = tk.DoubleVar(value=1000.0)
        self.se_npts   = tk.IntVar(value=300)
        self._spin(g, "AOI (°)",    self.se_aoi,    20,  89,  0.5,  0)
        self._spin(g, "λ min (nm)", self.se_wl_min, 200, 2000, 10,  1)
        self._spin(g, "λ max (nm)", self.se_wl_max, 201, 2000, 10,  2)
        self._spin(g, "# points",   self.se_npts,   50,  2000, 50,  3)
        self.se_show_psi   = tk.BooleanVar(value=True)
        self.se_show_delta = tk.BooleanVar(value=True)
        ttk.Checkbutton(g, text="Show Ψ",  variable=self.se_show_psi  ).grid(
            row=4, column=0, columnspan=2, sticky="w", padx=6)
        ttk.Checkbutton(g, text="Show Δ",  variable=self.se_show_delta).grid(
            row=5, column=0, columnspan=2, sticky="w", padx=6)

        # Model / data visibility
        vis_lf = ttk.LabelFrame(parent, text="Visibility")
        vis_lf.pack(fill="x", padx=8, pady=4)
        self.se_show_model = tk.BooleanVar(value=True)
        self.se_show_data  = tk.BooleanVar(value=True)
        ttk.Checkbutton(vis_lf, text="Show model",
                         variable=self.se_show_model).pack(anchor="w", padx=4)
        ttk.Checkbutton(vis_lf, text="Show data",
                         variable=self.se_show_data ).pack(anchor="w", padx=4)

    def _build_xrr_controls(self, parent):
        g = ttk.LabelFrame(parent, text="XRR Parameters")
        g.pack(fill="x", padx=8, pady=8)
        g.columnconfigure(1, weight=1)
        self.xrr_energy  = tk.DoubleVar(value=8.04) # keV
        self.xrr_q_min   = tk.DoubleVar(value=0.01)
        self.xrr_q_max   = tk.DoubleVar(value=0.60)
        self.xrr_npts    = tk.IntVar(value=400)
        self.xrr_log     = tk.BooleanVar(value=True)
        self._spin(g, "Energy (keV)", self.xrr_energy,  1,   30,  0.1, 0)
        self._spin(g, "Q min (Å⁻¹)", self.xrr_q_min,   0,   0.1, 0.001, 1)
        self._spin(g, "Q max (Å⁻¹)", self.xrr_q_max,   0.01, 2,  0.05, 2)
        self._spin(g, "# points",    self.xrr_npts,     50, 2000, 50,  3)
        ttk.Checkbutton(g, text="Log₁₀ scale", variable=self.xrr_log).grid(
            row=4, column=0, columnspan=2, sticky="w", padx=6)

        # Model / data visibility
        vis_lf = ttk.LabelFrame(parent, text="Visibility")
        vis_lf.pack(fill="x", padx=8, pady=4)
        self.xrr_show_model = tk.BooleanVar(value=True)
        self.xrr_show_data  = tk.BooleanVar(value=True)
        ttk.Checkbutton(vis_lf, text="Show model",
                         variable=self.xrr_show_model).pack(anchor="w", padx=4)
        ttk.Checkbutton(vis_lf, text="Show data",
                         variable=self.xrr_show_data ).pack(anchor="w", padx=4)

    def _build_qcm_controls(self, parent):
        g = ttk.LabelFrame(parent, text="QCM Parameters")
        g.pack(fill="x", padx=8, pady=8)
        g.columnconfigure(1, weight=1)
        self.qcm_f0     = tk.DoubleVar(value=5.0)
        self.qcm_C0     = tk.DoubleVar(value=56.8)
        self.qcm_R1     = tk.DoubleVar(value=SARK_R1_DEFAULT)
        self.qcm_span   = tk.DoubleVar(value=0.02)
        self._spin(g, "Fund. freq (MHz)", self.qcm_f0,   1,   100, 1,    0)
        self._spin(g, "C₀ (pF)",          self.qcm_C0,   1,   500, 5,    1)
        self._spin(g, "R₁ (Ω)",           self.qcm_R1,   0.1, 500, 1,    2)
        self._spin(g, "Span (% fn)",      self.qcm_span, 0.001, 1, 0.001, 3)
        ov_lf = ttk.LabelFrame(parent, text="Overtones to plot")
        ov_lf.pack(fill="x", padx=8, pady=4)
        self._ov_vars = {}
        for i, n in enumerate(OVERTONES):
            v = tk.BooleanVar(value=True)
            self._ov_vars[n] = v
            ttk.Checkbutton(ov_lf, text=f"n={n}", variable=v).grid(
                row=i // 3, column=i % 3, sticky="w", padx=4, pady=1)
        gb_lf = ttk.LabelFrame(parent, text="Channels")
        gb_lf.pack(fill="x", padx=8, pady=4)
        self.qcm_show_G = tk.BooleanVar(value=True)   # Rs channel
        self.qcm_show_B = tk.BooleanVar(value=True)   # Xs channel
        ttk.Checkbutton(gb_lf, text="Conductance G(f)",
                         variable=self.qcm_show_G).pack(anchor="w", padx=4)
        ttk.Checkbutton(gb_lf, text="Susceptance B(f)",
                         variable=self.qcm_show_B).pack(anchor="w", padx=4)

        # Model / data visibility
        vis_lf = ttk.LabelFrame(parent, text="Visibility")
        vis_lf.pack(fill="x", padx=8, pady=4)
        self.qcm_show_model = tk.BooleanVar(value=True)
        self.qcm_show_data  = tk.BooleanVar(value=True)
        ttk.Checkbutton(vis_lf, text="Show model",
                         variable=self.qcm_show_model).pack(anchor="w", padx=4)
        ttk.Checkbutton(vis_lf, text="Show data",
                         variable=self.qcm_show_data ).pack(anchor="w", padx=4)

    # ── Plot area ─────────────────────────────────────────────────────────────

    def _build_plots(self, parent):
        self._nb_plots = ttk.Notebook(parent)
        self._nb_plots.pack(fill="both", expand=True)
        self._fig_se,  self._axes_se  = self._make_fig(2, 1, "SE")
        self._nb_plots.add(self._canvas_se_frame,  text="  Ψ / Δ  (SE)  ")
        self._fig_xrr, self._axes_xrr = self._make_fig(1, 1, "XRR")
        self._nb_plots.add(self._canvas_xrr_frame, text="  I(Q)  (XRR)  ")
        self._fig_qcm, self._axes_qcm = self._make_fig(2, 1, "QCM")
        self._nb_plots.add(self._canvas_qcm_frame, text="  G/B  (QCM)  ")

    def _make_fig(self, nrows, ncols, tag):
        frame = ttk.Frame(self._nb_plots)
        setattr(self, f"_canvas_{tag.lower()}_frame", frame)
        fig = Figure(facecolor=DARK, tight_layout=True)
        axes = [fig.add_subplot(nrows, ncols, i + 1) for i in range(nrows * ncols)]
        for ax in axes:
            self._style_ax(ax)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        tb_frame = ttk.Frame(frame)
        tb_frame.pack(fill="x")
        toolbar = NavigationToolbar2Tk(canvas, tb_frame)
        toolbar.config(background=DARK)
        toolbar.update()
        setattr(self, f"_canvas_{tag.lower()}", canvas)
        return fig, axes

    def _style_ax(self, ax):
        ax.set_facecolor(MID)
        ax.tick_params(colors=SUBTEXT, labelsize=8)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(PANEL)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, linewidth=0.5, linestyle="--", alpha=0.8)

    # ── Load experimental data ────────────────────────────────────────────────

    def _load_data(self):
        """
        Dialog to load experimental data for one technique at a time.

        SE  → JA Woollam .dat file   (via loadJAW)
        XRR → Rigaku .ras file        (via loadRigaku; angle converted to Q)
        QCM → IMES folder of .csv files (via loadIMES)

        A chooser dialog asks which technique first, then opens the appropriate
        file or folder browser.
        """
        # ── Ask which technique ───────────────────────────────────────────────
        dlg = _TechniqueChooserDialog(self)
        self.wait_window(dlg)
        technique = dlg.result
        if technique is None:
            return   # user cancelled

        try:
            if technique == "SE":
                path = filedialog.askopenfilename(
                    title="Load SE data — JA Woollam .dat",
                    filetypes=[("VASE dat files", "*.dat"), ("All files", "*.*")]
                )
                if not path:
                    return
                data, meta = loadJAW(Path(path))
                self._exp_data["SE"] = (data, meta)

            elif technique == "XRR":
                path = filedialog.askopenfilename(
                    title="Load XRR data — Rigaku .ras",
                    filetypes=[("Rigaku ras files", "*.ras"), ("All files", "*.*")]
                )
                if not path:
                    return
                data, meta = loadRigaku(Path(path))
                # Pre-compute Q immediately (stored alongside raw data).
                # MEAS_COND_WAVELENGTH_1 is in Å but may be a string like
                # "1.5406" or "1.5406 [A]" — extract the first numeric token.
                raw_wl = meta.get("MEAS_COND_WAVELENGTH_1", "1.5406") or "1.5406"
                try:
                    wl_A = float(str(raw_wl).split()[0])
                except (ValueError, IndexError):
                    wl_A = 1.5406   # Cu-Kα fallback
                data["Q (Å⁻¹)"] = angle_deg_to_Q(data["angle (deg)"].values, wl_A)
                # Normalise intensity to R = I / I₀ (first point = direct beam)
                I  = data["intensity (counts)"].values.astype(float)
                I0 = float(I[0]) if float(I[0]) > 0 else 1.0
                data["R"] = I / I0
                self._exp_data["XRR"] = (data, meta)

            elif technique == "QCM":
                path = filedialog.askdirectory(
                    title="Load QCM data — IMES folder containing n*.csv files"
                )
                if not path:
                    return
                data, meta = loadIMES(Path(path))
                self._exp_data["QCM"] = (data, meta)

            self._update_data_status()
            # Immediately re-plot to show the new data
            self._run_all_silent()

        except ImportError as exc:
            messagebox.showerror("Missing package", str(exc))
        except Exception as exc:
            messagebox.showerror("Data load error", str(exc))

    def _clear_data(self):
        """Remove all loaded experimental data and refresh plots."""
        if not self._exp_data:
            return
        self._exp_data.clear()
        self._update_data_status()
        self._run_all_silent()

    def _update_data_status(self):
        """Update the status label to show which datasets are loaded."""
        if not self._exp_data:
            self._data_status.set("")
            return
        tags = []
        for tech in ("SE", "XRR", "QCM"):
            if tech in self._exp_data:
                if tech == "QCM":
                    d, _ = self._exp_data["QCM"]
                    tags.append(f"QCM({','.join(sorted(d.keys()))})")
                else:
                    tags.append(tech)
        self._data_status.set("data: " + "  ·  ".join(tags))

    # ── Load model ────────────────────────────────────────────────────────────

    def _load_model(self):
        path = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Load Slab Model JSON",
        )
        if not path:
            return
        try:
            self._stack, self._metadata = load_slab_model(path)
            self._json_path.set(os.path.basename(path))
            n_film = sum(1 for e in self._stack
                         if e.get("role") not in ("ambient", "substrate"))
            self._build_param_adjuster()   # rebuild with new layer data
            self._draw_diagram()
            messagebox.showinfo("Model loaded",
                                f"Stack: {len(self._stack)} entries "
                                f"({n_film} film layer{'s' if n_film != 1 else ''}).\n"
                                f"Press ▶ Run Predictions.")
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))

    # ── Run ──────────────────────────────────────────────────────────────────

    def _run_all(self):
        if self._stack is None:
            messagebox.showwarning("No model", "Please load a slab model JSON first.")
            return
        for name, fn in [("SE", self._plot_se),
                         ("XRR", self._plot_xrr),
                         ("QCM", self._plot_qcm)]:
            try:
                fn()
            except ModelInputError as exc:
                messagebox.showerror(f"{name}  —  missing model data", str(exc))
            except ImportError as exc:
                messagebox.showerror(f"{name}  —  missing package", str(exc))
            except Exception:
                import traceback
                messagebox.showerror(f"{name}  —  unexpected error", traceback.format_exc())
        self._nb_plots.select(0)

    # ── SE plot ───────────────────────────────────────────────────────────────

    def _plot_se(self):
        wl = np.linspace(self.se_wl_min.get(), self.se_wl_max.get(), int(self.se_npts.get()))
        psi, delta = compute_se(self._stack, wl, aoi_deg=self.se_aoi.get())
        ax_psi, ax_del = self._axes_se
        ax_psi.clear(); ax_del.clear()
        self._style_ax(ax_psi); self._style_ax(ax_del)
        label  = self._metadata.get("stack_id", "model")
        wl_lo  = self.se_wl_min.get()
        wl_hi  = self.se_wl_max.get()
        aoi    = self.se_aoi.get()

        # ── Experimental SE overlay ──────────────────────────────────────────
        if self.se_show_data.get() and "SE" in self._exp_data:
            df, _ = self._exp_data["SE"]
            # Filter to rows matching the chosen AOI (±0.2°) for overlay
            mask = np.abs(df["aoi (deg)"].values - aoi) < 0.2
            df_aoi = df[mask]
            if df_aoi.empty:
                # Fall back to nearest AOI present in the file
                nearest = df.iloc[(df["aoi (deg)"] - aoi).abs().argsort()[:1]]
                df_aoi  = df[df["aoi (deg)"] == nearest["aoi (deg)"].values[0]]
            exp_wl  = df_aoi["wavelength (nm)"].values
            exp_psi = df_aoi["psi (deg)"].values
            exp_del = df_aoi["delta (deg)"].values
            has_err = "psi_err (deg)" in df_aoi.columns
            if self.se_show_psi.get():
                if has_err:
                    ax_psi.errorbar(exp_wl, exp_psi,
                                    yerr=df_aoi["psi_err (deg)"].values,
                                    fmt='o', color="#555555", ms=3, lw=0.8,
                                    elinewidth=0.8, capsize=2, label="data Ψ",
                                    zorder=2)
                else:
                    ax_psi.scatter(exp_wl, exp_psi, s=6, color="#555555",
                                   zorder=2, label="data Ψ")
            if self.se_show_delta.get():
                if has_err:
                    ax_del.errorbar(exp_wl, exp_del,
                                    yerr=df_aoi["delta_err (deg)"].values,
                                    fmt='o', color="#555555", ms=3, lw=0.8,
                                    elinewidth=0.8, capsize=2, label="data Δ",
                                    zorder=2)
                else:
                    ax_del.scatter(exp_wl, exp_del, s=6, color="#555555",
                                   zorder=2, label="data Δ")

        if self.se_show_model.get() and self.se_show_psi.get():
            ax_psi.plot(wl, psi, color=SE_COLOR, lw=1.5, label=f"model Ψ")
            ax_psi.set_ylabel("Ψ  (°)", color=TEXT, fontsize=10)
            ax_psi.set_xlabel("Wavelength  (nm)", color=TEXT, fontsize=10)
            ax_psi.set_title(f"SE  —  Ψ  (AOI = {aoi:.1f}°)", color=TEXT, fontsize=10)
            ax_psi.set_xlim(wl_lo, wl_hi)
            psi_lo = max(0.0,  float(np.floor(psi.min() / 5) * 5 - 5))
            psi_hi = min(90.0, float(np.ceil (psi.max() / 5) * 5 + 5))
            ax_psi.set_ylim(psi_lo, psi_hi)
            ax_psi.yaxis.set_major_locator(plt.MultipleLocator(10))
            ax_psi.yaxis.set_minor_locator(plt.MultipleLocator(2))
            ax_psi.tick_params(which="both", colors=TEXT, labelsize=9)
            ax_psi.tick_params(which="minor", length=3)
            ax_psi.legend(fontsize=7, facecolor=MID, labelcolor=TEXT, edgecolor=BORDER)
        if self.se_show_model.get() and self.se_show_delta.get():
            ax_del.plot(wl, delta, color=ACC1, lw=1.5, label=f"model Δ")
            ax_del.set_ylabel("Δ  (°)", color=TEXT, fontsize=10)
            ax_del.set_xlabel("Wavelength  (nm)", color=TEXT, fontsize=10)
            ax_del.set_title("SE  —  Δ", color=TEXT, fontsize=10)
            ax_del.set_xlim(wl_lo, wl_hi)
            del_lo = max(0.0,   float(np.floor(delta.min() / 10) * 10 - 10))
            del_hi = min(360.0, float(np.ceil (delta.max() / 10) * 10 + 10))
            ax_del.set_ylim(del_lo, del_hi)
            ax_del.yaxis.set_major_locator(plt.MultipleLocator(30))
            ax_del.yaxis.set_minor_locator(plt.MultipleLocator(10))
            ax_del.tick_params(which="both", colors=TEXT, labelsize=9)
            ax_del.tick_params(which="minor", length=3)
            ax_del.legend(fontsize=7, facecolor=MID, labelcolor=TEXT, edgecolor=BORDER)
        self._canvas_se.draw()

    # ── XRR plot ──────────────────────────────────────────────────────────────

    def _plot_xrr(self):
        Q = np.linspace(self.xrr_q_min.get(), self.xrr_q_max.get(), int(self.xrr_npts.get()))
        R = compute_xrr(self._stack, Q, energy_keV=self.xrr_energy.get())
        ax = self._axes_xrr[0]
        ax.clear(); self._style_ax(ax)

        # ── Experimental XRR overlay ─────────────────────────────────────────
        # Data was loaded as 2θ (degrees); angle_deg_to_Q() converted it to Q.
        # Intensity is already normalised to R = I / I₀.
        if self.xrr_show_data.get() and "XRR" in self._exp_data:
            df, meta = self._exp_data["XRR"]
            exp_Q = df["Q (Å⁻¹)"].values
            exp_R = df["R"].values
            # Mask to the Q range currently shown
            q_lo, q_hi = self.xrr_q_min.get(), self.xrr_q_max.get()
            mask = (exp_Q >= q_lo) & (exp_Q <= q_hi)
            if mask.any():
                has_err = "intensity_err (counts)" in df.columns
                if self.xrr_log.get():
                    R_exp = np.where(exp_R[mask] > 0, exp_R[mask], 1e-10)
                    if has_err:
                        # Convert count error to relative R error
                        I  = df["intensity (counts)"].values
                        dI = df["intensity_err (counts)"].values
                        I0 = I[0] if I[0] > 0 else 1.0
                        dR = dI[mask] / I0
                        ax.errorbar(exp_Q[mask], R_exp, yerr=dR,
                                    fmt='o', color="#555555", ms=2.5,
                                    elinewidth=0.7, capsize=1.5, lw=0,
                                    label="data", zorder=2)
                    else:
                        ax.semilogy(exp_Q[mask], R_exp, 'o', color="#555555",
                                    ms=2.5, label="data", zorder=2)
                else:
                    ax.plot(exp_Q[mask], exp_R[mask], 'o', color="#555555",
                            ms=2.5, label="data", zorder=2)

        use_log = self.xrr_log.get()
        if self.xrr_show_model.get():
            if use_log:
                R_plot = np.where(R > 0, R, 1e-10)
                ax.semilogy(Q, R_plot, color=XRR_COLOR, lw=1.5, label="model")
            else:
                ax.plot(Q, R, color=XRR_COLOR, lw=1.5, label="model")
        ax.set_ylabel("R(Q)", color=TEXT)
        ax.set_xlabel("Q  (Å⁻¹)", color=TEXT)
        ax.set_title(f"XRR  —  E = {self.xrr_energy.get():.3f} keV", color=TEXT)
        ax.legend(fontsize=7, facecolor=MID, labelcolor=TEXT, edgecolor=BORDER)
        self._canvas_xrr.draw()

    # ── QCM plot ──────────────────────────────────────────────────────────────

    def _plot_qcm(self):
        active_ov  = [n for n, v in self._ov_vars.items() if v.get()]
        show_model = self.qcm_show_model.get()
        show_data  = self.qcm_show_data.get()
        show_G     = self.qcm_show_G.get()
        show_B     = self.qcm_show_B.get()

        if not active_ov:
            return

        # ── Model computation (optional — may fail if no model loaded) ────────
        results = {}
        if show_model and self._stack is not None:
            try:
                results = compute_qcm(
                    self._stack,
                    f_fund     = self.qcm_f0.get() * 1e6,
                    overtones  = active_ov,
                    f_span_rel = self.qcm_span.get() / 100.0,
                    C0         = self.qcm_C0.get() * 1e-12,
                    R1_base    = self.qcm_R1.get(),
                )
            except (ModelInputError, ImportError):
                results = {}   # plot data-only when model is unavailable

        ax_G, ax_B = self._axes_qcm
        ax_G.clear(); ax_B.clear()
        self._style_ax(ax_G); self._style_ax(ax_B)

        n_ov   = len(active_ov)
        colors = [OVERTONE_CMAP(i / max(n_ov - 1, 1)) for i in range(n_ov)]
        f0_MHz = self.qcm_f0.get()

        # ── Experimental QCM overlay ──────────────────────────────────────────
        # IMES CSVs contain: frequency (Hz), Rs (Ω), Xs (Ω)
        # Convert to admittance:  Y = 1 / (Rs + j·Xs)
        #   G = Rs / (Rs² + Xs²)      conductance  [S] — peak at resonance
        #   B = −Xs / (Rs² + Xs²)     susceptance  [S] — zero-crossing at resonance
        # No baseline subtraction needed: G and B are naturally zero far from
        # resonance because |Z| → ∞ (Rs large, Xs large) off-resonance.
        # Resonance is found as the peak of G.
        if show_data and "QCM" in self._exp_data:
            exp_dict, _ = self._exp_data["QCM"]
            for (n, clr) in zip(active_ov, colors):
                key = f"n{n}"
                if key not in exp_dict:
                    continue
                df_ov  = exp_dict[key]
                exp_f  = df_ov["frequency (Hz)"].values.astype(float)
                exp_Rs = df_ov["Rs (Ohm)"].values.astype(float)
                exp_Xs = df_ov["Xs (Ohm)"].values.astype(float)

                print(np.max(exp_f) - np.min(exp_f), "Hz span for n=", n)

                # ── Drop NaN / non-finite rows ────────────────────────────────
                valid = np.isfinite(exp_f) & np.isfinite(exp_Rs) & np.isfinite(exp_Xs)
                if not valid.any():
                    continue
                exp_f  = exp_f[valid]
                exp_Rs = exp_Rs[valid]
                exp_Xs = exp_Xs[valid]

                # ── Convert Rs + jXs → G + jB ─────────────────────────────────
                denom  = exp_Rs**2 + exp_Xs**2
                # Guard against divide-by-zero (should not occur in real data)
                denom  = np.where(denom > 0, denom, np.nan)
                exp_G  = exp_Rs / denom          # S — peak at resonance
                exp_B  = -exp_Xs / denom         # S — zero-crossing at resonance

                # ── Find resonance: peak of G ─────────────────────────────────
                peak_idx  = int(np.nanargmax(exp_G))
                f0_data   = float(exp_f[peak_idx])
                exp_f_off = (exp_f - f0_data) * 1e-3   # kHz, peak centred at 0

                if show_G:
                    ax_G.scatter(exp_f_off, exp_G * 1e3, s=5, color=clr,
                                 zorder=2, alpha=0.85, label=f"data n={n}")
                if show_B:
                    ax_B.scatter(exp_f_off, exp_B * 1e3, s=5, color=clr,
                                 zorder=2, alpha=0.85, marker='s',
                                 label=f"data n={n}")

        # ── Model lines ───────────────────────────────────────────────────────
        if show_model:
            for (n, clr) in zip(active_ov, colors):
                if n not in results:
                    continue
                res       = results[n]
                f_off_kHz = res["f_off"]
                f0_n_MHz  = res["f0"] * 1e-6
                lbl = f"model n={n}  f₀={f0_n_MHz:.4f} MHz"
                if show_G:
                    ax_G.plot(f_off_kHz, np.abs(res["G"]) * 1e3, color=clr,
                              lw=1.4, label=lbl)
                if show_B:
                    ax_B.plot(f_off_kHz, res["B"] * 1e3, color=clr,
                              lw=1.4, linestyle="--", label=lbl)

        # ── Axis labels ───────────────────────────────────────────────────────
        if show_G:
            ax_G.set_xlabel("Δf  (kHz from resonance)", color=TEXT, fontsize=10)
            ax_G.set_ylabel("Conductance G  (mS)",       color=TEXT, fontsize=10)
            ax_G.set_title(f"QCM  —  Conductance  (f₀ = {f0_MHz:.1f} MHz)",
                           color=TEXT, fontsize=10)
            ax_G.axvline(0, color=BORDER, lw=1.0, linestyle=":")
            ax_G.tick_params(colors=TEXT, labelsize=9)
            if ax_G.get_lines() or ax_G.collections:
                ax_G.legend(fontsize=7, facecolor=MID, labelcolor=TEXT,
                            edgecolor=BORDER, ncol=2)
        if show_B:
            ax_B.set_xlabel("Δf  (kHz from resonance)", color=TEXT, fontsize=10)
            ax_B.set_ylabel("Susceptance B  (mS)",       color=TEXT, fontsize=10)
            ax_B.set_title("QCM  —  Susceptance",        color=TEXT, fontsize=10)
            ax_B.axvline(0, color=BORDER, lw=1.0, linestyle=":")
            ax_B.axhline(0, color=BORDER, lw=0.6, linestyle=":")
            ax_B.tick_params(colors=TEXT, labelsize=9)
            if ax_B.get_lines() or ax_B.collections:
                ax_B.legend(fontsize=7, facecolor=MID, labelcolor=TEXT,
                            edgecolor=BORDER, ncol=2)
        self._canvas_qcm.draw()


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  HELPER DIALOGS
# ═══════════════════════════════════════════════════════════════════════════════

class _TechniqueChooserDialog(tk.Toplevel):
    """
    Small modal dialog that asks the user which measurement technique
    the file they are about to load belongs to.

    Sets self.result to one of "SE", "XRR", "QCM", or None if cancelled.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.title("Load Experimental Data")
        self.resizable(False, False)
        self.grab_set()
        self.result = None

        self.configure(bg=DARK)

        ttk.Label(self, text="Select technique:", font=("Segoe UI", 10, "bold"),
                  background=DARK, foreground=ACC1).pack(padx=20, pady=(16, 8))

        btn_frame = ttk.Frame(self)
        btn_frame.pack(padx=20, pady=(0, 16))

        descriptions = {
            "SE":  "JA Woollam .dat",
            "XRR": "Rigaku .ras",
            "QCM": "IMES folder (*.csv)",
        }
        for tech, desc in descriptions.items():
            f = ttk.Frame(btn_frame)
            f.pack(fill="x", pady=4)
            ttk.Button(
                f, text=f"{tech}",
                style="Accent.TButton", width=6,
                command=lambda t=tech: self._pick(t)
            ).pack(side="left", padx=(0, 10))
            ttk.Label(f, text=desc, background=DARK, foreground=SUBTEXT).pack(
                side="left")

        ttk.Button(self, text="Cancel", command=self._cancel).pack(pady=(0, 12))

        # Centre over parent
        self.update_idletasks()
        px = parent.winfo_rootx() + parent.winfo_width() // 2 - self.winfo_width() // 2
        py = parent.winfo_rooty() + parent.winfo_height() // 2 - self.winfo_height() // 2
        self.geometry(f"+{px}+{py}")

    def _pick(self, technique):
        self.result = technique
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


# ═══════════════════════════════════════════════════════════════════════════════
# 8.  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = ModelPredictorApp()
    app.mainloop()