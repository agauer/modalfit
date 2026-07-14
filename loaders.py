"""
loaders.py
==========
Experimental data file loaders for SE, XRR, QCM, and NR.
Adapted from fitter_debug.py.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd


def load_se_jaw(filepath):
    """JA Woollam VASE .dat -> DataFrame(wavelength nm, aoi deg, psi deg, delta deg, errs)."""
    fp = Path(filepath)
    data = pd.read_csv(fp, delimiter="\t", skiprows=lambda x: x % 3 != 0,
                       names=["wavelength (nm)", "aoi (deg)", "psi (deg)",
                               "delta (deg)", "psi_err (deg)", "delta_err (deg)"])
    return data, {}


def load_xrr_rigaku(filepath):
    """Rigaku .ras -> DataFrame(angle deg, intensity, intensity_err, Q, R)."""
    fp = Path(filepath)
    metadata, data_lines, inside = {}, [], False
    with open(fp, encoding="utf-8", errors="replace") as f:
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
    if not data_lines:
        with open(fp, encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("*"):
                    data_lines.append(s)
    rows = []
    for line in data_lines:
        parts = line.split()
        try:
            row = [float(p) for p in parts[:3]]
            if len(row) == 2:
                row.append(0.0)
            rows.append(row)
        except ValueError:
            continue
    if not rows:
        raise ValueError(f"No numeric XRR data found in {fp.name}")
    df = pd.DataFrame(rows, columns=["angle (deg)", "intensity (counts)",
                                      "intensity_err (counts)"])
    raw_wl = metadata.get("MEAS_COND_WAVELENGTH_1", "1.5406") or "1.5406"
    try:
        wl_A = float(str(raw_wl).split()[0])
    except (ValueError, IndexError):
        wl_A = 1.5406
    theta_rad = np.radians(df["angle (deg)"].values.astype(float) / 2.0)
    df["Q (A^-1)"] = 4.0 * np.pi * np.sin(theta_rad) / wl_A
    I = df["intensity (counts)"].values.astype(float)
    I0 = float(I[0]) if float(I[0]) > 0 else 1.0
    df["R"] = I / I0
    return df, metadata


def load_xrr_generic(filepath):
    """Generic whitespace/comma Q,R,[dR] text file (also used for already-reduced XRR)."""
    fp = Path(filepath)
    df = pd.read_csv(fp, comment="#", sep=r"\s+|,", engine="python", header=None)
    if df.shape[1] < 2:
        raise ValueError(f"XRR data file '{fp.name}': need >= 2 columns (Q, R).")
    Q = df.iloc[:, 0].to_numpy(dtype=float)
    R = df.iloc[:, 1].to_numpy(dtype=float)
    R_err = df.iloc[:, 2].to_numpy(dtype=float) if df.shape[1] >= 3 else None
    order = np.argsort(Q)
    Q, R = Q[order], R[order]
    if R_err is not None:
        R_err = R_err[order]
    out = pd.DataFrame({"Q (A^-1)": Q, "R": R})
    if R_err is not None:
        out["R_err"] = R_err
    return out, {}


def load_qcm_imes_folder(folderpath):
    """IMES folder of per-overtone CSVs -> {n-key: DataFrame}."""
    fp = Path(folderpath)
    csvfiles = sorted(fp.glob("*.csv"))
    if not csvfiles:
        raise FileNotFoundError(f"No CSV files in {fp}")
    data = {}
    for fp2 in csvfiles:
        df_raw = pd.read_csv(fp2, delimiter=",", header=0)
        df_raw = df_raw.dropna(axis=1, how="all")
        if df_raw.shape[1] < 3:
            continue
        col_map = {df_raw.columns[0]: "frequency (Hz)",
                   df_raw.columns[1]: "Rs (Ohm)",
                   df_raw.columns[2]: "Xs (Ohm)"}
        df = df_raw.rename(columns=col_map)[["frequency (Hz)", "Rs (Ohm)", "Xs (Ohm)"]].copy()
        df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
        match = re.search(r"(n\d+)$", fp2.stem)
        if not match:
            continue
        data[match.group(1)] = df
    if not data:
        raise ValueError(f"No valid IMES overtone CSVs found in {fp}")
    return data, None


def load_qcm_single_csv(filepath):
    """Single CSV: frequency, Rs, Xs columns -> wraps as {'n1': df}."""
    fp = Path(filepath)
    df_raw = pd.read_csv(fp, delimiter=",", header=0)
    df_raw = df_raw.dropna(axis=1, how="all")
    if df_raw.shape[1] < 3:
        raise ValueError(f"QCM file '{fp.name}' needs >= 3 columns (freq, Rs, Xs).")
    col_map = {df_raw.columns[0]: "frequency (Hz)",
               df_raw.columns[1]: "Rs (Ohm)",
               df_raw.columns[2]: "Xs (Ohm)"}
    df = df_raw.rename(columns=col_map)[["frequency (Hz)", "Rs (Ohm)", "Xs (Ohm)"]].copy()
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    match = re.search(r"(n\d+)", fp.stem)
    key = match.group(1) if match else "n1"
    return {key: df}, None


def load_nr_generic(filepath):
    """Generic whitespace/comma Q, R, [dR] text file for NR (ORSO-like reduced data)."""
    fp = Path(filepath)
    df = pd.read_csv(fp, comment="#", sep=r"\s+|,", engine="python", header=None)
    if df.shape[1] < 2:
        raise ValueError(f"NR data file '{fp.name}': need >= 2 columns (Q, R).")
    Q = df.iloc[:, 0].to_numpy(dtype=float)
    R = df.iloc[:, 1].to_numpy(dtype=float)
    R_err = df.iloc[:, 2].to_numpy(dtype=float) if df.shape[1] >= 3 else None
    order = np.argsort(Q)
    Q, R = Q[order], R[order]
    if R_err is not None:
        R_err = R_err[order]
    out = pd.DataFrame({"Q (A^-1)": Q, "R": R})
    if R_err is not None:
        out["R_err"] = R_err
    return out, {}


def load_spr_generic(filepath):
    """Generic whitespace/comma angle(deg), R, [dR] text file for SPR."""
    fp = Path(filepath)
    df = pd.read_csv(fp, comment="#", sep=r"\s+|,", engine="python", header=None)
    if df.shape[1] < 2:
        raise ValueError(f"SPR data file '{fp.name}': need >= 2 columns (angle_deg, R).")
    aoi = df.iloc[:, 0].to_numpy(dtype=float)
    R = df.iloc[:, 1].to_numpy(dtype=float)
    R_err = df.iloc[:, 2].to_numpy(dtype=float) if df.shape[1] >= 3 else None
    order = np.argsort(aoi)
    aoi, R = aoi[order], R[order]
    if R_err is not None:
        R_err = R_err[order]
    out = pd.DataFrame({"angle (deg)": aoi, "R": R})
    if R_err is not None:
        out["R_err"] = R_err
    return out, {}


LOADERS_BY_EXT = {
    ".dat": load_se_jaw,
    ".ras": load_xrr_rigaku,
}


def sniff_and_load(filepath, technique):
    """Pick the right loader given a technique hint and the file extension."""
    fp = Path(filepath)
    ext = fp.suffix.lower()
    if technique == "SE":
        return load_se_jaw(fp)
    if technique == "XRR":
        if ext == ".ras":
            return load_xrr_rigaku(fp)
        return load_xrr_generic(fp)
    if technique == "NR":
        return load_nr_generic(fp)
    if technique == "SPR":
        return load_spr_generic(fp)
    if technique == "QCM":
        if fp.is_dir():
            return load_qcm_imes_folder(fp)
        return load_qcm_single_csv(fp)
    raise ValueError(f"Unknown technique: {technique}")