"""
server.py
=========
Flask application: SE / XRR / QCM / NR model prediction, fitting, and
DataFed integration.

Run with:  python server.py
Then open http://localhost:5000
"""

import copy
import io
import json
import os
import shutil
import threading
import traceback
import uuid
import warnings
from pathlib import Path

import numpy as np
from flask import Flask, request, jsonify, session, send_file, render_template

import physics as P
import loaders as L
import datafed_integration as DF
from session_store import get_session, new_session_id

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR.parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("MODALFIT_SECRET", "dev-secret-change-me")

TECHNIQUES = ["SE", "SPR", "QCM", "XRR", "NR"]


# ═══════════════════════════════════════════════════════════════════════════
# Session helper
# ═══════════════════════════════════════════════════════════════════════════

def _sess():
    if "sid" not in session:
        session["sid"] = new_session_id()
    return get_session(session["sid"])


def _sess_upload_dir(sess_id):
    d = UPLOAD_DIR / sess_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# ═══════════════════════════════════════════════════════════════════════════
# Page
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


# ═══════════════════════════════════════════════════════════════════════════
# Model loading
# ═══════════════════════════════════════════════════════════════════════════

def _apply_model_payload(sess, data: dict, filename: str = ""):
    """Parse a slab-model JSON dict and load it into the session."""
    stack, full = P.normalize_stack(data)
    sess.stack = stack
    sess.raw_stack = copy.deepcopy(stack)
    sess.model_meta = {
        "stack_id": full.get("stack_id"),
        "sample_id": full.get("sample_id"),
        "filename": filename,
        "n_layers": full.get("n_layers", max(0, len(stack) - 2)),
    }
    sess.params = P.extract_params(stack)


def _model_state_payload(sess) -> dict:
    """Return the dict the UI needs after any model load (upload or DataFed pull)."""
    return {
        "ok": True,
        "model_meta": sess.model_meta,
        "stack": _stack_for_display(sess.stack),
        "params": [p.to_dict() for p in sess.params],
        "tech_active": sess.tech_active,
        "tech_settings": sess.tech_settings,
        "tech_weights": sess.tech_weights,
        "exp_data_meta": sess.exp_data_meta,
        "algorithms": P.FitEngine.ALGORITHMS,
    }


@app.route("/api/model/upload", methods=["POST"])
def model_upload():
    sess = _sess()
    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        data = json.load(f.stream)
    except Exception as exc:
        return jsonify({"error": f"Invalid JSON: {exc}"}), 400
    try:
        _apply_model_payload(sess, data, filename=f.filename)
    except Exception as exc:
        return jsonify({"error": f"Could not parse slab model: {exc}"}), 400
    return jsonify(_model_state_payload(sess))


@app.route("/api/model/state", methods=["GET"])
def model_state():
    sess = _sess()
    if sess.stack is None:
        return jsonify({"loaded": False})
    return jsonify({
        "loaded": True,
        "model_meta": sess.model_meta,
        "stack": _stack_for_display(sess.stack),
        "params": [p.to_dict() for p in sess.params],
        "tech_active": sess.tech_active,
        "tech_settings": sess.tech_settings,
        "tech_weights": sess.tech_weights,
        "exp_data_meta": sess.exp_data_meta,
        "algorithms": P.FitEngine.ALGORITHMS,
    })


@app.route("/api/model/reset", methods=["POST"])
def model_reset():
    sess = _sess()
    if sess.raw_stack is None:
        return jsonify({"error": "No model loaded."}), 400
    sess.stack = copy.deepcopy(sess.raw_stack)
    sess.params = P.extract_params(sess.stack)
    return jsonify({"ok": True, "stack": _stack_for_display(sess.stack),
                    "params": [p.to_dict() for p in sess.params]})


@app.route("/api/model/molecular", methods=["POST"])
def model_molecular():
    """
    Update the molecular.formula and/or molecular.density_g_cm3 for one
    layer (identified by its label).  Called live as the user edits the
    Molecular Formulae panel; returns the updated stack so the UI can
    re-render the stack diagram and immediately re-predict.

    Body: { "label": "<layer label>", "formula": "...", "density_g_cm3": 1.05 }
    Either field may be omitted to leave it unchanged.
    """
    sess = _sess()
    if sess.stack is None:
        return jsonify({"error": "No model loaded."}), 400
    body   = request.get_json(force=True) or {}
    label  = (body.get("label") or "").strip()
    if not label:
        return jsonify({"error": "label required"}), 400

    formula     = body.get("formula")     # None = don't touch
    density_raw = body.get("density_g_cm3")

    updated = False
    for entry in sess.stack:
        if entry.get("label") == label:
            mol = entry.setdefault("molecular", {})
            if formula is not None:
                mol["formula"] = formula.strip() or None
            if density_raw is not None:
                try:
                    mol["density_g_cm3"] = float(density_raw)
                except (TypeError, ValueError):
                    mol["density_g_cm3"] = None
            updated = True
            break

    if not updated:
        return jsonify({"error": f"No layer with label '{label}'"}), 404

    return jsonify({
        "ok": True,
        "stack": _stack_for_display(sess.stack),
    })


def _stack_for_display(stack):
    """Strip internal-only keys before sending to client."""
    out = []
    for e in stack:
        e2 = {k: v for k, v in e.items() if not k.startswith("_")}
        out.append(e2)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Substrate library
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/substrates", methods=["GET"])
def substrates_list():
    technique = request.args.get("technique")
    if technique:
        return jsonify({"substrates": P.substrate_choices_for_technique(technique)})
    return jsonify({"substrates": P.list_substrates()})


@app.route("/api/substrates/apply", methods=["POST"])
def substrates_apply():
    sess = _sess()
    if sess.stack is None:
        return jsonify({"error": "No model loaded."}), 400
    body = request.get_json(force=True)
    key = body.get("substrate_key")
    if not key:
        return jsonify({"error": "substrate_key required"}), 400
    try:
        sess.stack = P.apply_substrate(sess.stack, key)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 400
    sess.params = P.extract_params(sess.stack)
    return jsonify({"ok": True, "stack": _stack_for_display(sess.stack),
                    "params": [p.to_dict() for p in sess.params]})


# ═══════════════════════════════════════════════════════════════════════════
# Parameter editing (values, bounds, vary toggles)
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/params/update", methods=["POST"])
def params_update():
    """
    Body: {"updates": [{"key": "...", "value": 1.0, "lo": ..., "hi": ..., "vary": true}, ...]}
    Any field omitted is left unchanged. Updates ParamSpec objects AND
    writes value changes back into the stack so predictions reflect them.
    """
    sess = _sess()
    if sess.stack is None:
        return jsonify({"error": "No model loaded."}), 400
    body = request.get_json(force=True)
    updates = {u["key"]: u for u in body.get("updates", [])}
    by_key = {p.key: p for p in sess.params}
    for key, u in updates.items():
        sp = by_key.get(key)
        if sp is None:
            continue
        if "value" in u and u["value"] is not None:
            sp.value = float(u["value"])
        if "lo" in u and u["lo"] is not None:
            sp.lo = float(u["lo"])
        if "hi" in u and u["hi"] is not None:
            sp.hi = float(u["hi"])
        if "vary" in u:
            sp.vary = bool(u["vary"])

    # Push current param VALUES back into the stack (so non-varying display
    # also reflects manual edits made via the parameter table / sliders).
    vp = {p.key: p.value for p in sess.params if not p.key.startswith("__scale")}
    sess.stack = P._apply_vary_params(sess.stack, vp)
    return jsonify({"ok": True, "params": [p.to_dict() for p in sess.params]})


@app.route("/api/params/toggle_all", methods=["POST"])
def params_toggle_all():
    sess = _sess()
    body = request.get_json(force=True)
    state = bool(body.get("vary", True))
    field = body.get("field")  # optional: only toggle params matching a field suffix
    for p in sess.params:
        if field is None or p.key.endswith(f":{field}") or (field == "scale" and p.key.startswith("__scale")):
            p.vary = state
    return jsonify({"ok": True, "params": [p.to_dict() for p in sess.params]})


# ═══════════════════════════════════════════════════════════════════════════
# Technique settings / active toggles / weights
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/technique/settings", methods=["POST"])
def technique_settings():
    sess = _sess()
    body = request.get_json(force=True)
    tech = body.get("technique")
    if tech not in TECHNIQUES:
        return jsonify({"error": "invalid technique"}), 400
    settings = body.get("settings", {})
    sess.tech_settings.setdefault(tech, {}).update(settings)
    return jsonify({"ok": True, "tech_settings": sess.tech_settings})


@app.route("/api/technique/active", methods=["POST"])
def technique_active():
    sess = _sess()
    body = request.get_json(force=True)
    tech = body.get("technique")
    active = bool(body.get("active", False))
    if tech not in TECHNIQUES:
        return jsonify({"error": "invalid technique"}), 400
    sess.tech_active[tech] = active
    return jsonify({"ok": True, "tech_active": sess.tech_active})


@app.route("/api/technique/weights", methods=["POST"])
def technique_weights():
    sess = _sess()
    body = request.get_json(force=True)
    for tech, w in (body.get("weights") or {}).items():
        if tech in TECHNIQUES:
            sess.tech_weights[tech] = float(w)
    return jsonify({"ok": True, "tech_weights": sess.tech_weights})


# ═══════════════════════════════════════════════════════════════════════════
# Experimental data upload
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/data/upload", methods=["POST"])
def data_upload():
    """
    multipart/form-data with field 'technique' in {SE,XRR,QCM,NR} and one
    or more files under 'files'. For QCM, multiple per-overtone CSVs may
    be sent together.
    """
    sess = _sess()
    sid = session["sid"]
    technique = request.form.get("technique")
    if technique not in TECHNIQUES:
        return jsonify({"error": "invalid technique"}), 400
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    tech_dir = _sess_upload_dir(sid) / technique
    if tech_dir.exists():
        shutil.rmtree(tech_dir)
    tech_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for f in files:
        dest = tech_dir / f.filename
        f.save(dest)
        saved_paths.append(dest)

    try:
        display_meta = _load_technique_file_into_session(sess, technique, saved_paths)
    except Exception as exc:
        return jsonify({"error": f"Could not parse {technique} data: {exc}"}), 400

    return jsonify({
        "ok": True,
        "technique": technique,
        "meta": display_meta,
        "tech_active": sess.tech_active,
        "tech_settings": sess.tech_settings,
    })


def _load_technique_file_into_session(sess, technique, paths):
    """
    Parse data file(s) for one technique and load the result into the
    session: sets exp_data / exp_data_meta / tech_active, and (matching the
    original desktop app) auto-populates the XRR wavelength setting from
    .ras metadata when present. Shared by the manual upload route and both
    DataFed routes so this behavior can't silently drift between them.
    Returns the display-meta dict for the loaded technique.
    """
    if technique == "QCM" and len(paths) > 1:
        tech_dir = paths[0].parent
        data, meta = L.load_qcm_imes_folder(tech_dir)
    else:
        data, meta = L.sniff_and_load(paths[0], technique)
    physics_ready, display_meta = _to_physics_ready(technique, data, meta, paths)
    sess.exp_data[technique] = physics_ready
    sess.exp_data_meta[technique] = display_meta
    sess.tech_active[technique] = True
    if technique == "XRR" and display_meta.get("wavelength_A"):
        sess.tech_settings.setdefault("XRR", {})["wavelength_A"] = display_meta["wavelength_A"]
    return display_meta


def _to_physics_ready(technique, data, meta, saved_paths):
    """Convert a loader's raw DataFrame/dict output into the tuple/dict
    shape physics.FitEngine expects, plus a small JSON-safe meta blob for
    the UI (point counts, filenames, and arrays for plotting)."""
    if technique == "SE":
        df = data
        wl = df["wavelength (nm)"].to_numpy(dtype=float)
        psi = df["psi (deg)"].to_numpy(dtype=float)
        delta = df["delta (deg)"].to_numpy(dtype=float)
        psi_err = df["psi_err (deg)"].to_numpy(dtype=float) if "psi_err (deg)" in df else None
        del_err = df["delta_err (deg)"].to_numpy(dtype=float) if "delta_err (deg)" in df else None
        physics_ready = (wl, psi, psi_err, wl, delta, del_err)
        disp = {
            "filename": saved_paths[0].name, "n_points": len(wl),
            "plot": {"wavelength": wl.tolist(), "psi": psi.tolist(), "delta": delta.tolist()},
        }
        return physics_ready, disp

    if technique == "XRR":
        df = data
        if "Q (A^-1)" in df.columns:
            Q = df["Q (A^-1)"].to_numpy(dtype=float)
        else:
            Q = df["Q (\u00c5\u207b\u00b9)"].to_numpy(dtype=float)
        R = df["R"].to_numpy(dtype=float)
        R_err = df["R_err"].to_numpy(dtype=float) if "R_err" in df.columns else None
        physics_ready = (Q, R, R_err)
        wl_A = None
        if meta:
            raw_wl = meta.get("MEAS_COND_WAVELENGTH_1")
            if raw_wl:
                try:
                    wl_A = float(str(raw_wl).strip().strip('"').split()[0])
                except (ValueError, IndexError):
                    wl_A = None
        disp = {
            "filename": saved_paths[0].name, "n_points": len(Q),
            "wavelength_A": wl_A,
            "plot": {"Q": Q.tolist(), "R": R.tolist()},
        }
        return physics_ready, disp

    if technique == "NR":
        df = data
        Q = df["Q (A^-1)"].to_numpy(dtype=float)
        R = df["R"].to_numpy(dtype=float)
        R_err = df["R_err"].to_numpy(dtype=float) if "R_err" in df.columns else None
        physics_ready = (Q, R, R_err)
        disp = {
            "filename": saved_paths[0].name, "n_points": len(Q),
            "plot": {"Q": Q.tolist(), "R": R.tolist()},
        }
        return physics_ready, disp

    if technique == "SPR":
        df = data
        aoi = df["angle (deg)"].to_numpy(dtype=float)
        R = df["R"].to_numpy(dtype=float)
        R_err = df["R_err"].to_numpy(dtype=float) if "R_err" in df.columns else None
        physics_ready = (aoi, R, R_err)
        disp = {
            "filename": saved_paths[0].name, "n_points": len(aoi),
            "plot": {"angle": aoi.tolist(), "R": R.tolist()},
        }
        return physics_ready, disp

    if technique == "QCM":
        ov_dict = data  # {n-key: df}
        ov_exp = {}
        plot = {}
        for key, df in ov_dict.items():
            n = int(key.replace("n", ""))
            f_arr = df["frequency (Hz)"].to_numpy(dtype=float)
            Rs = df["Rs (Ohm)"].to_numpy(dtype=float)
            Xs = df["Xs (Ohm)"].to_numpy(dtype=float)
            denom = Rs ** 2 + Xs ** 2
            denom = np.where(denom > 0, denom, np.nan)
            G = Rs / denom
            B = -Xs / denom
            valid = np.isfinite(f_arr) & np.isfinite(G) & np.isfinite(B)
            ov_exp[n] = (f_arr[valid], G[valid], B[valid])
            plot[key] = {"frequency": f_arr[valid].tolist(),
                         "G": (G[valid] * 1e3).tolist(),
                         "B": (B[valid] * 1e3).tolist()}
        disp = {
            "filename": ", ".join(p.name for p in saved_paths),
            "n_overtones": len(ov_exp),
            "overtones": sorted(ov_exp.keys()),
            "plot": plot,
        }
        return ov_exp, disp

    raise ValueError(technique)


@app.route("/api/data/clear", methods=["POST"])
def data_clear():
    sess = _sess()
    body = request.get_json(force=True) or {}
    tech = body.get("technique")
    if tech:
        sess.exp_data.pop(tech, None)
        sess.exp_data_meta.pop(tech, None)
        sess.tech_active[tech] = False
    else:
        sess.exp_data.clear()
        sess.exp_data_meta.clear()
        sess.tech_active = {t: False for t in TECHNIQUES}
    return jsonify({"ok": True, "tech_active": sess.tech_active})


# ═══════════════════════════════════════════════════════════════════════════
# Prediction + chi-squared
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Compute model curves for the requested techniques (or all active ones)
    using the CURRENT stack + param values, overlay with experimental data
    if loaded, and report chi-squared per technique.
    """
    sess = _sess()
    if sess.stack is None:
        return jsonify({"error": "No model loaded."}), 400
    body = request.get_json(force=True) or {}
    requested = body.get("techniques") or [t for t in TECHNIQUES if sess.tech_active.get(t)]

    vp = {p.key: p.value for p in sess.params}
    out = {}
    for tech in requested:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out[tech] = _predict_one(sess, tech, vp)
                if caught:
                    out[tech]["warnings"] = [str(w.message) for w in caught]
        except Exception as exc:
            out[tech] = {"error": str(exc)}
    return jsonify({"ok": True, "results": out})


def _predict_one(sess, tech, vp):
    stack = sess.stack
    s = sess.tech_settings.get(tech, {})

    if tech == "SE":
        aoi = s.get("aoi", 70.0)
        fit_lo, fit_hi = s.get("fit_wl_min"), s.get("fit_wl_max")
        if tech in sess.exp_data:
            wl_d, psi_d, psi_err, wl_d2, del_d, del_err = sess.exp_data[tech]
            wl_nm = np.union1d(wl_d, wl_d2)
        else:
            wl_nm = np.linspace(s.get("wl_min", 200.0), s.get("wl_max", 1000.0),
                                int(s.get("n_pts", 300)))
        psi_m, del_m = P.compute_se(stack, wl_nm, aoi_deg=aoi, vary_params=vp)
        result = {
            "wavelength": wl_nm.tolist(),
            "psi": psi_m.tolist() if s.get("show_psi", True) else None,
            "delta": del_m.tolist() if s.get("show_delta", True) else None,
            "fit_range": [fit_lo, fit_hi],
        }
        if tech in sess.exp_data:
            wl_d, psi_d, psi_err, wl_d2, del_d, del_err = sess.exp_data[tech]
            m1 = P._range_mask(wl_d, fit_lo, fit_hi)
            m2 = P._range_mask(wl_d2, fit_lo, fit_hi)
            psi_m_i = np.interp(wl_d, wl_nm, psi_m)
            del_m_i = np.interp(wl_d2, wl_nm, del_m)
            if m1.any():
                result["chi2_psi"] = P.chi2(psi_m_i[m1], psi_d[m1],
                                            psi_err[m1] if psi_err is not None else None)
            if m2.any():
                result["chi2_delta"] = P.chi2(del_m_i[m2], del_d[m2],
                                              del_err[m2] if del_err is not None else None)
            chi2_parts = [v for v in (result.get("chi2_psi"), result.get("chi2_delta")) if v is not None]
            if chi2_parts:
                result["chi2"] = sum(chi2_parts) / len(chi2_parts)
            result["data"] = {"wavelength": wl_d.tolist(), "psi": psi_d.tolist(), "in_fit": m1.tolist(),
                              "wavelength2": wl_d2.tolist(), "delta": del_d.tolist(), "in_fit2": m2.tolist()}
        return result

    if tech == "XRR":
        fit_lo, fit_hi = s.get("fit_q_min"), s.get("fit_q_max")
        if tech in sess.exp_data:
            Q_d, R_d, R_err = sess.exp_data[tech]
            Q_arr = Q_d
        else:
            Q_arr = np.linspace(s.get("q_min", 0.01), s.get("q_max", 0.6), int(s.get("n_pts", 400)))
        R_m = P.compute_xrr(stack, Q_arr, wavelength_A=s.get("wavelength_A", 1.5406),
                            vary_params=vp, use_material_sld=s.get("use_material_sld", True),
                            sample_length=s.get("sample_length", 10.0),
                            beam_height=s.get("beam_height", 0.05),
                            scale=s.get("scale", 1.0))
        result = {"Q": Q_arr.tolist(), "R": R_m.tolist(), "fit_range": [fit_lo, fit_hi]}
        if tech in sess.exp_data:
            Q_d, R_d, R_err = sess.exp_data[tech]
            m = P._range_mask(Q_d, fit_lo, fit_hi)
            R_m_at_d = P.compute_xrr(stack, Q_d, wavelength_A=s.get("wavelength_A", 1.5406),
                                     vary_params=vp, use_material_sld=s.get("use_material_sld", True),
                                     sample_length=s.get("sample_length", 10.0),
                                     beam_height=s.get("beam_height", 0.05),
                                     scale=s.get("scale", 1.0))
            if m.any():
                if s.get("log_scale", True):
                    y_m = np.log10(np.where(R_m_at_d[m] > 0, R_m_at_d[m], 1e-10))
                    y_d = np.log10(np.where(R_d[m] > 0, R_d[m], 1e-10))
                    result["chi2"] = P.chi2(y_m, y_d)
                else:
                    result["chi2"] = P.chi2(R_m_at_d[m], R_d[m], R_err[m] if R_err is not None else None)
            result["data"] = {"Q": Q_d.tolist(), "R": R_d.tolist(), "in_fit": m.tolist()}
        return result

    if tech == "NR":
        fit_lo, fit_hi = s.get("fit_q_min"), s.get("fit_q_max")
        if tech in sess.exp_data:
            Q_d, R_d, R_err = sess.exp_data[tech]
            Q_arr = Q_d
        else:
            Q_arr = np.linspace(s.get("q_min", 0.005), s.get("q_max", 0.3), int(s.get("n_pts", 400)))
        R_m = P.compute_nr(stack, Q_arr, wavelength_A=s.get("wavelength_A", 4.75),
                           vary_params=vp, use_material_sld=s.get("use_material_sld", True),
                           sample_length=s.get("sample_length", 10.0),
                           beam_height=s.get("beam_height", 0.05),
                           scale=s.get("scale", 1.0))
        result = {"Q": Q_arr.tolist(), "R": R_m.tolist(), "fit_range": [fit_lo, fit_hi]}
        if tech in sess.exp_data:
            Q_d, R_d, R_err = sess.exp_data[tech]
            m = P._range_mask(Q_d, fit_lo, fit_hi)
            R_m_at_d = P.compute_nr(stack, Q_d, wavelength_A=s.get("wavelength_A", 4.75),
                                    vary_params=vp, use_material_sld=s.get("use_material_sld", True),
                                    sample_length=s.get("sample_length", 10.0),
                                    beam_height=s.get("beam_height", 0.05),
                                    scale=s.get("scale", 1.0))
            if m.any():
                if s.get("log_scale", True):
                    y_m = np.log10(np.where(R_m_at_d[m] > 0, R_m_at_d[m], 1e-10))
                    y_d = np.log10(np.where(R_d[m] > 0, R_d[m], 1e-10))
                    result["chi2"] = P.chi2(y_m, y_d)
                else:
                    result["chi2"] = P.chi2(R_m_at_d[m], R_d[m], R_err[m] if R_err is not None else None)
            result["data"] = {"Q": Q_d.tolist(), "R": R_d.tolist(), "in_fit": m.tolist()}
        return result

    if tech == "SPR":
        fit_lo, fit_hi = s.get("fit_aoi_min"), s.get("fit_aoi_max")
        wl_nm = s.get("wavelength_nm", 632.8)
        pol = s.get("polarization", 1.0)
        scale = s.get("scale", 1.0)
        offset = s.get("offset", 0.0)
        include_oil = s.get("include_oil", False)
        vp_spr = dict(vp)
        vp_spr.setdefault("__scale_spr__", scale)
        vp_spr.setdefault("__offset_spr__", offset)
        vp_spr.setdefault("__spr_resolution_deg__", s.get("resolution_deg", 0.0))
        if tech in sess.exp_data:
            aoi_d, R_d, R_err = sess.exp_data[tech]
            aoi_arr = aoi_d
        else:
            aoi_arr = np.linspace(s.get("aoi_min", 35.0), s.get("aoi_max", 65.0), int(s.get("n_pts", 400)))
        R_m = P.compute_spr(stack, aoi_arr, wavelength_nm=wl_nm, polarization=pol,
                            include_oil=include_oil, vary_params=vp_spr)
        result = {"angle": aoi_arr.tolist(), "R": R_m.tolist(), "fit_range": [fit_lo, fit_hi]}
        if tech in sess.exp_data:
            aoi_d, R_d, R_err = sess.exp_data[tech]
            m = P._range_mask(aoi_d, fit_lo, fit_hi)
            R_m_at_d = P.compute_spr(stack, aoi_d, wavelength_nm=wl_nm, polarization=pol,
                                     include_oil=include_oil, vary_params=vp_spr)
            if m.any():
                result["chi2"] = P.chi2(R_m_at_d[m], R_d[m], R_err[m] if R_err is not None else None)
            result["data"] = {"angle": aoi_d.tolist(), "R": R_d.tolist(), "in_fit": m.tolist()}
        return result

    if tech == "QCM":
        enabled_overtones = s.get("overtones") or [1, 3, 5, 7, 9, 11, 13, 15, 17]
        if tech in sess.exp_data:
            overtones = sorted(set(sess.exp_data[tech].keys()) & set(enabled_overtones))
            if not overtones:
                overtones = sorted(sess.exp_data[tech].keys())
        else:
            overtones = sorted(enabled_overtones)
        fit_df_min, fit_df_max = s.get("fit_df_min"), s.get("fit_df_max")
        res = P.compute_qcm(stack, f_fund=s.get("f_fund", 5e6), overtones=overtones,
                            C0=s.get("C0", P.SARK_C0_DEFAULT),
                            R1_base=s.get("R1_base", P.SARK_R1_DEFAULT),
                            f_span_rel=s.get("span", 2e-4),
                            vary_params=vp)
        result = {"overtones": {}, "fit_range_kHz": [fit_df_min, fit_df_max]}
        total_chi2, n_chi2 = 0.0, 0
        for n in overtones:
            if n not in res:
                continue
            r = res[n]
            entry = {
                "f_off_kHz": r["f_off"].tolist(),
                "G_mS": (r["G"] * 1e3).tolist() if s.get("show_G", True) else None,
                "B_mS": (r["B"] * 1e3).tolist() if s.get("show_B", True) else None,
                "f0_MHz": r["f0"] / 1e6,
            }
            if tech in sess.exp_data and n in sess.exp_data[tech]:
                f_d, G_d, B_d = sess.exp_data[tech][n]
                f0_data = r["f0"]
                df_d_kHz = (f_d - f0_data) * 1e-3
                m = P._range_mask(df_d_kHz, fit_df_min, fit_df_max)
                if m.any():
                    G_m_i = np.interp(f_d[m], r["f"], r["G"])
                    B_m_i = np.interp(f_d[m], r["f"], r["B"])
                    c2_g = P.chi2(G_m_i, G_d[m])
                    c2_b = P.chi2(B_m_i, B_d[m])
                    entry["chi2_G"] = c2_g
                    entry["chi2_B"] = c2_b
                    entry["chi2"] = (c2_g + c2_b) / 2.0
                    total_chi2 += entry["chi2"]
                    n_chi2 += 1
                entry["data"] = {
                    "f_off_kHz": df_d_kHz.tolist(),
                    "G_mS": (G_d * 1e3).tolist(),
                    "B_mS": (B_d * 1e3).tolist(),
                    "in_fit": m.tolist(),
                }
            result["overtones"][str(n)] = entry
        if n_chi2:
            result["chi2"] = total_chi2 / n_chi2
        return result

    raise ValueError(tech)


# ═══════════════════════════════════════════════════════════════════════════
# Fitting (background thread + polling)
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/fit/start", methods=["POST"])
def fit_start():
    sess = _sess()
    if sess.stack is None:
        return jsonify({"error": "No model loaded."}), 400
    body = request.get_json(force=True) or {}
    algorithm = body.get("algorithm", "L-BFGS-B")
    n_steps = int(body.get("n_steps", 500))
    n_walkers = int(body.get("n_walkers", 32))

    with sess.lock:
        if sess.fit_running:
            return jsonify({"error": "A fit is already running for this session."}), 409
        vary_specs = [p for p in sess.params if p.vary]
        if not vary_specs:
            return jsonify({"error": "No parameters are toggled to vary."}), 400
        active = {t: bool(sess.tech_active.get(t)) for t in TECHNIQUES}
        if not any(active.get(t) and t in sess.exp_data for t in TECHNIQUES):
            return jsonify({"error": "No active technique has experimental data loaded."}), 400

        sess.fit_running = True
        sess.fit_stop_flag = False
        sess.fit_log = []

        def _cb(msg):
            sess.fit_log.append(msg)
            if len(sess.fit_log) > 2000:
                sess.fit_log = sess.fit_log[-1000:]

        def _worker():
            try:
                engine = P.FitEngine(
                    sess.stack, sess.exp_data, sess.tech_active, sess.params,
                    se_settings=sess.tech_settings.get("SE", {}),
                    xrr_settings=sess.tech_settings.get("XRR", {}),
                    qcm_settings=sess.tech_settings.get("QCM", {}),
                    nr_settings=sess.tech_settings.get("NR", {}),
                    spr_settings=sess.tech_settings.get("SPR", {}),
                    callback=_cb, tech_weights=sess.tech_weights)
                engine.run(algorithm=algorithm, n_walkers=n_walkers, n_steps=n_steps)
                best = engine.best_vary_params()
                for p in sess.params:
                    if p.key in best:
                        p.value = best[p.key]
                vp_final = {p.key: p.value for p in sess.params}
                sess.stack = P._apply_vary_params(sess.stack, vp_final)
            except Exception as exc:
                _cb(f"[ERROR] {exc}")
                _cb(traceback.format_exc())
            finally:
                sess.fit_running = False

        sess.fit_thread = threading.Thread(target=_worker, daemon=True)
        sess.fit_thread.start()

    return jsonify({"ok": True, "started": True})


@app.route("/api/fit/status", methods=["GET"])
def fit_status():
    sess = _sess()
    since = int(request.args.get("since", 0))
    log_slice = sess.fit_log[since:]
    return jsonify({
        "running": sess.fit_running,
        "log": log_slice,
        "log_len": len(sess.fit_log),
        "params": [p.to_dict() for p in sess.params],
    })


@app.route("/api/fit/stop", methods=["POST"])
def fit_stop():
    # Cooperative stop is not wired into every optimizer (scipy callbacks
    # vary); we simply mark the flag, the UI reflects best-effort.
    sess = _sess()
    sess.fit_stop_flag = True
    return jsonify({"ok": True})


# ═══════════════════════════════════════════════════════════════════════════
# Export
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/model/export", methods=["GET"])
def model_export():
    sess = _sess()
    if sess.stack is None:
        return jsonify({"error": "No model loaded."}), 400
    payload = {
        **sess.model_meta,
        "stack": _stack_for_display(sess.stack),
    }
    json_str = json.dumps(payload, indent=2)
    fmt = request.args.get("fmt", "download")
    if fmt == "json":
        # Return as JSON body so the browser's JS can trigger a save-file dialog
        # without a full page navigation (used by the Save Model dialog).
        return jsonify({"ok": True, "json": json_str,
                        "filename": f"{sess.model_meta.get('stack_id') or 'model'}_fitted.json"})
    buf = io.BytesIO(json_str.encode("utf-8"))
    buf.seek(0)
    fname = f"{sess.model_meta.get('stack_id') or 'model'}_fitted.json"
    return send_file(buf, mimetype="application/json", as_attachment=True, download_name=fname)


@app.route("/api/datafed/push_model", methods=["POST"])
def datafed_push_model():
    """Push the current model JSON to DataFed as a new dated child of the
    sample root node. Never overwrites: every push creates a fresh record
    with a datetime-stamped filename so all versions are preserved."""
    sess = _sess()
    sid = session["sid"]
    if sess.stack is None:
        return jsonify({"error": "No model loaded."}), 400
    body = request.get_json(force=True) or {}
    sample_id = (body.get("sample_id") or "").strip()
    if not sample_id:
        return jsonify({"error": "sample_id required"}), 400

    payload = {**sess.model_meta, "stack": _stack_for_display(sess.stack)}
    tmp_dir = _sess_upload_dir(sid) / "model_push"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    import datetime as _dt
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = (sess.model_meta.get("stack_id") or "model")
    tmp_path = tmp_dir / f"{stem}_model_{ts}.json"
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    log = []
    try:
        new_id = DF.push_model_json(sample_id, tmp_path, progress_cb=log.append)
    except DF.DataFedError as exc:
        return jsonify({"error": str(exc), "log": log}), 400
    finally:
        try: tmp_path.unlink()
        except Exception: pass

    return jsonify({"ok": True, "new_id": new_id, "log": log})


# ═══════════════════════════════════════════════════════════════════════════
# DataFed
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/api/datafed/available", methods=["GET"])
def datafed_available():
    return jsonify({"available": DF.is_available()})


@app.route("/api/datafed/scan", methods=["POST"])
def datafed_scan():
    body = request.get_json(force=True) or {}
    sample_id = (body.get("sample_id") or "").strip()
    if not sample_id:
        return jsonify({"error": "sample_id required"}), 400
    try:
        tree = DF.scan_sample(sample_id)
    except DF.DataFedError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"ok": True, "tree": tree})


@app.route("/api/datafed/pull", methods=["POST"])
def datafed_pull():
    sess = _sess()
    sid = session["sid"]
    body = request.get_json(force=True) or {}
    sample_id = (body.get("sample_id") or "").strip()
    techniques = body.get("techniques")  # optional list
    if not sample_id:
        return jsonify({"error": "sample_id required"}), 400

    out_dir = _sess_upload_dir(sid) / "datafed" / sample_id.replace("/", "_")
    log = []
    try:
        result = DF.pull_sample(sample_id, out_dir,
                                technique_filter=techniques, progress_cb=log.append)
    except DF.DataFedError as exc:
        return jsonify({"error": str(exc), "log": log}), 400

    # Auto-load each pulled technique's data into the session, mirroring
    # the manual /api/data/upload flow (including XRR wavelength auto-fill).
    loaded = {}
    for tech, paths in result.items():
        if not paths:
            continue
        try:
            loaded[tech] = _load_technique_file_into_session(sess, tech, paths)
        except Exception as exc:
            log.append(f"[ERROR] loading {tech} into session: {exc}")

    return jsonify({
        "ok": True,
        "pulled": {t: [str(p.name) for p in paths] for t, paths in result.items()},
        "loaded": loaded,
        "tech_active": sess.tech_active,
        "tech_settings": sess.tech_settings,
        "log": log,
    })


@app.route("/api/datafed/fetch", methods=["POST"])
def datafed_fetch():
    """
    One-shot DataFed action: scan the sample tree AND immediately pull +
    load every linked SE/XRR/QCM/NR experiment, in a single request. This
    is what the UI calls for "Fetch sample" -- the user never has to scan,
    review, and then separately click pull; entering a Sample ID and
    submitting is the whole interaction.
    """
    sess = _sess()
    sid = session["sid"]
    body = request.get_json(force=True) or {}
    sample_id = (body.get("sample_id") or "").strip()
    if not sample_id:
        return jsonify({"error": "sample_id required"}), 400

    try:
        tree = DF.scan_sample(sample_id)
    except DF.DataFedError as exc:
        return jsonify({"error": str(exc)}), 400

    wanted = sorted({e.get("technique") for e in tree["experiments"]
                     if e.get("technique") in TECHNIQUES})

    out_dir = _sess_upload_dir(sid) / "datafed" / sample_id.replace("/", "_")
    log = []

    # ── Auto-pull model JSON from root node ──────────────────────────────
    # Scan the sample root for .json files (not under any experiment node)
    # and load the most recent one as the current slab model.
    model_loaded = False
    try:
        model_rec = DF.find_model_json(sample_id)
        if model_rec:
            log.append(f"Found model JSON on root: {model_rec['name']} ({model_rec['id']})")
            model_dir = out_dir / "model"
            model_path = DF.pull_model_json(model_rec["id"], model_dir)
            log.append(f"Downloaded model JSON: {model_path.name}")
            with open(model_path, "r", encoding="utf-8") as fh:
                model_payload = json.load(fh)
            _apply_model_payload(sess, model_payload)
            model_loaded = True
            log.append("Model loaded into session.")
        else:
            log.append("No model JSON found on sample root node.")
    except DF.DataFedError as exc:
        log.append(f"[WARN] Model JSON pull failed: {exc}")
    except Exception as exc:
        log.append(f"[WARN] Could not load model JSON: {exc}")

    # ── Pull experiment data ─────────────────────────────────────────────
    if not wanted:
        return jsonify({
            "ok": True, "tree": tree, "pulled": {}, "loaded": {},
            "model_loaded": model_loaded,
            "model_state": (_model_state_payload(sess) if model_loaded else None),
            "log": log + ["No SE/XRR/QCM/NR experiments found under this sample."],
        })

    try:
        result = DF.pull_sample(sample_id, out_dir,
                                technique_filter=wanted, progress_cb=log.append)
    except DF.DataFedError as exc:
        return jsonify({"error": str(exc), "tree": tree, "log": log}), 400

    loaded = {}
    for tech, paths in result.items():
        if not paths:
            continue
        try:
            loaded[tech] = _load_technique_file_into_session(sess, tech, paths)
        except Exception as exc:
            log.append(f"[ERROR] loading {tech} into session: {exc}")

    return jsonify({
        "ok": True,
        "tree": tree,
        "pulled": {t: [str(p.name) for p in paths] for t, paths in result.items()},
        "loaded": loaded,
        "model_loaded": model_loaded,
        "model_state": (_model_state_payload(sess) if model_loaded else None),
        "tech_active": sess.tech_active,
        "tech_settings": sess.tech_settings,
        "log": log,
    })


@app.route("/api/datafed/qr_decode", methods=["POST"])
def datafed_qr_decode():
    """Decode a QR code image (uploaded from a phone/scanner) into a sample ID string."""
    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        from PIL import Image
    except ImportError:
        return jsonify({"error": "Pillow not installed on server."}), 500
    try:
        import cv2
        import numpy as _np
        img = Image.open(f.stream).convert("RGB")
        arr = _np.array(img)
        detector = cv2.QRCodeDetector()
        data, points, _ = detector.detectAndDecode(arr)
        if not data:
            return jsonify({"error": "No QR code detected in image."}), 400
        return jsonify({"ok": True, "sample_id": data})
    except ImportError:
        return jsonify({"error": "opencv-python not installed on server; "
                                  "type the Sample ID manually instead."}), 500
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


def _open_browser(url, delay=1.0):
    """Open the user's default browser to the app URL shortly after the
    server starts listening, mirroring refl1d's launch behavior. Runs in a
    background thread so it never blocks server startup."""
    import time
    import webbrowser

    def _go():
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass  # headless / no display available -- just skip silently

    threading.Thread(target=_go, daemon=True).start()


if __name__ == "__main__":
    HOST = os.environ.get("MODALFIT_HOST", "127.0.0.1")
    PORT = int(os.environ.get("MODALFIT_PORT", "5000"))
    NO_BROWSER = os.environ.get("MODALFIT_NO_BROWSER", "").lower() in ("1", "true", "yes")

    if not NO_BROWSER:
        # Always point the browser at localhost regardless of HOST (which
        # may be 0.0.0.0 to also accept LAN connections), since 0.0.0.0
        # isn't itself a browsable address.
        browser_host = "127.0.0.1" if HOST in ("0.0.0.0", "") else HOST
        _open_browser(f"http://{browser_host}:{PORT}/")

    app.run(host=HOST, port=PORT, debug=True, use_reloader=False)