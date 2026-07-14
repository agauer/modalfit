#!/usr/bin/env python3
"""
Slab Model Builder
==================
GUI for generating canonical slab model JSON files for SE, XRR, QCM, and SPR data.
Follows the HTIC spectroscopic data management workflow schema.
 
Naming convention for output:
    {YYYYMMDD}_{sample_id}_slab_v{version}.json
 
Optical dispersion models supported per layer:
    Cauchy      — n(λ) = A + B/λ² + C/λ⁴           (λ in μm)
    Sellmeier   — n²(λ) = 1 + Σ Bᵢλ²/(λ²−Cᵢ)      (λ in μm, up to 3 terms)
    Lorentz     — ε(E) = ε∞ + Σ Aᵢ·Eᵢ²/(Eᵢ²−E²−i·Γᵢ·E)  (E in eV, up to 3 oscillators)
    Tabulated   — external CSV file with columns: wavelength (nm), n, k
 
Stack order (top → bottom):
    Ambient medium  (semi-infinite, no thickness)
    Layer 0         (topmost film layer)
    Layer 1
    ...
    Substrate       (semi-infinite)
"""
 
import json
import os
import re
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
 
# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
 
MATERIAL_TYPES  = ["polymer", "oxide", "metal", "semiconductor",
                   "organic", "inorganic", "bulk_media", "other"]
SUBSTRATES      = ["silicon", "silicon_oxide", "gold", "qcm_sensor",
                   "glass", "sapphire", "other"]
OPTICAL_MODELS  = ["Cauchy", "Sellmeier", "Lorentz", "Tabulated n,k"]
AMBIENT_PRESETS = ["air", "water", "toluene", "custom"]
 
AMBIENT_NK = {           # (n, k) at optical frequencies
    "air":     (1.000, 0.000),
    "water":   (1.333, 0.000),
    "toluene": (1.497, 0.000),
}

AMBIENT_QCM = {          # (density kg/m³, viscosity Pa·s) at ~25 °C
    "air":     (1.20,  1.81e-5),
    "water":   (997.0, 8.90e-4),
    "toluene": (867.0, 5.90e-4),
}

# QCM properties for substrates that need them.
# AT-cut quartz: density 2648 kg/m³, acoustic impedance Z = 8.80×10⁶ kg/m²/s
SUBSTRATE_QCM = {
    "qcm_sensor": {"density": 2648.0, "impedance": 8.80e6},
}
 
PAD  = {"padx": 6, "pady": 3}
PADX = {"padx": 6}
 
 
# ---------------------------------------------------------------------------
# Reusable widget helpers
# ---------------------------------------------------------------------------
 
class LabeledEntry(ttk.Frame):
    def __init__(self, parent, label, width=18, label_width=24, **kw):
        super().__init__(parent)
        ttk.Label(self, text=label, width=label_width, anchor="w").pack(side="left")
        self.var = tk.StringVar()
        ttk.Entry(self, textvariable=self.var, width=width, **kw).pack(side="left", padx=(4, 0))
 
    def get(self):
        return self.var.get().strip()
 
    def set(self, val):
        self.var.set("" if val is None else str(val))
 
    @property
    def float_val(self):
        try:
            return float(self.get())
        except ValueError:
            return None
 
 
class LabeledCombo(ttk.Frame):
    def __init__(self, parent, label, values, width=16, label_width=24, **kw):
        super().__init__(parent)
        ttk.Label(self, text=label, width=label_width, anchor="w").pack(side="left")
        self.var   = tk.StringVar()
        self.combo = ttk.Combobox(self, textvariable=self.var, values=values,
                                  width=width, state="readonly", **kw)
        self.combo.pack(side="left", padx=(4, 0))
 
    def get(self):
        return self.var.get().strip()
 
    def set(self, val):
        self.var.set("" if val is None else str(val))
 
    def bind_change(self, cb):
        self.combo.bind("<<ComboboxSelected>>", cb)
 
 
class BoundedParam(ttk.Frame):
    """Single parameter row: label | value | min | max."""
 
    def __init__(self, parent, label, label_width=18):
        super().__init__(parent)
        ttk.Label(self, text=label, width=label_width, anchor="w").pack(side="left")
        self.value = tk.StringVar()
        self.lo    = tk.StringVar()
        self.hi    = tk.StringVar()
        for var, tag in [(self.value, "value"), (self.lo, "min"), (self.hi, "max")]:
            ttk.Label(self, text=tag, width=5, anchor="e").pack(side="left")
            ttk.Entry(self, textvariable=var, width=9).pack(side="left", padx=(2, 4))
 
    @staticmethod
    def _fon(s):
        try:
            return float(s.strip())
        except ValueError:
            return None
 
    def get(self):
        return {"value": self._fon(self.value.get()),
                "min":   self._fon(self.lo.get()),
                "max":   self._fon(self.hi.get())}
 
    def set(self, d):
        if not isinstance(d, dict):
            return
        self.value.set("" if d.get("value") is None else d["value"])
        self.lo   .set("" if d.get("min")   is None else d["min"])
        self.hi   .set("" if d.get("max")   is None else d["max"])
 
 
# ---------------------------------------------------------------------------
# Optical model editor — dynamically rebuilds based on model selection
# ---------------------------------------------------------------------------
 
class OpticalModelEditor(ttk.LabelFrame):
    """
    Combobox to select dispersion model + dynamic parameter fields below.
 
    Supported models:
        Cauchy     → A, B, C   (k optionally via k_A, k_B)
        Sellmeier  → up to 3 terms, each (B_i, C_i)
        Lorentz    → ε_∞ + up to 3 oscillators, each (amplitude, resonance_eV, broadening_eV)
        Tabulated  → file path picker (CSV: wavelength_nm, n, k)
    """
 
    def __init__(self, parent):
        super().__init__(parent, text="Optical Dispersion")
        self._param_frame = None
        self._model_widgets: dict = {}
 
        selector_row = ttk.Frame(self)
        ttk.Label(selector_row, text="Model", width=24, anchor="w").pack(side="left")
        self._model_var = tk.StringVar(value="Tabulated n,k")
        cb = ttk.Combobox(selector_row, textvariable=self._model_var,
                          values=OPTICAL_MODELS, width=16, state="readonly")
        cb.pack(side="left", padx=(4, 0))
        cb.bind("<<ComboboxSelected>>", self._rebuild)
        selector_row.pack(anchor="w", **PAD)
 
        self._param_frame = ttk.Frame(self)
        self._param_frame.pack(fill="x")
        self._rebuild()
 
    # ── Build / rebuild parameter area ──────────────────────────────────────
 
    def _rebuild(self, _event=None):
        for w in self._param_frame.winfo_children():
            w.destroy()
        self._model_widgets.clear()
 
        m = self._model_var.get()
        if m == "Cauchy":
            self._build_cauchy()
        elif m == "Sellmeier":
            self._build_sellmeier()
        elif m == "Lorentz":
            self._build_lorentz()
        elif m == "Tabulated n,k":
            self._build_tabulated()
 
    def _build_cauchy(self):
        f = self._param_frame
        ttk.Label(f, text="n(λ) = A + B/λ² + C/λ⁴    (λ in μm)",
                  foreground="gray").pack(anchor="w", padx=6)
        for key, lbl in [("A", "A  (n₀)"), ("B", "B  (μm²)"), ("C", "C  (μm⁴)")]:
            w = BoundedParam(f, lbl)
            w.pack(anchor="w", **PAD)
            self._model_widgets[key] = w
        ttk.Separator(f, orient="horizontal").pack(fill="x", padx=6, pady=4)
        ttk.Label(f, text="Extinction  (optional)",
                  foreground="gray").pack(anchor="w", padx=6)
        for key, lbl in [("k_A", "k_A"), ("k_B", "k_B  (μm²)")]:
            w = BoundedParam(f, lbl)
            w.pack(anchor="w", **PAD)
            self._model_widgets[key] = w
 
    def _build_sellmeier(self):
        f = self._param_frame
        ttk.Label(f, text="n²(λ) = 1 + Σ Bᵢλ²/(λ²−Cᵢ)    (λ in μm, Cᵢ = λᵣᵢ² in μm²)",
                  foreground="gray").pack(anchor="w", padx=6)
        for i in range(1, 4):
            term_f = ttk.LabelFrame(f, text=f"Term {i}")
            B = BoundedParam(term_f, f"B{i}  (dimensionless)")
            C = BoundedParam(term_f, f"C{i}  (μm²)")
            B.pack(anchor="w", **PAD)
            C.pack(anchor="w", **PAD)
            term_f.pack(fill="x", padx=6, pady=2)
            self._model_widgets[f"B{i}"] = B
            self._model_widgets[f"C{i}"] = C
 
    def _build_lorentz(self):
        f = self._param_frame
        ttk.Label(f, text="ε(E) = ε∞ + Σ Aᵢ·Eᵢ²/(Eᵢ²−E²−i·Γᵢ·E)    (E in eV)",
                  foreground="gray").pack(anchor="w", padx=6)
        eps_row = LabeledEntry(f, "ε∞  (high-freq dielectric)")
        eps_row.pack(anchor="w", **PAD)
        self._model_widgets["eps_inf"] = eps_row
        for i in range(1, 4):
            osc_f = ttk.LabelFrame(f, text=f"Oscillator {i}")
            A  = BoundedParam(osc_f, f"Amplitude A{i}")
            E0 = BoundedParam(osc_f, f"Resonance E{i}  (eV)")
            Br = BoundedParam(osc_f, f"Broadening Γ{i}  (eV)")
            A .pack(anchor="w", **PAD)
            E0.pack(anchor="w", **PAD)
            Br.pack(anchor="w", **PAD)
            osc_f.pack(fill="x", padx=6, pady=2)
            self._model_widgets[f"A{i}"]  = A
            self._model_widgets[f"E0_{i}"] = E0
            self._model_widgets[f"Br{i}"] = Br
 
    def _build_tabulated(self):
        f = self._param_frame
        ttk.Label(f, text="CSV columns required: wavelength_nm, n, k",
                  foreground="gray").pack(anchor="w", padx=6, pady=(2, 0))
        path_row = ttk.Frame(f)
        ttk.Label(path_row, text="File path", width=24, anchor="w").pack(side="left")
        self._tab_path = tk.StringVar()
        ttk.Entry(path_row, textvariable=self._tab_path, width=30).pack(side="left", padx=(4, 4))
        ttk.Button(path_row, text="Browse…",
                   command=self._browse_nk).pack(side="left")
        path_row.pack(anchor="w", **PAD)
        self._model_widgets["file"] = self._tab_path
 
    def _browse_nk(self):
        path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv"), ("Text files", "*.txt"), ("All", "*.*")],
            title="Select n,k table file"
        )
        if path:
            self._tab_path.set(path)
 
    # ── Serialise / deserialise ──────────────────────────────────────────────
 
    def get_data(self) -> dict:
        m = self._model_var.get()
        params = {}
 
        if m == "Cauchy":
            for key in ("A", "B", "C", "k_A", "k_B"):
                w = self._model_widgets.get(key)
                params[key] = w.get() if w else None
 
        elif m == "Sellmeier":
            terms = []
            for i in range(1, 4):
                B = self._model_widgets[f"B{i}"].get()
                C = self._model_widgets[f"C{i}"].get()
                # Only include term if at least B value is set
                if B["value"] is not None:
                    terms.append({"B": B, "C": C})
            params["terms"] = terms
 
        elif m == "Lorentz":
            eps_w = self._model_widgets.get("eps_inf")
            params["eps_inf"] = eps_w.float_val if eps_w else None
            oscillators = []
            for i in range(1, 4):
                A  = self._model_widgets[f"A{i}"].get()
                E0 = self._model_widgets[f"E0_{i}"].get()
                Br = self._model_widgets[f"Br{i}"].get()
                if A["value"] is not None:
                    oscillators.append({"amplitude": A, "resonance_eV": E0,
                                        "broadening_eV": Br})
            params["oscillators"] = oscillators
 
        elif m == "Tabulated n,k":
            fvar = self._model_widgets.get("file")
            params["file"] = fvar.get() if hasattr(fvar, "get") else None
 
        return {"model": m, "params": params}
 
    def set_data(self, d: dict):
        if not d:
            return
        m = d.get("model", "Tabulated n,k")
        self._model_var.set(m)
        self._rebuild()
        params = d.get("params", {})
 
        if m == "Cauchy":
            for key in ("A", "B", "C", "k_A", "k_B"):
                w = self._model_widgets.get(key)
                if w:
                    w.set(params.get(key, {}))
 
        elif m == "Sellmeier":
            for i, term in enumerate(params.get("terms", []), start=1):
                if i > 3:
                    break
                self._model_widgets[f"B{i}"].set(term.get("B", {}))
                self._model_widgets[f"C{i}"].set(term.get("C", {}))
 
        elif m == "Lorentz":
            eps_w = self._model_widgets.get("eps_inf")
            if eps_w:
                eps_w.set(params.get("eps_inf"))
            for i, osc in enumerate(params.get("oscillators", []), start=1):
                if i > 3:
                    break
                self._model_widgets[f"A{i}"] .set(osc.get("amplitude",    {}))
                self._model_widgets[f"E0_{i}"].set(osc.get("resonance_eV", {}))
                self._model_widgets[f"Br{i}"].set(osc.get("broadening_eV",{}))
 
        elif m == "Tabulated n,k":
            fvar = self._model_widgets.get("file")
            if hasattr(fvar, "set"):
                fvar.set(params.get("file", ""))
 
 
# ---------------------------------------------------------------------------
# Ambient medium editor
# ---------------------------------------------------------------------------
 
class AmbientEditor(ttk.LabelFrame):
    """
    Semi-infinite ambient medium above the film stack.
    Optical properties: preset scalar n/k  OR  tabulated n,k CSV file.
    QCM fluid properties (density, viscosity) are always available.
    """

    # Optical-mode choices for the ambient medium
    OPTICAL_MODES = ["Preset / scalar n,k", "Tabulated n,k"]

    def __init__(self, parent):
        super().__init__(parent, text="Ambient Medium  (semi-infinite, no thickness)")
        self._tab_path = tk.StringVar()
        self._build()

    def _build(self):
        # -- Optical mode selector -------------------------------------------
        mode_row = ttk.Frame(self)
        ttk.Label(mode_row, text="Optical mode", width=18, anchor="w").pack(side="left")
        self._optical_mode = tk.StringVar(value="Preset / scalar n,k")
        mode_cb = ttk.Combobox(mode_row, textvariable=self._optical_mode,
                               values=self.OPTICAL_MODES, width=20, state="readonly")
        mode_cb.pack(side="left", padx=(4, 0))
        mode_cb.bind("<<ComboboxSelected>>", self._on_mode_change)
        mode_row.pack(anchor="w", **PAD)

        # -- Frame: preset / scalar n,k --------------------------------------
        self._scalar_frame = ttk.Frame(self)

        row1 = ttk.Frame(self._scalar_frame)
        ttk.Label(row1, text="Preset", width=14, anchor="w").pack(side="left")
        self._preset = tk.StringVar(value="air")
        cb = ttk.Combobox(row1, textvariable=self._preset,
                          values=AMBIENT_PRESETS, width=12, state="readonly")
        cb.pack(side="left", padx=(4, 16))
        cb.bind("<<ComboboxSelected>>", self._on_preset)

        ttk.Label(row1, text="n", width=3, anchor="w").pack(side="left")
        self._n = tk.StringVar(value="1.000")
        ttk.Entry(row1, textvariable=self._n, width=8).pack(side="left", padx=(2, 8))

        ttk.Label(row1, text="k", width=3, anchor="w").pack(side="left")
        self._k = tk.StringVar(value="0.000")
        ttk.Entry(row1, textvariable=self._k, width=8).pack(side="left", padx=(2, 0))
        row1.pack(anchor="w", **PAD)
        self._scalar_frame.pack(anchor="w", fill="x")

        # -- Frame: tabulated n,k --------------------------------------------
        self._tab_frame = ttk.Frame(self)
        ttk.Label(self._tab_frame,
                  text="CSV columns required: wavelength_nm, n, k",
                  foreground="gray").pack(anchor="w", padx=6, pady=(2, 0))
        path_row = ttk.Frame(self._tab_frame)
        ttk.Label(path_row, text="File path", width=14, anchor="w").pack(side="left")
        ttk.Entry(path_row, textvariable=self._tab_path, width=30).pack(side="left", padx=(4, 4))
        ttk.Button(path_row, text="Browse…",
                   command=self._browse_nk).pack(side="left")
        path_row.pack(anchor="w", **PAD)
        # _tab_frame hidden by default; shown when mode switches

        # -- Notes -----------------------------------------------------------
        row2 = ttk.Frame(self)
        ttk.Label(row2, text="Notes / name", width=14, anchor="w").pack(side="left")
        self._notes = tk.StringVar()
        ttk.Entry(row2, textvariable=self._notes, width=30).pack(side="left", padx=(4, 0))
        row2.pack(anchor="w", **PAD)

        # -- QCM properties --------------------------------------------------
        qcm_lf = ttk.LabelFrame(self, text="QCM  (fluid properties)")
        qcm_r1 = ttk.Frame(qcm_lf)
        ttk.Label(qcm_r1, text="Density ρ  (kg/m³)", width=22, anchor="w").pack(side="left")
        self._qcm_density = tk.StringVar(value="1.20")
        ttk.Entry(qcm_r1, textvariable=self._qcm_density, width=12).pack(side="left", padx=(4, 0))
        qcm_r1.pack(anchor="w", **PAD)

        qcm_r2 = ttk.Frame(qcm_lf)
        ttk.Label(qcm_r2, text="Viscosity η  (Pa·s)", width=22, anchor="w").pack(side="left")
        self._qcm_viscosity = tk.StringVar(value="1.81e-05")
        ttk.Entry(qcm_r2, textvariable=self._qcm_viscosity, width=12).pack(side="left", padx=(4, 0))
        qcm_r2.pack(anchor="w", **PAD)
        qcm_lf.pack(fill="x", padx=4, pady=(4, 2))

        self._on_preset()       # pre-fill scalar n/k from default preset
        self._on_mode_change()  # show correct sub-frame

    # -- Callbacks -----------------------------------------------------------

    def _on_mode_change(self, _event=None):
        mode = self._optical_mode.get()
        if mode == "Tabulated n,k":
            self._scalar_frame.pack_forget()
            self._tab_frame.pack(anchor="w", fill="x")
        else:
            self._tab_frame.pack_forget()
            self._scalar_frame.pack(anchor="w", fill="x")

    def _browse_nk(self):
        path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv"), ("Text files", "*.txt"), ("All", "*.*")],
            title="Select ambient n,k table file"
        )
        if path:
            self._tab_path.set(path)

    def _on_preset(self, _event=None):
        key = self._preset.get()
        if key in AMBIENT_NK:
            n, k = AMBIENT_NK[key]
            self._n.set(f"{n:.3f}")
            self._k.set(f"{k:.3f}")
        if key in AMBIENT_QCM:
            rho, eta = AMBIENT_QCM[key]
            self._qcm_density  .set(f"{rho:.4g}")
            self._qcm_viscosity.set(f"{eta:.4g}")

    @staticmethod
    def _fon(s):
        try:
            return float(s.strip())
        except ValueError:
            return None

    def get_data(self) -> dict:
        """
        Serialise as layer 0 — same schema as LayerEditor.get_data().
        Role marker: role="ambient".
        Optical: scalar preset n/k is packed into a Cauchy-style params stub
        so downstream code only needs to check optical.model.
        Thickness/roughness are null (semi-infinite medium).
        QCM fluid properties go into viscoelastic.density + a custom viscosity key.
        """
        mode = self._optical_mode.get()
        if mode == "Tabulated n,k":
            optical = {
                "model":  "Tabulated n,k",
                "params": {"file": self._tab_path.get().strip() or None},
            }
        else:
            optical = {
                "model":  "scalar",
                "params": {
                    "preset": self._preset.get() or None,
                    "n":      self._fon(self._n.get()),
                    "k":      self._fon(self._k.get()),
                },
            }
        return {
            "role":          "ambient",
            "index":         0,
            "label":         self._notes.get().strip() or self._preset.get() or "ambient",
            "material_type": "bulk_media",
            "molecular":     {},
            "structural": {
                "thickness": {"value": None, "min": None, "max": None},
                "roughness": {"value": None, "min": None, "max": None},
            },
            "optical":    optical,
            "scattering": {
                "sld_real": {"value": None, "min": None, "max": None},
                "sld_imag": {"value": None, "min": None, "max": None},
            },
            "viscoelastic": {
                "modulus_storage": {"value": None, "min": None, "max": None},
                "modulus_loss":    {"value": None, "min": None, "max": None},
                "viscosity":       {"value": self._fon(self._qcm_viscosity.get()), "min": None, "max": None},
                "density":         {"value": self._fon(self._qcm_density.get()),   "min": None, "max": None},
            },
        }

    def set_data(self, d: dict):
        # Accept both the new unified layer schema and the old flat ambient schema
        optical = d.get("optical", {})
        model   = optical.get("model", "")
        params  = optical.get("params", {})

        if model == "Tabulated n,k":
            self._optical_mode.set("Tabulated n,k")
            self._tab_path.set(params.get("file", "") or "")
        else:
            self._optical_mode.set("Preset / scalar n,k")
            # legacy flat keys fall back gracefully
            preset = params.get("preset") or d.get("preset", "air") or "air"
            n      = params.get("n")      if params.get("n") is not None else d.get("n")
            k      = params.get("k")      if params.get("k") is not None else d.get("k")
            self._preset.set(preset)
            self._n.set("" if n is None else str(n))
            self._k.set("" if k is None else str(k))

        # label → notes field
        self._notes.set(d.get("label", "") or d.get("notes", "") or "")

        # QCM from viscoelastic block (new) or legacy qcm block
        ve  = d.get("viscoelastic", {}) or {}
        qcm = d.get("qcm", {}) or {}
        density   = (ve.get("density",   {}) or {}).get("value") or qcm.get("density")
        viscosity = (ve.get("viscosity", {}) or {}).get("value") or qcm.get("viscosity")
        self._qcm_density  .set("" if density   is None else str(density))
        self._qcm_viscosity.set("" if viscosity is None else str(viscosity))

        self._on_preset()
        self._on_mode_change()



# ---------------------------------------------------------------------------
# Molecular descriptors editor (library passthrough)
# ---------------------------------------------------------------------------

class MolecularDescriptorsEditor(ttk.LabelFrame):
    """
    Passthrough container for molecular descriptor data.
    Fields are defined by the external material database / model tags.
    Populate via library import; the widget displays the stored blob as
    formatted JSON (read-only).
    """

    def __init__(self, parent):
        super().__init__(parent, text="Molecular Descriptors")
        self._data: dict = {}
        self._build()

    def _build(self):
        ttk.Label(self, text="Populated from material library import.",
                  foreground="gray").pack(anchor="w", padx=6, pady=(3, 0))
        txt_frame = ttk.Frame(self)
        self._txt = tk.Text(txt_frame, height=4, wrap="none", state="disabled",
                            font=("Courier", 9))
        vsb = ttk.Scrollbar(txt_frame, orient="vertical", command=self._txt.yview)
        self._txt.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._txt.pack(side="left", fill="both", expand=True)
        txt_frame.pack(fill="x", padx=6, pady=(2, 4))

    def _refresh(self):
        self._txt.configure(state="normal")
        self._txt.delete("1.0", "end")
        if self._data:
            self._txt.insert("1.0", json.dumps(self._data, indent=2))
        else:
            self._txt.insert("1.0", "(no descriptors loaded)")
        self._txt.configure(state="disabled")

    # ── API ──────────────────────────────────────────────────────────────────

    def get_data(self) -> dict:
        return dict(self._data)

    def set_data(self, d: dict):
        self._data = dict(d) if isinstance(d, dict) else {}
        self._refresh()


# Material library picker dialog
# ---------------------------------------------------------------------------

class MaterialPickerDialog(tk.Toplevel):
    """
    Simple dialog that shows a list of material names from a loaded library
    and returns the selected entry dict, or None if cancelled.
    """

    def __init__(self, parent, library: list[dict]):
        super().__init__(parent)
        self.title("Select Material from Library")
        self.resizable(False, False)
        self.result: dict | None = None
        self._library = library

        ttk.Label(self, text="Select a material to apply to this layer:",
                  font=("TkDefaultFont", 10)).pack(padx=12, pady=(10, 4))

        # Filter row
        frow = ttk.Frame(self)
        ttk.Label(frow, text="Filter:", width=6).pack(side="left")
        self._filter_var = tk.StringVar()
        self._filter_var.trace_add("write", self._apply_filter)
        ttk.Entry(frow, textvariable=self._filter_var, width=28).pack(side="left", padx=(4, 0))
        frow.pack(padx=12, pady=(0, 4))

        # Listbox
        lb_frame = ttk.Frame(self)
        self._lb = tk.Listbox(lb_frame, width=50, height=16, activestyle="dotbox",
                              selectmode="single", exportselection=False)
        vsb = ttk.Scrollbar(lb_frame, orient="vertical", command=self._lb.yview)
        self._lb.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._lb.pack(side="left", fill="both")
        lb_frame.pack(padx=12, pady=4)
        self._lb.bind("<Double-Button-1>", lambda _: self._ok())

        # Buttons
        btn_row = ttk.Frame(self)
        ttk.Button(btn_row, text="Apply", command=self._ok,     width=10).pack(side="left",  padx=4)
        ttk.Button(btn_row, text="Cancel",command=self._cancel, width=10).pack(side="right", padx=4)
        btn_row.pack(pady=(4, 10))

        self._populate(library)

        # Block parent until closed
        self.transient(parent)
        self.grab_set()
        parent.wait_window(self)

    def _populate(self, items: list[dict]):
        self._lb.delete(0, "end")
        self._visible = items
        for m in items:
            label = m.get("label") or m.get("name") or "(unnamed)"
            mtype = m.get("material_type", "")
            self._lb.insert("end", f"{label}   [{mtype}]")
        if self._lb.size():
            self._lb.selection_set(0)

    def _apply_filter(self, *_):
        f = self._filter_var.get().lower()
        filtered = [m for m in self._library
                    if f in (m.get("label") or "").lower()
                    or f in (m.get("material_type") or "").lower()]
        self._populate(filtered)

    def _ok(self):
        sel = self._lb.curselection()
        if sel:
            self.result = self._visible[sel[0]]
        self.destroy()

    def _cancel(self):
        self.destroy()


class LayerEditor(ttk.Frame):
    """Editor for one film layer in the slab stack."""

    def __init__(self, parent, index: int, library_cb=None):
        super().__init__(parent, relief="groove", borderwidth=2)
        self.index      = index
        self._library_cb = library_cb
        self._build()

    def _build(self):
        ttk.Label(self, text=f"Layer {self.index}",
                  font=("TkDefaultFont", 10, "bold")).pack(anchor="w", **PAD)
        ttk.Separator(self, orient="horizontal").pack(fill="x", padx=6)

        # ── Identity ─────────────────────────────────────────────────────────
        id_lf = ttk.LabelFrame(self, text="Identity")
        id_top = ttk.Frame(id_lf)
        self.lbl      = LabeledEntry(id_top, "Label", width=22)
        self.mat_type = LabeledCombo(id_top, "Material Type", MATERIAL_TYPES)
        self.lbl     .pack(anchor="w", **PAD)
        self.mat_type.pack(anchor="w", **PAD)
        id_top.pack(fill="x")
        lib_btn = ttk.Button(id_lf, text="Load from Library…",
                             command=self._apply_library, width=18)
        lib_btn.pack(anchor="w", padx=6, pady=(0, 4))
        id_lf.pack(fill="x", padx=6, pady=4)

        # ── Molecular descriptors ─────────────────────────────────────────────
        self.molecular = MolecularDescriptorsEditor(self)
        self.molecular.pack(fill="x", padx=6, pady=4)

        # ── Structural ───────────────────────────────────────────────────────
        st_lf = ttk.LabelFrame(self, text="Structural")
        self.thickness = BoundedParam(st_lf, "Thickness (Å)")
        self.roughness = BoundedParam(st_lf, "Roughness (Å)")
        self.thickness.pack(anchor="w", **PAD)
        self.roughness.pack(anchor="w", **PAD)
        st_lf.pack(fill="x", padx=6, pady=4)

        # ── Optical ──────────────────────────────────────────────────────────
        self.optical = OpticalModelEditor(self)
        self.optical.pack(fill="x", padx=6, pady=4)

        # ── Scattering (XRR) ─────────────────────────────────────────────────
        sc_lf = ttk.LabelFrame(self, text="Scattering  (XRR)")
        self.sld_real = BoundedParam(sc_lf, "SLD real  (×10⁻⁶ Å⁻²)")
        self.sld_imag = BoundedParam(sc_lf, "SLD imag  (×10⁻⁶ Å⁻²)")
        self.sld_real.pack(anchor="w", **PAD)
        self.sld_imag.pack(anchor="w", **PAD)
        sc_lf.pack(fill="x", padx=6, pady=4)

        # ── Viscoelastic (QCM) ───────────────────────────────────────────────
        ve_lf = ttk.LabelFrame(self, text="Viscoelastic  (QCM)")
        self.G_prime   = BoundedParam(ve_lf, "G'  storage  (Pa)")
        self.G_dprime  = BoundedParam(ve_lf, "G''  loss  (Pa)")
        self.viscosity = BoundedParam(ve_lf, "Viscosity η  (Pa·s)")
        self.density   = BoundedParam(ve_lf, "Density ρ  (kg/m³)")
        for w in (self.G_prime, self.G_dprime, self.viscosity, self.density):
            w.pack(anchor="w", **PAD)
        ve_lf.pack(fill="x", padx=6, pady=4)

    # ── Library callback ─────────────────────────────────────────────────────

    def _apply_library(self):
        if self._library_cb:
            self._library_cb(self)
        else:
            messagebox.showinfo("Library", "No material library loaded.\n"
                                "Use the 'Load Library' button in the Layers toolbar.")

    # ── Serialise ────────────────────────────────────────────────────────────

    def get_data(self) -> dict:
        return {
            "index":         self.index,
            "label":         self.lbl.get() or f"layer_{self.index}",
            "material_type": self.mat_type.get() or None,
            "molecular":     self.molecular.get_data(),
            "structural": {
                "thickness": self.thickness.get(),
                "roughness": self.roughness.get(),
            },
            "optical":    self.optical.get_data(),
            "scattering": {
                "sld_real": self.sld_real.get(),
                "sld_imag": self.sld_imag.get(),
            },
            "viscoelastic": {
                "modulus_storage": self.G_prime  .get(),
                "modulus_loss":    self.G_dprime .get(),
                "viscosity":       self.viscosity.get(),
                "density":         self.density  .get(),
            },
        }

    def set_data(self, d: dict):
        self.lbl     .set(d.get("label",         ""))
        self.mat_type.set(d.get("material_type", ""))
        self.molecular.set_data(d.get("molecular", {}))

        st = d.get("structural", {})
        self.thickness.set(st.get("thickness", {}))
        self.roughness.set(st.get("roughness",  {}))

        self.optical.set_data(d.get("optical", {}))

        sc = d.get("scattering", {})
        self.sld_real.set(sc.get("sld_real", {}))
        self.sld_imag.set(sc.get("sld_imag", {}))

        ve = d.get("viscoelastic", {})
        self.G_prime  .set(ve.get("modulus_storage", {}))
        self.G_dprime .set(ve.get("modulus_loss",    {}))
        self.viscosity.set(ve.get("viscosity",        {}))
        self.density  .set(ve.get("density",          {}))


# ---------------------------------------------------------------------------
# Scrollable frame helper
# ---------------------------------------------------------------------------
 
# ---------------------------------------------------------------------------
# Substrate editor
# ---------------------------------------------------------------------------

class SubstrateEditor(ttk.LabelFrame):
    """
    Semi-infinite substrate at the bottom of the film stack.
    - All substrates: optical dispersion + scattering SLD (same as layers).
    - All substrates: molecular descriptors passthrough (populated from library).
    - qcm_sensor only: density + acoustic impedance Z.
    - Optional library_cb: callable that receives this editor instance.
    """

    def __init__(self, parent, library_cb=None):
        super().__init__(parent, text="Substrate  (semi-infinite)")
        self._library_cb = library_cb
        self._qcm_frame  = None
        self._build()

    def _build(self):
        # ── Identity / header row ────────────────────────────────────────────
        hdr = ttk.Frame(self)
        name_row = ttk.Frame(hdr)
        ttk.Label(name_row, text="Substrate", width=16, anchor="w").pack(side="left")
        self._name = tk.StringVar(value="silicon")
        self._name_cb = ttk.Combobox(name_row, textvariable=self._name,
                                     values=SUBSTRATES, width=16, state="readonly")
        self._name_cb.pack(side="left", padx=(4, 0))
        self._name_cb.bind("<<ComboboxSelected>>", self._on_name_change)
        name_row.pack(anchor="w", **PAD)

        notes_row = ttk.Frame(hdr)
        ttk.Label(notes_row, text="Notes / custom name", width=22, anchor="w").pack(side="left")
        self._notes = tk.StringVar()
        ttk.Entry(notes_row, textvariable=self._notes, width=28).pack(side="left", padx=(4, 0))
        if self._library_cb:
            ttk.Button(notes_row, text="Load from Library…",
                       command=self._apply_library, width=18).pack(side="left", padx=(8, 0))
        notes_row.pack(anchor="w", **PAD)
        hdr.pack(fill="x")

        # ── Optical dispersion ───────────────────────────────────────────────
        self.optical = OpticalModelEditor(self)
        self.optical.pack(fill="x", padx=4, pady=(4, 2))

        # ── Scattering (SLD) — relevant for XRR substrate ────────────────────
        scat = ttk.LabelFrame(self, text="Scattering  (XRR substrate SLD)")
        self.sld_real = BoundedParam(scat, "SLD real  (Å⁻²)", label_width=20)
        self.sld_imag = BoundedParam(scat, "SLD imag  (Å⁻²)", label_width=20)
        self.sld_real.pack(anchor="w", **PAD)
        self.sld_imag.pack(anchor="w", **PAD)
        scat.pack(fill="x", padx=4, pady=(4, 2))

        # ── Molecular descriptors (passthrough blob) ─────────────────────────
        self.molecular = MolecularDescriptorsEditor(self)
        self.molecular.pack(fill="x", padx=4, pady=(4, 2))

        # ── QCM frame — only visible for qcm_sensor ──────────────────────────
        self._qcm_frame = ttk.LabelFrame(self, text="QCM  (substrate constants)")

        qcm_r1 = ttk.Frame(self._qcm_frame)
        ttk.Label(qcm_r1, text="Density ρ  (kg/m³)", width=26, anchor="w").pack(side="left")
        self._qcm_density = tk.StringVar()
        ttk.Entry(qcm_r1, textvariable=self._qcm_density, width=12).pack(side="left", padx=(4, 0))
        qcm_r1.pack(anchor="w", **PAD)

        qcm_r2 = ttk.Frame(self._qcm_frame)
        ttk.Label(qcm_r2, text="Impedance Z  (kg/m²/s)", width=26, anchor="w").pack(side="left")
        self._qcm_impedance = tk.StringVar()
        ttk.Entry(qcm_r2, textvariable=self._qcm_impedance, width=12).pack(side="left", padx=(4, 0))
        qcm_r2.pack(anchor="w", **PAD)

        self._on_name_change()  # set initial visibility

    def _apply_library(self):
        if self._library_cb:
            self._library_cb(self)

    def _on_name_change(self, _event=None):
        name = self._name.get()
        if name == "qcm_sensor":
            props = SUBSTRATE_QCM["qcm_sensor"]
            if not self._qcm_density.get():
                self._qcm_density  .set(str(props["density"]))
            if not self._qcm_impedance.get():
                self._qcm_impedance.set(str(props["impedance"]))
            self._qcm_frame.pack(fill="x", padx=4, pady=(4, 2))
        else:
            self._qcm_frame.pack_forget()

    @staticmethod
    def _fon(s):
        try:
            return float(str(s).strip())
        except ValueError:
            return None

    def get_data(self) -> dict:
        """
        Serialise as the last layer — same schema as LayerEditor.get_data().
        Role marker: role="substrate".
        index=-1 (sentinel for semi-infinite bottom medium).
        QCM substrate constants (density, impedance) go into a dedicated
        "qcm_substrate" key that has no equivalent in film layers.
        Thickness/roughness are null (semi-infinite medium).
        """
        name = self._name.get()
        qcm_sub = None
        if name == "qcm_sensor":
            qcm_sub = {
                "density":   self._fon(self._qcm_density.get()),
                "impedance": self._fon(self._qcm_impedance.get()),
            }
        return {
            "role":          "substrate",
            "index":         -1,
            "label":         name or "substrate",
            "material_type": "bulk_media",
            "molecular":     self.molecular.get_data(),
            "structural": {
                "thickness": {"value": None, "min": None, "max": None},
                "roughness": {"value": None, "min": None, "max": None},
            },
            "optical":    self.optical.get_data(),
            "scattering": {
                "sld_real": self.sld_real.get(),
                "sld_imag": self.sld_imag.get(),
            },
            "viscoelastic": {
                "modulus_storage": {"value": None, "min": None, "max": None},
                "modulus_loss":    {"value": None, "min": None, "max": None},
                "viscosity":       {"value": None, "min": None, "max": None},
                "density":         {"value": None, "min": None, "max": None},
            },
            "qcm_substrate": qcm_sub,
            "notes":         self._notes.get().strip() or None,
        }

    def set_data(self, d: dict):
        # Accept both the new unified layer schema and old substrate-only schema
        name = d.get("label") or d.get("name", "") or ""
        self._name .set(name)
        self._notes.set(d.get("notes", "") or "")
        self.optical.set_data(d.get("optical", {}))
        sc = d.get("scattering", {})
        if sc.get("sld_real"):
            self.sld_real.set(sc["sld_real"])
        if sc.get("sld_imag"):
            self.sld_imag.set(sc["sld_imag"])
        self.molecular.set_data(d.get("molecular", {}) or d.get("molecular_descriptors", {}))
        # QCM substrate constants — new key preferred, old "qcm" block as fallback
        qcm = d.get("qcm_substrate") or d.get("qcm") or {}
        if qcm.get("density"):
            self._qcm_density  .set(str(qcm["density"]))
        if qcm.get("impedance"):
            self._qcm_impedance.set(str(qcm["impedance"]))
        self._on_name_change()


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self._canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)
 
        self.inner = ttk.Frame(self._canvas)
        self._win  = self._canvas.create_window((0, 0), window=self.inner, anchor="nw")
 
        self.inner.bind("<Configure>",
                        lambda e: self._canvas.configure(
                            scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>",
                          lambda e: self._canvas.itemconfig(self._win, width=e.width))
        self._canvas.bind_all("<MouseWheel>",
                              lambda e: self._canvas.yview_scroll(
                                  int(-1 * (e.delta / 120)), "units"))
 
 
# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
 
class SlabModelBuilder(tk.Tk):
 
    def __init__(self):
        super().__init__()
        self.title("Slab Model Builder")
        self.geometry("800x860")
        self.resizable(True, True)

        self._layer_editors: list[LayerEditor] = []
        self._build_ui()

        # Ensure ALL windows close when the user hits the OS close button.
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self):
        """Close all windows cleanly.

        Python 3.14 registers StringVars as widget children, making the
        recursive Toplevel.destroy() path raise 'unhashable type: StringVar'.
        Calling quit() stops the mainloop first; destroy() then tears down the
        Tcl interpreter in one shot without walking the child dict recursively.
        """
        self.quit()
        self.destroy()
 
    # ── UI skeleton ──────────────────────────────────────────────────────────
 
    def _build_ui(self):
        nb = ttk.Notebook(self)
 
        tab_sample = ttk.Frame(nb)
        self._build_sample_tab(tab_sample)
        nb.add(tab_sample, text="  Sample  ")
 
        tab_layers = ttk.Frame(nb)
        self._build_layers_tab(tab_layers)
        nb.add(tab_layers, text="  Layers  ")
 
        nb.pack(fill="both", expand=True, padx=8, pady=8)
 
        bar = ttk.Frame(self)
        ttk.Button(bar, text="Load JSON",    command=self._load_json, width=14).pack(side="left",  padx=4)
        ttk.Button(bar, text="Preview JSON", command=self._preview,   width=14).pack(side="left",  padx=4)
        ttk.Button(bar, text="Save JSON",    command=self._save_json, width=14).pack(side="right", padx=4)
        bar.pack(fill="x", padx=8, pady=(0, 8))
 
    # ── Sample tab ───────────────────────────────────────────────────────────
 
    def _build_sample_tab(self, parent):
        sf    = ScrollableFrame(parent)
        sf.pack(fill="both", expand=True)
        inner = sf.inner
 
        # Sample identity
        si_lf = ttk.LabelFrame(inner, text="Sample Identity")
        self.w_sample_id = LabeledEntry(si_lf, "Sample ID")
        self.w_date      = LabeledEntry(si_lf, "Date (YYYYMMDD)")
        self.w_version   = LabeledEntry(si_lf, "Version",  width=6)
        self.w_user      = LabeledEntry(si_lf, "User")
        self.w_proposal  = LabeledEntry(si_lf, "Proposal")
        self.w_date   .set(datetime.now().strftime("%Y%m%d"))
        self.w_version.set("1")
        for w in (self.w_sample_id, self.w_date, self.w_version,
                  self.w_user, self.w_proposal):
            w.pack(anchor="w", **PAD)
        si_lf.pack(fill="x", padx=8, pady=6)
 
        # Material system
        mat_lf = ttk.LabelFrame(inner, text="Material System")
        self.w_morphology     = LabeledEntry(mat_lf, "Morphology")
        self.w_blend_ratio    = LabeledEntry(mat_lf, "Blend Ratio")
        self.w_solvent        = LabeledEntry(mat_lf, "Casting Solvent")
        self.w_dep_method     = LabeledEntry(mat_lf, "Deposition Method")
        self.w_dep_conditions = LabeledEntry(mat_lf, "Deposition Conditions", width=30)
        self.w_anneal         = LabeledEntry(mat_lf, "Annealing Conditions",  width=30)
        for w in (self.w_morphology, self.w_blend_ratio, self.w_solvent,
                  self.w_dep_method, self.w_dep_conditions, self.w_anneal):
            w.pack(anchor="w", **PAD)
        mat_lf.pack(fill="x", padx=8, pady=6)
 
    # ── Layers tab ───────────────────────────────────────────────────────────
 
    def _build_layers_tab(self, parent):
        # Material library state
        self._material_library: list[dict] = []
        self._library_name_var = tk.StringVar(value="No library loaded")

        toolbar = ttk.Frame(parent)
        ttk.Button(toolbar, text="+ Add Layer",    command=self._add_layer,           width=14).pack(side="left", padx=4)
        ttk.Button(toolbar, text="− Remove Last",  command=self._remove_layer,        width=14).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Load Library…",  command=self._load_material_library, width=14).pack(side="left", padx=4)
        ttk.Label(toolbar, textvariable=self._library_name_var,
                  foreground="gray").pack(side="left", padx=8)
        toolbar.pack(fill="x", padx=8, pady=6)
 
        ttk.Separator(parent, orient="horizontal").pack(fill="x", padx=8)
 
        self._layer_scroll     = ScrollableFrame(parent)
        self._layer_scroll.pack(fill="both", expand=True, padx=8, pady=4)
        self._layer_container  = self._layer_scroll.inner
 
        # Ambient editor — fixed at top
        self.ambient = AmbientEditor(self._layer_container)
        self.ambient.pack(fill="x", pady=(4, 8))
 
        ttk.Separator(self._layer_container, orient="horizontal").pack(fill="x", padx=4, pady=2)
 
        # Substrate editor — always last in stack
        ttk.Separator(self._layer_container, orient="horizontal").pack(fill="x", padx=4, pady=2)
        self.substrate = SubstrateEditor(self._layer_container, library_cb=self._apply_library_to_substrate)
        self.substrate.pack(fill="x", pady=(4, 8))

    def _add_layer(self):
        idx    = len(self._layer_editors)
        editor = LayerEditor(self._layer_container, idx,
                             library_cb=self._apply_library_to_layer)
        self.substrate.pack_forget()
        editor.pack(fill="x", pady=4)
        self.substrate.pack(fill="x", pady=(4, 8))
        self._layer_editors.append(editor)

    def _remove_layer(self):
        if self._layer_editors:
            self._layer_editors.pop().destroy()
 
    # ── Data collection ──────────────────────────────────────────────────────
 
    # ── Material library ─────────────────────────────────────────────────────

    def _load_material_library(self):
        path = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Load Material Library",
        )
        if not path:
            return
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        # Accept both {"materials": [...]} and a bare list
        if isinstance(raw, list):
            self._material_library = raw
            name = os.path.basename(path)
        elif isinstance(raw, dict) and "materials" in raw:
            self._material_library = raw["materials"]
            name = raw.get("library_name") or os.path.basename(path)
        else:
            messagebox.showerror("Library", "Unrecognised library format.\n"
                                 'Expected a JSON list or {"materials": [...]}.')
            return
        self._library_name_var.set(f"{name}  ({len(self._material_library)} materials)")
        messagebox.showinfo("Library", f"Loaded {len(self._material_library)} material(s).")

    def _apply_library_to_layer(self, layer_editor: "LayerEditor"):
        if not self._material_library:
            messagebox.showinfo("Library", "No library loaded.\n"
                                "Use the \'Load Library\u2026\' button first.")
            return
        dlg = MaterialPickerDialog(self, self._material_library)
        if dlg.result is None:
            return
        m = dlg.result
        layer_editor.lbl     .set(m.get("label",         "") or "")
        layer_editor.mat_type.set(m.get("material_type", "") or "")
        # molecular descriptors — passthrough blob
        layer_editor.molecular.set_data(m.get("molecular_descriptors", {}))
        if m.get("optical"):
            layer_editor.optical.set_data(m["optical"])
        st = m.get("structural", {})
        if st.get("thickness"):
            layer_editor.thickness.set(st["thickness"])
        if st.get("roughness"):
            layer_editor.roughness.set(st["roughness"])
        sc = m.get("scattering", {})
        if sc.get("sld_real"):
            layer_editor.sld_real.set(sc["sld_real"])
        if sc.get("sld_imag"):
            layer_editor.sld_imag.set(sc["sld_imag"])
        ve = m.get("viscoelastic", {})
        if ve.get("modulus_storage"):
            layer_editor.G_prime  .set(ve["modulus_storage"])
        if ve.get("modulus_loss"):
            layer_editor.G_dprime .set(ve["modulus_loss"])
        if ve.get("viscosity"):
            layer_editor.viscosity.set(ve["viscosity"])
        if ve.get("density"):
            layer_editor.density  .set(ve["density"])

    def _apply_library_to_substrate(self, substrate_editor: "SubstrateEditor"):
        if not self._material_library:
            messagebox.showinfo("Library", "No library loaded.\n"
                                "Use the \'Load Library\u2026\' button first.")
            return
        dlg = MaterialPickerDialog(self, self._material_library)
        if dlg.result is None:
            return
        m = dlg.result
        # Prefer a 'name' key; fall back to 'label' (some libraries share schema)
        name = m.get("name") or m.get("label", "")
        if name in SUBSTRATES:
            substrate_editor._name.set(name)
        substrate_editor._notes.set(m.get("notes", "") or "")
        if m.get("optical"):
            substrate_editor.optical.set_data(m["optical"])
        sc = m.get("scattering", {})
        if sc.get("sld_real"):
            substrate_editor.sld_real.set(sc["sld_real"])
        if sc.get("sld_imag"):
            substrate_editor.sld_imag.set(sc["sld_imag"])
        # molecular descriptors — passthrough blob
        substrate_editor.molecular.set_data(m.get("molecular_descriptors", {}))
        substrate_editor._on_name_change()

    def _collect(self) -> dict:
        sid     = self.w_sample_id.get()
        version = self.w_version.get() or "1"
        date    = self.w_date.get()
        stack_id = (f"{date}_{sid}_slab_v{version}" if sid
                    else f"unnamed_slab_v{version}")
 
        return {
            "stack_id":   stack_id,
            "sample_id":  sid or None,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "version":    int(version) if version.isdigit() else 1,
            "provenance": {
                "user":         self.w_user.get() or None,
                "proposal_id":       self.w_proposal .get() or None,
            },
            "material": {
                "morphology":            self.w_morphology    .get() or None,
                "blend_ratio":           self.w_blend_ratio   .get() or None,
                "casting_solvent":       self.w_solvent       .get() or None,
                "deposition_method":     self.w_dep_method    .get() or None,
                "deposition_conditions": self.w_dep_conditions.get() or None,
                "annealing_conditions":  self.w_anneal        .get() or None,
            },
            # Full stack as a uniform list: ambient(0) → layers(1..N) → substrate(-1).
            # ambient and substrate share the same schema as film layers (role field
            # distinguishes them). n_layers counts only the film layers (index 1..N).
            "n_layers":  len(self._layer_editors),
            "stack": (
                [self.ambient.get_data()]
                + [ed.get_data() for ed in self._layer_editors]
                + [self.substrate.get_data()]
            ),
        }
 
    def _validate(self, data: dict) -> list[str]:
        errors = []
        if not data["sample_id"]:
            errors.append("Sample ID is required.")
        if not re.fullmatch(r"\d{8}", self.w_date.get()):
            errors.append("Date must be in YYYYMMDD format.")
        stack = data.get("stack", [])
        roles = {e.get("role") for e in stack}
        if "ambient" not in roles:
            errors.append("Ambient medium is missing from the stack.")
        if "substrate" not in roles:
            errors.append("Substrate is missing from the stack.")
        return errors
 
    # ── Actions ──────────────────────────────────────────────────────────────
 
    def _preview(self):
        data = self._collect()
        win  = tk.Toplevel(self)
        win.title("JSON Preview")
        win.geometry("700x580")
        txt = tk.Text(win, wrap="none", font=("Courier", 10))
        txt.insert("1.0", json.dumps(data, indent=2))
        txt.configure(state="disabled")
        vsb = ttk.Scrollbar(win, orient="vertical",   command=txt.yview)
        hsb = ttk.Scrollbar(win, orient="horizontal", command=txt.xview)
        txt.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        hsb.pack(side="bottom", fill="x")
        vsb.pack(side="right",  fill="y")
        txt.pack(fill="both", expand=True)
 
    def _save_json(self):
        data   = self._collect()
        errors = self._validate(data)
        if errors:
            messagebox.showerror("Validation", "\n".join(errors))
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            initialfile=f"{data['stack_id']}.json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Save Slab Model",
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        messagebox.showinfo("Saved", f"Saved: {os.path.basename(path)}")
 
    def _load_json(self):
        path = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            title="Load Slab Model",
        )
        if not path:
            return
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self._populate(data)
 
    def _populate(self, data: dict):
        self.w_sample_id.set(data.get("sample_id", ""))
        self.w_version  .set(data.get("version",   1))
        date_str = data.get("stack_id", "")[:8]
        self.w_date.set(date_str if re.fullmatch(r"\d{8}", date_str) else "")
 
        prov = data.get("provenance", {})
        self.w_user.set(prov.get("user",         ""))
        self.w_proposal .set(prov.get("proposal_id",       ""))
 
        mat = data.get("material", {})
        self.w_morphology    .set(mat.get("morphology",            ""))
        self.w_blend_ratio   .set(mat.get("blend_ratio",           ""))
        self.w_solvent       .set(mat.get("casting_solvent",       ""))
        self.w_dep_method    .set(mat.get("deposition_method",     ""))
        self.w_dep_conditions.set(mat.get("deposition_conditions", ""))
        self.w_anneal        .set(mat.get("annealing_conditions",  ""))
 
        # Support both the new unified "stack" list and old separate keys
        stack = data.get("stack")
        if stack:
            for entry in stack:
                role = entry.get("role")
                if role == "ambient":
                    self.ambient.set_data(entry)
                elif role == "substrate":
                    self.substrate.set_data(entry)
        else:
            self.ambient  .set_data(data.get("ambient",   {}))
            self.substrate.set_data(data.get("substrate", {}))

        film_layers = []
        if stack:
            film_layers = [e for e in stack if e.get("role") not in ("ambient", "substrate")]
        else:
            film_layers = data.get("layers", [])

        for ed in self._layer_editors:
            ed.destroy()
        self._layer_editors.clear()
        for layer_data in film_layers:
            self._add_layer()
            self._layer_editors[-1].set_data(layer_data)
 
 
# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
 
if __name__ == "__main__":
    app = SlabModelBuilder()
    app.mainloop()