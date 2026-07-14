"""
session_store.py
=================
In-memory per-session state for the SpectroFit web app.

Each session holds:
  - stack: the current slab model (list of layer dicts)
  - raw_stack: the stack as originally uploaded (for "reset")
  - exp_data: {technique: parsed-experimental-data} ready for physics.py
  - exp_data_meta: {technique: {filename, n_points, ...}} for display
  - params: list of physics.ParamSpec (vary flags + bounds live here)
  - tech_settings: {technique: {...settings...}}
  - tech_active: {technique: bool}  (which techniques are "on" for plotting/fitting)
  - fit_log: list of log lines from the most recent fit
  - fit_running: bool

State is intentionally kept server-side and simple (process memory, keyed
by a session id stored in a cookie) since this is a small-team scientific
tool, not a multi-tenant SaaS product. For a production multi-worker
deployment this would move to redis/a database.
"""

import threading
import time
import uuid

_LOCK = threading.Lock()
_SESSIONS = {}
_SESSION_TTL_SEC = 8 * 3600  # 8 hours


class SessionState:
    def __init__(self):
        self.stack = None
        self.raw_stack = None
        self.model_meta = {}
        self.exp_data = {}          # technique -> physics-ready tuple/dict
        self.exp_data_meta = {}     # technique -> display info
        self.params = []            # list[physics.ParamSpec]
        self.tech_settings = {
            "SE": {
                "aoi": 70.0,
                "wl_min": 200.0, "wl_max": 1000.0, "n_pts": 300,
                "show_psi": True, "show_delta": True,
                "fit_wl_min": 200.0, "fit_wl_max": 1000.0,
            },
            "SPR": {
                "wavelength_nm": 632.8,
                "polarization": 1.0,       # 0 = TE (s-pol), 1 = TM (p-pol); SPR requires TM
                "aoi_min": 35.0, "aoi_max": 65.0, "n_pts": 400,
                "scale": 1.0,              # relative-intensity normalization: R_model = scale*R + offset
                "offset": 0.0,
                "resolution_deg": 0.05,    # angular resolution / beam divergence, Gaussian sigma
                "include_oil": False,      # True: insert a tunable coupling oil layer between prism and substrate
                "fit_aoi_min": 35.0, "fit_aoi_max": 65.0,
            },
            "QCM": {
                "f_fund": 5.0e6, "C0": 56.8e-12, "R1_base": 6.9,
                "span": 0.02,
                "show_G": True, "show_B": True,
                "overtones": [1, 3, 5, 7, 9, 11, 13, 15, 17],
                "fit_df_min": -5.0, "fit_df_max": 5.0,
            },
            "XRR": {
                "energy_keV": 8.04, "wavelength_A": 1.5406,
                "q_min": 0.01, "q_max": 0.60, "n_pts": 400,
                "log_scale": True,
                "sample_length": 10.0, "beam_height": 0.05,
                "use_material_sld": True, "scale": 1.0,
                "fit_q_min": 0.01, "fit_q_max": 0.60,
            },
            "NR": {
                "wavelength_A": 4.75,
                "q_min": 0.005, "q_max": 0.3, "n_pts": 400,
                "log_scale": True,
                "sample_length": 50.0, "beam_height": 0.05,
                "use_material_sld": True, "scale": 1.0,
                "fit_q_min": 0.005, "fit_q_max": 0.25,
            },
        }
        self.tech_active = {"SE": False, "SPR": False, "QCM": False, "XRR": False, "NR": False}
        self.tech_weights = {"SE": 1.0, "SPR": 1.0, "QCM": 1.0, "XRR": 1.0, "NR": 1.0}
        self.fit_log = []
        self.fit_running = False
        self.fit_thread = None
        self.fit_stop_flag = False
        self.last_touch = time.time()
        self.lock = threading.Lock()  # per-session lock for fit thread safety

    def touch(self):
        self.last_touch = time.time()


def _gc():
    cutoff = time.time() - _SESSION_TTL_SEC
    dead = [k for k, v in _SESSIONS.items() if v.last_touch < cutoff]
    for k in dead:
        del _SESSIONS[k]


def new_session_id() -> str:
    return uuid.uuid4().hex


def get_session(session_id: str) -> SessionState:
    with _LOCK:
        _gc()
        if session_id not in _SESSIONS:
            _SESSIONS[session_id] = SessionState()
        sess = _SESSIONS[session_id]
        sess.touch()
        return sess