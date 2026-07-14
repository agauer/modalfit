/* ============================================================================
   ModalFit frontend
   No framework -- plain JS + small hand-rolled SVG plotting helpers, since
   the app's data shapes (Q-R curves, psi/delta, QCM admittance) are simple
   enough that a charting library would add more weight than value here.
   ============================================================================ */

const TECH_COLORS = { SE: '#00865C', SPR: '#1e90ff', QCM: '#c02626', XRR: '#d17014', NR: '#7B4FA0' };
const TECH_NAMES  = { SE: 'Spectroscopic Ellipsometry', SPR: 'Surface Plasmon Resonance',
                       QCM: 'Quartz Crystal Microbalance', XRR: 'X-ray Reflectometry', NR: 'Neutron Reflectometry' };
const TECHNIQUES = ['SE', 'SPR', 'QCM', 'XRR', 'NR'];

const state = {
  modelLoaded: false,
  modelMeta: {},
  stack: [],
  params: [],
  techActive: { SE: false, SPR: false, QCM: false, XRR: false, NR: false },
  techSettings: {},
  techWeights: { SE: 1, SPR: 1, QCM: 1, XRR: 1, NR: 1 },
  expDataMeta: {},
  algorithms: [],
  lastResults: {},
  fitPolling: null,
  fitLogLen: 0,
  settingsOpen: { SE: false, SPR: false, QCM: false, XRR: false, NR: false },
  lastDatafedSampleId: '',
};

// ───────────────────────────── API helpers ─────────────────────────────

async function api(path, opts = {}) {
  const res = await fetch(path, {
    method: opts.method || 'GET',
    headers: opts.body instanceof FormData ? {} : { 'Content-Type': 'application/json' },
    body: opts.body instanceof FormData ? opts.body : (opts.body ? JSON.stringify(opts.body) : undefined),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function toast(msg, kind = 'ok') {
  const stack = document.getElementById('toast-stack');
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 5000);
}

// ───────────────────────────── Model loading ─────────────────────────────

async function loadModelState() {
  const data = await api('/api/model/state');
  if (!data || !data.loaded) {
    state.modelLoaded = false;
    renderAll();
    return;
  }
  applyModelPayload(data);
}

function applyModelPayload(data) {
  state.modelLoaded = true;
  state.modelMeta = data.model_meta || {};
  state.stack = data.stack || [];
  state.params = data.params || [];
  if (data.tech_active) state.techActive = data.tech_active;
  if (data.tech_settings) state.techSettings = data.tech_settings;
  if (data.tech_weights) state.techWeights = data.tech_weights;
  if (data.exp_data_meta) state.expDataMeta = data.exp_data_meta;
  if (data.algorithms) state.algorithms = data.algorithms;
  renderAll();
}

document.getElementById('btn-load-model').addEventListener('click', () => {
  document.getElementById('file-model').click();
});

document.getElementById('file-model').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  try {
    const data = await api('/api/model/upload', { method: 'POST', body: fd });
    applyModelPayload(data);
    toast(`Loaded model: ${data.model_meta.stack_id || file.name}`);
    await runPredictForActive();
  } catch (err) {
    toast(err.message, 'error');
  }
  e.target.value = '';
});

document.getElementById('btn-reset-model').addEventListener('click', async () => {
  try {
    const data = await api('/api/model/reset', { method: 'POST' });
    state.stack = data.stack;
    state.params = data.params;
    toast('Model reset to originally loaded values.');
    renderAll();
    await runPredictForActive();
  } catch (err) {
    toast(err.message, 'error');
  }
});

document.getElementById('btn-export-model').addEventListener('click', () => {
  window.location.href = '/api/model/export';
});

// ── Save Model dialog ────────────────────────────────────────────────────────
document.getElementById('btn-save-model').addEventListener('click', () => {
  // Pre-fill sample ID from the last DataFed fetch if available
  const saved = state.lastDatafedSampleId || state.modelMeta?.sample_id || '';
  document.getElementById('save-datafed-sample-id').value = saved;
  document.getElementById('save-log').hidden = true;
  document.getElementById('save-log').textContent = '';
  showModal('modal-save-model');
});

document.getElementById('btn-save-local').addEventListener('click', async () => {
  try {
    const data = await api('/api/model/export?fmt=json');
    // Trigger a browser file-save dialog via a temporary <a> download link
    const blob = new Blob([data.json], { type: 'application/json' });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href = url;
    a.download = data.filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast('Model saved locally.');
    hideModal('modal-save-model');
  } catch (err) {
    toast(err.message, 'error');
  }
});

document.getElementById('btn-save-datafed').addEventListener('click', async () => {
  const sid = document.getElementById('save-datafed-sample-id').value.trim();
  if (!sid) { toast('Enter a Sample ID first.', 'error'); return; }
  const btn = document.getElementById('btn-save-datafed');
  const logEl = document.getElementById('save-log');
  btn.disabled = true;
  btn.textContent = 'Pushing\u2026';
  logEl.hidden = false;
  logEl.textContent = '';
  try {
    const data = await api('/api/datafed/push_model', {
      method: 'POST', body: { sample_id: sid },
    });
    logEl.textContent = (data.log || []).join('\n');
    toast(`Model pushed to DataFed: ${data.new_id}`);
    state.lastDatafedSampleId = sid;
    hideModal('modal-save-model');
  } catch (err) {
    logEl.textContent = err.message;
    toast(err.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = '\u2191 Push to DataFed';
  }
});

async function refreshAlgorithms() {
  const data = await api('/api/model/state');
  state.algorithms = data.algorithms || [];
  renderAlgorithmSelect();
}

// ── Model Builder popup ───────────────────────────────────────────────────────
document.getElementById('btn-open-builder').addEventListener('click', () => {
  document.getElementById('modal-builder').hidden = false;
  // If a model is already loaded, send it to the builder so the user can
  // continue editing from the current state rather than starting blank.
  if (state.modelLoaded && state.stack?.length) {
    const frame = document.getElementById('builder-frame');
    const payload = {
      stack_id:   state.modelMeta?.stack_id,
      sample_id:  state.modelMeta?.sample_id,
      version:    state.modelMeta?.version || 1,
      n_layers:   state.stack.filter(l => !['ambient','substrate'].includes(l.role)).length,
      stack:      state.stack,
    };
    // The iframe may not be ready yet if this is the first open; retry via load event
    const send = () => frame.contentWindow?.postMessage({ type:'LOAD_MODEL_INTO_BUILDER', payload }, '*');
    if (frame.contentDocument?.readyState === 'complete') { send(); }
    else { frame.addEventListener('load', send, { once: true }); }
  }
});

document.getElementById('btn-builder-close').addEventListener('click', () => {
  document.getElementById('modal-builder').hidden = true;
});

// Receive model JSON built in the iframe and load it into the session
window.addEventListener('message', async (e) => {
  if (e.data?.type !== 'SLAB_MODEL_BUILT') return;
  const modelJson = e.data.payload;
  document.getElementById('modal-builder').hidden = true;
  try {
    // POST the built JSON to the server as if the user uploaded it
    const blob = new Blob([JSON.stringify(modelJson)], { type: 'application/json' });
    const fd   = new FormData();
    fd.append('file', blob, `${modelJson.stack_id || 'model'}.json`);
    const data = await api('/api/model/upload', { method:'POST', body: fd });
    applyModelPayload(data);
    toast(`Model built: ${data.model_meta?.stack_id || 'model'}`);
    await runPredictForActive();
  } catch (err) {
    toast('Failed to load built model: ' + err.message, 'error');
  }
});

// ───────────────────────────── Technique list ─────────────────────────────

function renderTechniqueList() {
  const root = document.getElementById('technique-list');
  root.innerHTML = '';
  TECHNIQUES.forEach(tech => {
    const active = !!state.techActive[tech];
    const meta = state.expDataMeta[tech];
    const card = document.createElement('div');
    card.className = 'technique-card';
    card.style.setProperty('--tech-color', TECH_COLORS[tech]);

    const head = document.createElement('div');
    head.className = 'technique-card-head';
    const name = document.createElement('span');
    name.className = 'technique-name';
    name.textContent = tech;
    const toggle = document.createElement('div');
    toggle.className = 'technique-toggle' + (active ? ' on' : '');
    toggle.style.setProperty('--tech-color', TECH_COLORS[tech]);
    toggle.innerHTML = '<div class="knob"></div>';
    toggle.title = active ? 'Disable this technique' : 'Enable this technique';
    toggle.addEventListener('click', () => onToggleTechnique(tech, !active));
    head.appendChild(name);
    head.appendChild(toggle);
    card.appendChild(head);

    const metaLine = document.createElement('div');
    metaLine.className = 'technique-meta';
    metaLine.textContent = meta ? describeMeta(tech, meta) : 'No data loaded';
    card.appendChild(metaLine);

    const actions = document.createElement('div');
    actions.className = 'technique-actions';
    const btnData = document.createElement('button');
    btnData.className = 'btn btn-mini';
    btnData.textContent = meta ? 'Replace data' : 'Load data';
    btnData.addEventListener('click', () => openDataModal(tech));
    actions.appendChild(btnData);
    if (meta) {
      const btnClear = document.createElement('button');
      btnClear.className = 'btn btn-mini';
      btnClear.textContent = 'Clear';
      btnClear.addEventListener('click', () => clearData(tech));
      actions.appendChild(btnClear);
    }
    const btnSettings = document.createElement('button');
    btnSettings.className = 'btn btn-mini';
    const isOpen = state.settingsOpen[tech];
    btnSettings.textContent = isOpen ? 'Settings \u25be' : 'Settings \u25b8';
    btnSettings.addEventListener('click', () => {
      state.settingsOpen[tech] = !state.settingsOpen[tech];
      renderTechniqueList();
    });
    actions.appendChild(btnSettings);
    card.appendChild(actions);

    const chiVal = state.lastResults[tech] && state.lastResults[tech].chi2 != null
      ? state.lastResults[tech].chi2.toPrecision(5) : null;
    const chiLine = document.createElement('div');
    chiLine.className = 'technique-chi2';
    chiLine.innerHTML = chiVal ? `&chi;&sup2; = <b>${chiVal}</b>` : '&chi;&sup2; &mdash;';
    card.appendChild(chiLine);

    if (isOpen) {
      card.appendChild(renderSettingsPanel(tech));
    }

    root.appendChild(card);
  });
}

function describeMeta(tech, meta) {
  if (tech === 'QCM') return `${meta.filename || ''}  (${meta.n_overtones} overtones)`;
  return `${meta.filename || ''}  (${meta.n_points} pts)`;
}

// ───────────────────────────── Per-technique settings panels ─────────────────────────────
// Mirrors the original desktop app's SESettingsPanel / XRRSettingsPanel /
// NRSettingsPanel / QCMSettingsPanel exactly: prediction-axis controls,
// channel show/hide toggles, and -- critically -- a separate FIT RANGE
// (the sub-region of the data actually used for chi-squared / refinement,
// independent of how much is plotted).

function settingsField(label, value, opts = {}) {
  const wrap = document.createElement('div');
  wrap.className = 'settings-field';
  const lbl = document.createElement('label');
  lbl.textContent = label;
  wrap.appendChild(lbl);
  if (opts.type === 'checkbox') {
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = !!value;
    wrap.classList.add('settings-field-check');
    wrap.appendChild(cb);
    wrap.input = cb;
  } else {
    const inp = document.createElement('input');
    inp.type = 'number';
    inp.value = value;
    if (opts.step != null) inp.step = opts.step;
    if (opts.min != null) inp.min = opts.min;
    if (opts.max != null) inp.max = opts.max;
    inp.className = 'settings-input';
    wrap.appendChild(inp);
    wrap.input = inp;
  }
  return wrap;
}

function commitTechSettings(tech, patch) {
  // QCM settings panel works in human units (MHz, pF, %) for usability;
  // convert to the base SI units the backend expects before sending.
  let converted = patch;
  if (tech === 'QCM') {
    converted = { ...patch };
    if ('f_fund_MHz' in converted) { converted.f_fund = converted.f_fund_MHz * 1e6; delete converted.f_fund_MHz; }
    if ('C0_pF' in converted) { converted.C0 = converted.C0_pF * 1e-12; delete converted.C0_pF; }
    if ('span_pct' in converted) { converted.span = converted.span_pct / 100; delete converted.span_pct; }
  }
  state.techSettings[tech] = { ...(state.techSettings[tech] || {}), ...converted };
  api('/api/technique/settings', { method: 'POST', body: { technique: tech, settings: converted } })
    .then(() => runPredictForActive())
    .catch(err => toast(err.message, 'error'));
}

function renderSettingsPanel(tech) {
  const s = state.techSettings[tech] || {};
  const panel = document.createElement('div');
  panel.className = 'settings-panel';

  const fields = [];   // {el, key, parse}
  const addField = (group, label, key, value, opts = {}) => {
    const f = settingsField(label, value, opts);
    f.input.addEventListener('change', () => {
      const raw = opts.type === 'checkbox' ? f.input.checked : parseFloat(f.input.value);
      if (opts.type !== 'checkbox' && Number.isNaN(raw)) return;
      const patch = {};
      patch[key] = raw;
      commitTechSettings(tech, patch);
    });
    group.appendChild(f);
  };

  const group = (title) => {
    const g = document.createElement('div');
    g.className = 'settings-group';
    if (title) {
      const h = document.createElement('div');
      h.className = 'settings-group-title';
      h.textContent = title;
      g.appendChild(h);
    }
    panel.appendChild(g);
    return g;
  };

  if (tech === 'SE') {
    const predGrp = group('Prediction');
    addField(predGrp, 'AOI (\u00b0)', 'aoi', s.aoi ?? 70.0, { step: 0.5, min: 20, max: 89 });
    addField(predGrp, '\u03bb min (nm)', 'wl_min', s.wl_min ?? 200.0, { step: 10, min: 200, max: 2000 });
    addField(predGrp, '\u03bb max (nm)', 'wl_max', s.wl_max ?? 1000.0, { step: 10, min: 201, max: 2000 });
    addField(predGrp, '# points', 'n_pts', s.n_pts ?? 300, { step: 50, min: 50, max: 2000 });
    const chGrp = group('Channels');
    addField(chGrp, 'Show \u03c8', 'show_psi', s.show_psi ?? true, { type: 'checkbox' });
    addField(chGrp, 'Show \u0394', 'show_delta', s.show_delta ?? true, { type: 'checkbox' });
    const fitGrp = group('Fit \u03bb range (nm)');
    addField(fitGrp, '\u03bb fit min', 'fit_wl_min', s.fit_wl_min ?? 200.0, { step: 10, min: 100, max: 2000 });
    addField(fitGrp, '\u03bb fit max', 'fit_wl_max', s.fit_wl_max ?? 1000.0, { step: 10, min: 100, max: 2000 });
  }

  if (tech === 'XRR' || tech === 'NR') {
    const isXRR = tech === 'XRR';
    const predGrp = group('Prediction');
    if (isXRR) {
      addField(predGrp, 'Energy (keV)', 'energy_keV', s.energy_keV ?? 8.04, { step: 0.01, min: 1, max: 30 });
    }
    addField(predGrp, '\u03bb (\u00c5)', 'wavelength_A', s.wavelength_A ?? (isXRR ? 1.5406 : 4.75),
      { step: 0.001, min: 0.1, max: 20 });
    addField(predGrp, 'Q min (\u00c5\u207b\u00b9)', 'q_min', s.q_min ?? (isXRR ? 0.01 : 0.005),
      { step: 0.001, min: 0, max: 1 });
    addField(predGrp, 'Q max (\u00c5\u207b\u00b9)', 'q_max', s.q_max ?? (isXRR ? 0.6 : 0.3),
      { step: 0.01, min: 0.01, max: 2 });
    addField(predGrp, '# points', 'n_pts', s.n_pts ?? 400, { step: 50, min: 50, max: 2000 });
    addField(predGrp, 'Log scale', 'log_scale', s.log_scale ?? true, { type: 'checkbox' });

    const footGrp = group('Footprint / scale');
    addField(footGrp, 'Sample length (mm)', 'sample_length', s.sample_length ?? (isXRR ? 10.0 : 50.0),
      { step: 0.5, min: 1, max: 200 });
    addField(footGrp, 'Beam height (mm)', 'beam_height', s.beam_height ?? 0.05, { step: 0.01, min: 0.001, max: 5 });
    addField(footGrp, 'Use material SLD', 'use_material_sld', s.use_material_sld ?? true, { type: 'checkbox' });
    addField(footGrp, 'Scale factor', 'scale', s.scale ?? 1.0, { step: 0.01, min: 0.01, max: 10 });

    const fitGrp = group('Fit Q range (\u00c5\u207b\u00b9)');
    addField(fitGrp, 'Q fit min', 'fit_q_min', s.fit_q_min ?? (isXRR ? 0.01 : 0.005),
      { step: 0.001, min: 0, max: 1 });
    addField(fitGrp, 'Q fit max', 'fit_q_max', s.fit_q_max ?? (isXRR ? 0.6 : 0.25),
      { step: 0.01, min: 0.01, max: 2 });
  }

  if (tech === 'QCM') {
    const predGrp = group('Prediction');
    addField(predGrp, 'Fund. freq (MHz)', 'f_fund_MHz', (s.f_fund ?? 5.0e6) / 1e6,
      { step: 1, min: 1, max: 100 });
    addField(predGrp, 'C\u2080 (pF)', 'C0_pF', (s.C0 ?? 56.8e-12) * 1e12, { step: 5, min: 1, max: 500 });
    addField(predGrp, 'R\u2081 (\u03a9)', 'R1_base', s.R1_base ?? 6.9, { step: 1, min: 0.1, max: 500 });
    addField(predGrp, 'Span (% f\u2099)', 'span_pct', (s.span ?? 2e-4) * 100, { step: 0.001, min: 0.001, max: 1 });

    const ovGrp = group('Overtones');
    ovGrp.classList.add('settings-overtones');
    const enabledSet = new Set(s.overtones ?? [1, 3, 5, 7, 9, 11, 13, 15, 17]);
    [1, 3, 5, 7, 9, 11, 13, 15, 17].forEach(n => {
      const lbl = document.createElement('label');
      lbl.className = 'ov-check';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = enabledSet.has(n);
      cb.addEventListener('change', () => {
        const cur = new Set(state.techSettings.QCM?.overtones ?? Array.from(enabledSet));
        if (cb.checked) cur.add(n); else cur.delete(n);
        commitTechSettings('QCM', { overtones: Array.from(cur).sort((a, b) => a - b) });
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(`n=${n}`));
      ovGrp.appendChild(lbl);
    });

    const chGrp = group('Channels');
    addField(chGrp, 'Show G(f) conductance', 'show_G', s.show_G ?? true, { type: 'checkbox' });
    addField(chGrp, 'Show B(f) susceptance', 'show_B', s.show_B ?? true, { type: 'checkbox' });

    const fitGrp = group('Fit \u0394f range (kHz)');
    addField(fitGrp, '\u0394f min (kHz)', 'fit_df_min', s.fit_df_min ?? -5.0, { step: 0.5, min: -100, max: 0 });
    addField(fitGrp, '\u0394f max (kHz)', 'fit_df_max', s.fit_df_max ?? 5.0, { step: 0.5, min: 0, max: 100 });
  }

  if (tech === 'SPR') {
    const geomGrp = group('Coupling geometry');
    const geomHint0 = document.createElement('p');
    geomHint0.className = 'hint';
    geomHint0.style.margin = '2px 0 6px';
    geomHint0.textContent = 'The prism is always the semi-infinite incident medium. Its index (n, k) is fittable under Parameters: "SPR prism index n/k".';
    geomGrp.appendChild(geomHint0);

    const oilField = settingsField('Include coupling oil layer (prism \u2194 substrate)', s.include_oil ?? false, { type: 'checkbox' });
    oilField.input.addEventListener('change', () => {
      commitTechSettings('SPR', { include_oil: oilField.input.checked });
      state.settingsOpen[tech] = true;
      renderTechniqueList();
    });
    geomGrp.appendChild(oilField);
    const oilHint = document.createElement('p');
    oilHint.className = 'hint';
    oilHint.style.margin = '2px 0 6px';
    oilHint.textContent = (s.include_oil ?? false)
      ? 'A thin coupling layer sits between the prism and the model\u2019s substrate, with its own independent index and thickness \u2014 fittable under Parameters: "SPR oil layer index n/k" and "SPR oil layer thickness".'
      : 'No coupling layer: the prism sits directly against the model\u2019s substrate.';
    geomGrp.appendChild(oilHint);

    const predGrp = group('Prediction');
    addField(predGrp, '\u03bb (nm)', 'wavelength_nm', s.wavelength_nm ?? 632.8, { step: 0.1, min: 200, max: 2000 });
    const polWrap = document.createElement('div');
    polWrap.className = 'settings-field';
    const polLbl = document.createElement('label');
    polLbl.textContent = 'Polarization';
    polWrap.appendChild(polLbl);
    const polSel = document.createElement('select');
    polSel.className = 'settings-input';
    [['1', 'TM (p-pol) \u2014 required for SPR'], ['0', 'TE (s-pol) \u2014 no resonance']].forEach(([val, label]) => {
      const opt = document.createElement('option');
      opt.value = val; opt.textContent = label;
      polSel.appendChild(opt);
    });
    polSel.value = String(s.polarization ?? 1.0);
    polSel.addEventListener('change', () => commitTechSettings('SPR', { polarization: parseFloat(polSel.value) }));
    polWrap.appendChild(polSel);
    predGrp.appendChild(polWrap);
    addField(predGrp, 'AOI min (\u00b0)', 'aoi_min', s.aoi_min ?? 35.0, { step: 0.5, min: 0, max: 89 });
    addField(predGrp, 'AOI max (\u00b0)', 'aoi_max', s.aoi_max ?? 65.0, { step: 0.5, min: 1, max: 89.9 });
    addField(predGrp, '# points', 'n_pts', s.n_pts ?? 400, { step: 50, min: 50, max: 2000 });

    const normGrp = group('Relative intensity normalization');
    addField(normGrp, 'Scale', 'scale', s.scale ?? 1.0, { step: 0.01, min: 0.01, max: 10 });
    addField(normGrp, 'Offset', 'offset', s.offset ?? 0.0, { step: 0.001, min: -1, max: 1 });
    addField(normGrp, 'Angular resolution \u03c3 (\u00b0)', 'resolution_deg', s.resolution_deg ?? 0.05,
      { step: 0.01, min: 0, max: 2 });

    const fitGrp = group('Fit AOI range (\u00b0)');
    addField(fitGrp, 'AOI fit min', 'fit_aoi_min', s.fit_aoi_min ?? 35.0, { step: 0.5, min: 0, max: 89 });
    addField(fitGrp, 'AOI fit max', 'fit_aoi_max', s.fit_aoi_max ?? 65.0, { step: 0.5, min: 1, max: 89.9 });
  }

  return panel;
}

async function onToggleTechnique(tech, active) {
  try {
    await api('/api/technique/active', { method: 'POST', body: { technique: tech, active } });
    state.techActive[tech] = active;
    renderTechniqueList();
    renderPlotGrid();
    if (active) await runPredictForActive();
  } catch (err) {
    toast(err.message, 'error');
  }
}

async function clearData(tech) {
  try {
    await api('/api/data/clear', { method: 'POST', body: { technique: tech } });
    delete state.expDataMeta[tech];
    state.techActive[tech] = false;
    renderTechniqueList();
    renderPlotGrid();
  } catch (err) {
    toast(err.message, 'error');
  }
}

// ───────────────────────────── Data upload modal ─────────────────────────────

let dataModalTech = null;
const DATA_HINTS = {
  SE: 'JA Woollam VASE .dat file.',
  SPR: 'Generic whitespace/comma angle_deg,R[,dR] text file.',
  XRR: 'Rigaku .ras file, or a generic whitespace/comma Q,R[,dR] text file.',
  QCM: 'One or more IMES per-overtone CSVs (filenames ending in n1, n3, ...), or a single CSV with frequency,Rs,Xs columns.',
  NR: 'Generic whitespace/comma Q,R[,dR] text file.',
};

function openDataModal(tech) {
  dataModalTech = tech;
  document.getElementById('data-modal-tech').textContent = tech;
  document.getElementById('data-modal-hint').textContent = DATA_HINTS[tech] || '';
  document.getElementById('data-modal-file').value = '';
  document.getElementById('data-modal-file').multiple = (tech === 'QCM');
  showModal('modal-data-upload');
}

document.getElementById('btn-data-modal-load').addEventListener('click', async () => {
  const input = document.getElementById('data-modal-file');
  const files = input.files;
  if (!files || !files.length) { toast('Choose a file first.', 'error'); return; }
  const fd = new FormData();
  fd.append('technique', dataModalTech);
  for (const f of files) fd.append('files', f);
  try {
    const data = await api('/api/data/upload', { method: 'POST', body: fd });
    state.expDataMeta[dataModalTech] = data.meta;
    state.techActive[dataModalTech] = true;
    if (data.tech_settings) state.techSettings = data.tech_settings;
    toast(`Loaded ${dataModalTech} data: ${data.meta.filename}`);
    hideModal('modal-data-upload');
    renderTechniqueList();
    renderPlotGrid();
    await runPredictForActive();
  } catch (err) {
    toast(err.message, 'error');
  }
});

// ───────────────────────────── Substrate ─────────────────────────────

async function loadSubstrates() {
  const data = await api('/api/substrates');
  const sel = document.getElementById('substrate-select');
  sel.innerHTML = '<option value="">Select substrate&hellip;</option>';
  data.substrates.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s.key;
    opt.textContent = `${s.label}`;
    opt.title = s.description;
    sel.appendChild(opt);
  });
}

document.getElementById('substrate-select').addEventListener('change', (e) => {
  document.getElementById('btn-apply-substrate').disabled = !e.target.value || !state.modelLoaded;
});

document.getElementById('btn-apply-substrate').addEventListener('click', async () => {
  const key = document.getElementById('substrate-select').value;
  if (!key) return;
  try {
    const data = await api('/api/substrates/apply', { method: 'POST', body: { substrate_key: key } });
    state.stack = data.stack;
    state.params = data.params;
    toast('Substrate applied.');
    renderAll();
    await runPredictForActive();
  } catch (err) {
    toast(err.message, 'error');
  }
});

// ───────────────────────────── Weights ─────────────────────────────

function renderWeights() {
  const root = document.getElementById('weight-list');
  root.innerHTML = '';
  const total = TECHNIQUES.reduce((sum, t) => sum + Math.max(state.techWeights[t] ?? 1, 0), 0) || 1;
  TECHNIQUES.forEach(tech => {
    const row = document.createElement('div');
    row.className = 'weight-row';
    row.style.setProperty('--tech-color', TECH_COLORS[tech]);
    const tag = document.createElement('span');
    tag.className = 'wtag';
    tag.textContent = tech;
    tag.style.color = TECH_COLORS[tech];
    const input = document.createElement('input');
    input.type = 'number';
    input.className = 'weight-input';
    input.min = '0'; input.max = '100'; input.step = '0.5';
    input.value = state.techWeights[tech] ?? 1;
    const pct = document.createElement('span');
    pct.className = 'wval';
    const w = Math.max(state.techWeights[tech] ?? 1, 0);
    pct.textContent = `${(w / total * 100).toFixed(1)} %`;
    input.addEventListener('change', async () => {
      const v = parseFloat(input.value);
      if (Number.isNaN(v) || v < 0) return;
      state.techWeights[tech] = v;
      renderWeights();
      try {
        await api('/api/technique/weights', { method: 'POST', body: { weights: state.techWeights } });
      } catch (err) { toast(err.message, 'error'); }
    });
    row.appendChild(tag);
    row.appendChild(input);
    row.appendChild(pct);
    root.appendChild(row);
  });
}

// ───────────────────────────── Stack diagram ─────────────────────────────

function renderStackDiagram() {
  const root = document.getElementById('stack-diagram');
  root.innerHTML = '';
  if (!state.stack.length) {
    root.innerHTML = '<p class="hint">No model loaded.</p>';
    return;
  }
  const palette = ['#3b8a8a', '#3b6f8a', '#6f5b9e', '#8a5b6f', '#8a7a3b', '#5b8a5e'];
  let ci = 0;
  state.stack.forEach(layer => {
    const div = document.createElement('div');
    const role = layer.role || 'layer';
    div.className = 'stack-layer ' + role + (layer.is_substrate_support ? ' support' : '');
    if (role === 'layer' && !layer.is_substrate_support) {
      div.style.background = palette[ci % palette.length];
      ci++;
    } else if (role === 'layer' && layer.is_substrate_support) {
      div.style.background = '#454c55';
      div.style.color = '#cfd6dd';
    }
    const label = document.createElement('span');
    label.className = 'sl-label';
    label.textContent = layer.label || role;
    div.appendChild(label);
    if (role === 'layer') {
      const st = layer.structural || {};
      const t = pval(st.thickness);
      const span = document.createElement('span');
      span.textContent = t != null ? `${fmtNum(t)} \u00c5` : '';
      div.appendChild(span);
    }
    root.appendChild(div);
  });
}

function pval(p) {
  if (p == null) return null;
  if (typeof p === 'object') return p.value;
  return p;
}

function fmtNum(x, digits = 4) {
  if (x == null || Number.isNaN(x)) return '\u2014';
  if (Math.abs(x) >= 1e5 || (Math.abs(x) < 1e-3 && x !== 0)) return x.toExponential(3);
  return Number(x).toPrecision(digits).replace(/\.?0+$/, m => (m.includes('.') ? '' : m));
}

// ───────────────────────────── Parameter table ─────────────────────────────

function renderParamTable() {
  const root = document.getElementById('param-table');
  root.innerHTML = '';
  if (!state.params.length) {
    root.innerHTML = '<p class="hint">No model loaded.</p>';
    return;
  }
  state.params.forEach(p => {
    const row = document.createElement('div');
    row.className = 'param-row';

    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = p.vary;
    cb.addEventListener('change', () => commitParamUpdate(p.key, { vary: cb.checked }));

    const name = document.createElement('span');
    name.className = 'param-name';
    name.textContent = p.label;
    name.title = p.label;

    const valInput = document.createElement('input');
    valInput.className = 'param-val';
    valInput.value = fmtNum(p.value, 6);
    valInput.addEventListener('change', () => {
      const v = parseFloat(valInput.value);
      if (!Number.isNaN(v)) commitParamUpdate(p.key, { value: v });
    });

    const loInput = document.createElement('input');
    loInput.className = 'param-bound';
    loInput.value = fmtNum(p.lo, 3);
    loInput.title = 'lower bound';
    loInput.addEventListener('change', () => {
      const v = parseFloat(loInput.value);
      if (!Number.isNaN(v)) commitParamUpdate(p.key, { lo: v });
    });

    const hiInput = document.createElement('input');
    hiInput.className = 'param-bound';
    hiInput.value = fmtNum(p.hi, 3);
    hiInput.title = 'upper bound';
    hiInput.addEventListener('change', () => {
      const v = parseFloat(hiInput.value);
      if (!Number.isNaN(v)) commitParamUpdate(p.key, { hi: v });
    });

    row.appendChild(cb);
    row.appendChild(name);
    row.appendChild(valInput);
    row.appendChild(loInput);
    row.appendChild(hiInput);
    root.appendChild(row);
  });
}

let paramUpdateTimer = null;
const pendingUpdates = {};

function commitParamUpdate(key, fields) {
  pendingUpdates[key] = { ...(pendingUpdates[key] || {}), key, ...fields };
  const p = state.params.find(pp => pp.key === key);
  if (p) Object.assign(p, fields);
  if (paramUpdateTimer) clearTimeout(paramUpdateTimer);
  paramUpdateTimer = setTimeout(flushParamUpdates, 350);
}

async function flushParamUpdates() {
  const updates = Object.values(pendingUpdates);
  Object.keys(pendingUpdates).forEach(k => delete pendingUpdates[k]);
  if (!updates.length) return;
  try {
    const data = await api('/api/params/update', { method: 'POST', body: { updates } });
    state.params = data.params;
    renderStackDiagram();
    await runPredictForActive();
  } catch (err) {
    toast(err.message, 'error');
  }
}

document.getElementById('btn-vary-all').addEventListener('click', async () => {
  try {
    const data = await api('/api/params/toggle_all', { method: 'POST', body: { vary: true } });
    state.params = data.params;
    renderParamTable();
  } catch (err) { toast(err.message, 'error'); }
});
document.getElementById('btn-vary-none').addEventListener('click', async () => {
  try {
    const data = await api('/api/params/toggle_all', { method: 'POST', body: { vary: false } });
    state.params = data.params;
    renderParamTable();
  } catch (err) { toast(err.message, 'error'); }
});

// ───────────────────────────── Molecular Formulae panel ─────────────────────────────
// Shows one editable row per film layer (label, formula, density_g_cm3).
// Mirrors fitter_debug.py's "Molecular Formulae (XRR/NR)" panel exactly:
//   - formula: the chemical formula string passed to refnx MaterialSLD
//     (supports polymer shorthand like "(C8H8)n" — the server strips the "n")
//   - density_g_cm3: mass density used by MaterialSLD; this is separate from
//     viscoelastic.density (kg/m³) which is the fittable QCM density param.
//     If both are present the fittable viscoelastic.density takes priority in
//     the physics engine; density_g_cm3 acts as a static fallback.
// Changes POST to /api/model/molecular on blur/Enter and immediately re-predict.

function renderMolecularPanel() {
  const panel = document.getElementById('panel-molecular');
  const root  = document.getElementById('molecular-table');

  // Film layers only (not ambient or substrate)
  const filmLayers = state.stack.filter(e => !['ambient', 'substrate'].includes(e.role));

  // Hide the whole section when no model is loaded or no film layers exist
  if (!state.modelLoaded || !filmLayers.length) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  root.innerHTML = '';

  // Header row
  const hdr = document.createElement('div');
  hdr.className = 'mol-row mol-header';
  hdr.innerHTML =
    '<span class="mol-label">Layer</span>' +
    '<span class="mol-formula">Formula</span>' +
    '<span class="mol-density">ρ (g/cm³)</span>';
  root.appendChild(hdr);

  filmLayers.forEach(entry => {
    const label   = entry.label || '?';
    const mol     = entry.molecular || {};
    const formula = mol.formula     || '';
    const density = mol.density_g_cm3 != null ? mol.density_g_cm3 : '';

    const row = document.createElement('div');
    row.className = 'mol-row';

    const labelEl = document.createElement('span');
    labelEl.className = 'mol-label';
    labelEl.textContent = label;
    labelEl.title = label;

    const fInp = document.createElement('input');
    fInp.type = 'text';
    fInp.className = 'mol-input mol-formula';
    fInp.value = formula;
    fInp.placeholder = 'e.g. C8H8';
    fInp.title = 'Chemical formula — accepts polymer shorthand like (C8H8)n';

    const dInp = document.createElement('input');
    dInp.type = 'number';
    dInp.className = 'mol-input mol-density';
    dInp.value = density;
    dInp.placeholder = 'g/cm³';
    dInp.step = '0.001';
    dInp.min  = '0';
    dInp.title = 'Mass density used by MaterialSLD for XRR/NR when no fittable density is set';

    async function commit() {
      const patch = { label };
      const fv = fInp.value.trim();
      const dv = dInp.value.trim();
      patch.formula       = fv   || null;
      patch.density_g_cm3 = dv !== '' ? parseFloat(dv) : null;
      if (!isNaN(patch.density_g_cm3) || patch.formula !== null) {
        try {
          const data = await api('/api/model/molecular', { method: 'POST', body: patch });
          state.stack = data.stack;
          await runPredictForActive();
        } catch (err) {
          toast(err.message, 'error');
        }
      }
    }

    [fInp, dInp].forEach(inp => {
      inp.addEventListener('blur',    commit);
      inp.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); inp.blur(); } });
    });

    row.appendChild(labelEl);
    row.appendChild(fInp);
    row.appendChild(dInp);
    root.appendChild(row);
  });

  // If all layers have empty molecular blocks, show a hint
  const hasAny = filmLayers.some(e => (e.molecular?.formula || e.molecular?.density_g_cm3 != null));
  if (!hasAny) {
    const hint = document.createElement('p');
    hint.className = 'hint';
    hint.style.padding = '6px 2px';
    hint.textContent =
      'Enter a chemical formula and density to enable MaterialSLD for XRR/NR. ' +
      'Density here is a static fallback; the fittable ρ (kg/m³) parameter takes priority when set.';
    root.appendChild(hint);
  }
}

// ───────────────────────────── Prediction + plotting ─────────────────────────────

async function runPredictForActive() {
  const active = TECHNIQUES.filter(t => state.techActive[t]);
  if (!active.length) { state.lastResults = {}; renderPlotGrid(); renderTechniqueList(); return; }
  try {
    const data = await api('/api/predict', { method: 'POST', body: { techniques: active } });
    state.lastResults = data.results;
    renderPlotGrid();        // re-render tab strip with new chi2 values
    refreshAllPlotlyPanes(); // update Plotly charts for active pane
    renderTechniqueList();
    renderOverallChi2();
  } catch (err) {
    toast(err.message, 'error');
  }
}

function renderOverallChi2() {
  const vals = Object.values(state.lastResults).map(r => r.chi2).filter(v => v != null);
  const el = document.getElementById('chi2-readout');
  if (!vals.length) { el.innerHTML = '&chi;&sup2; &mdash;'; return; }
  const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
  el.innerHTML = `&chi;&sup2; = <b>${avg.toPrecision(5)}</b>`;
}

// ─────────────────────────────────────────────────────────────────────────────
// PLOTLY PLOTTING LAYER
// Replaces the old hand-rolled SVG renderer with Plotly.js, matching the
// original desktop app's matplotlib style: dark background, technique colors,
// scatter + line overlays, fit-range axvspan shading, semilogy for XRR/NR.
// Each technique occupies a full tab pane (like the original notebook tabs),
// so the plot fills the available space completely.
// ─────────────────────────────────────────────────────────────────────────────

// Shared Plotly layout template (dark theme matching the app palette)
const PLOTLY_BASE_LAYOUT = {
  paper_bgcolor: '#2a2d30',
  plot_bgcolor:  '#323639',
  font: { family: 'IBM Plex Mono, monospace', color: '#ffffff', size: 11 },
  xaxis: {
    gridcolor: '#4a4e53', gridwidth: 1, zerolinecolor: '#4a4e53',
    linecolor: '#4a4e53', tickcolor: '#c8ced4', tickfont: { size: 10 },
    title: { font: { size: 12, color: '#c8ced4' } },
  },
  yaxis: {
    gridcolor: '#4a4e53', gridwidth: 1, zerolinecolor: '#4a4e53',
    linecolor: '#4a4e53', tickcolor: '#c8ced4', tickfont: { size: 10 },
    title: { font: { size: 12, color: '#c8ced4' } },
  },
  legend: {
    bgcolor: '#323639', bordercolor: '#4a4e53', borderwidth: 1,
    font: { size: 10, color: '#c8ced4' },
    x: 1, xanchor: 'right', y: 1,
  },
  margin: { l: 58, r: 16, t: 32, b: 48 },
  hovermode: 'closest',
  modebar: { bgcolor: 'transparent', color: '#8a9199', activecolor: '#00865C' },
};

const PLOTLY_CONFIG = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d'],
  toImageButtonOptions: { format: 'svg', filename: 'modalfit_plot' },
};

function logSafe(arr) {
  return arr.map(v => (v > 0 ? Math.log10(v) : null));
}

function escapeHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

// Build a fit-range vertical-band shape for Plotly layout.shapes
function fitRangeShape(lo, hi, color) {
  if (lo == null || hi == null) return null;
  return {
    type: 'rect', xref: 'x', yref: 'paper',
    x0: lo, x1: hi, y0: 0, y1: 1,
    fillcolor: color, opacity: 0.08,
    line: { width: 0 },
    layer: 'below',
  };
}

// Overtone colormap (viridis-inspired, matching original OV_CMAP)
function ovColor(i, n) {
  const viridis = ['#440154','#482878','#3e4989','#31688e','#26828e',
                   '#1f9e89','#35b779','#6ece58','#b5de2b','#fde725'];
  return viridis[Math.round(i / Math.max(n - 1, 1) * (viridis.length - 1))];
}

// ─── Per-technique Plotly trace builders ───────────────────────────────────

function buildSETraces(res) {
  const traces = [], layouts = [];
  const color = TECH_COLORS.SE;
  const color2 = '#1b96b4';  // delta color, matching ACC3

  // Psi subplot (row 1)
  if (res.psi) {
    traces.push({
      x: res.wavelength, y: res.psi,
      type: 'scatter', mode: 'lines',
      name: 'model Ψ', line: { color, width: 2 }, xaxis: 'x', yaxis: 'y',
    });
  }
  if (res.delta) {
    traces.push({
      x: res.wavelength, y: res.delta,
      type: 'scatter', mode: 'lines',
      name: 'model Δ', line: { color: color2, width: 2 }, xaxis: 'x2', yaxis: 'y2',
    });
  }
  if (res.data) {
    const inFit = res.data.in_fit;
    const wl = res.data.wavelength, psi = res.data.psi;
    const wl2 = res.data.wavelength2, delta = res.data.delta;
    if (res.psi && psi) {
      const xIn = wl.filter((_, i) => inFit && inFit[i]);
      const yIn = psi.filter((_, i) => inFit && inFit[i]);
      const xOut = wl.filter((_, i) => !inFit || !inFit[i]);
      const yOut = psi.filter((_, i) => !inFit || !inFit[i]);
      if (xIn.length) traces.push({ x: xIn, y: yIn, type: 'scatter', mode: 'markers', name: 'data Ψ (fit)', marker: { color: '#cfd6dd', size: 4 }, xaxis: 'x', yaxis: 'y' });
      if (xOut.length) traces.push({ x: xOut, y: yOut, type: 'scatter', mode: 'markers', name: 'data Ψ (excl.)', marker: { color: '#5c6672', size: 3 }, xaxis: 'x', yaxis: 'y' });
    }
    if (res.delta && delta) {
      const inFit2 = res.data.in_fit2;
      const xIn = wl2.filter((_, i) => inFit2 && inFit2[i]);
      const yIn = delta.filter((_, i) => inFit2 && inFit2[i]);
      const xOut = wl2.filter((_, i) => !inFit2 || !inFit2[i]);
      const yOut = delta.filter((_, i) => !inFit2 || !inFit2[i]);
      if (xIn.length) traces.push({ x: xIn, y: yIn, type: 'scatter', mode: 'markers', name: 'data Δ (fit)', marker: { color: '#cfd6dd', size: 4 }, xaxis: 'x2', yaxis: 'y2' });
      if (xOut.length) traces.push({ x: xOut, y: yOut, type: 'scatter', mode: 'markers', name: 'data Δ (excl.)', marker: { color: '#5c6672', size: 3 }, xaxis: 'x2', yaxis: 'y2' });
    }
  }
  const shapes = [];
  const fr = res.fit_range;
  const s1 = fitRangeShape(fr?.[0], fr?.[1], color);
  if (s1) { shapes.push({ ...s1, yref: 'y domain' }); }
  const s2 = fitRangeShape(fr?.[0], fr?.[1], color2);
  if (s2) { shapes.push({ ...s2, yref: 'y2 domain' }); }

  const bothVisible = res.psi && res.delta;
  const layout = {
    ...PLOTLY_BASE_LAYOUT,
    grid: bothVisible ? { rows: 2, columns: 1, pattern: 'independent', roworder: 'top to bottom' } : undefined,
    xaxis:  { ...PLOTLY_BASE_LAYOUT.xaxis, title: { text: 'Wavelength (nm)', font: { size: 12, color: '#9aa5b1' } } },
    yaxis:  { ...PLOTLY_BASE_LAYOUT.yaxis, title: { text: 'Ψ (°)', font: { size: 12, color: '#9aa5b1' } } },
    xaxis2: bothVisible ? { ...PLOTLY_BASE_LAYOUT.xaxis, title: { text: 'Wavelength (nm)', font: { size: 12, color: '#9aa5b1' } } } : undefined,
    yaxis2: bothVisible ? { ...PLOTLY_BASE_LAYOUT.yaxis, title: { text: 'Δ (°)', font: { size: 12, color: '#9aa5b1' } } } : undefined,
    shapes,
    margin: { l: 60, r: 16, t: 30, b: 50 },
  };
  return { traces, layout };
}

function buildReflTraces(res, tech) {
  const color = TECH_COLORS[tech];
  const R_model = logSafe(res.R);
  const traces = [{
    x: res.Q, y: R_model,
    type: 'scatter', mode: 'lines',
    name: 'model', line: { color, width: 2 },
  }];
  if (res.data) {
    const Q_d = res.data.Q, R_d = logSafe(res.data.R), inFit = res.data.in_fit;
    const xIn = Q_d.filter((_, i) => inFit && inFit[i]);
    const yIn = R_d.filter((_, i) => inFit && inFit[i]);
    const xOut = Q_d.filter((_, i) => !inFit || !inFit[i]);
    const yOut = R_d.filter((_, i) => !inFit || !inFit[i]);
    if (xIn.length) traces.push({ x: xIn, y: yIn, type: 'scatter', mode: 'markers', name: 'data (fit)', marker: { color: '#cfd6dd', size: 4 } });
    if (xOut.length) traces.push({ x: xOut, y: yOut, type: 'scatter', mode: 'markers', name: 'data (excl.)', marker: { color: '#5c6672', size: 3 } });
  }
  const fr = res.fit_range;
  const shapes = [];
  const s = fitRangeShape(fr?.[0], fr?.[1], color);
  if (s) shapes.push(s);
  const layout = {
    ...PLOTLY_BASE_LAYOUT,
    xaxis: { ...PLOTLY_BASE_LAYOUT.xaxis, title: { text: 'Q (Å⁻¹)', font: { size: 12, color: '#9aa5b1' } } },
    yaxis: { ...PLOTLY_BASE_LAYOUT.yaxis, title: { text: 'log₁₀ R', font: { size: 12, color: '#9aa5b1' } } },
    shapes,
  };
  return { traces, layout };
}

function buildSPRTraces(res) {
  const color = TECH_COLORS.SPR;
  const traces = [{
    x: res.angle, y: res.R,
    type: 'scatter', mode: 'lines',
    name: 'model', line: { color, width: 2 },
  }];
  if (res.data) {
    const aoi_d = res.data.angle, R_d = res.data.R, inFit = res.data.in_fit;
    const xIn = aoi_d.filter((_, i) => inFit && inFit[i]);
    const yIn = R_d.filter((_, i) => inFit && inFit[i]);
    const xOut = aoi_d.filter((_, i) => !inFit || !inFit[i]);
    const yOut = R_d.filter((_, i) => !inFit || !inFit[i]);
    if (xIn.length) traces.push({ x: xIn, y: yIn, type: 'scatter', mode: 'markers', name: 'data (fit)', marker: { color: '#cfd6dd', size: 4 } });
    if (xOut.length) traces.push({ x: xOut, y: yOut, type: 'scatter', mode: 'markers', name: 'data (excl.)', marker: { color: '#5c6672', size: 3 } });
  }
  const fr = res.fit_range;
  const shapes = [];
  const s = fitRangeShape(fr?.[0], fr?.[1], color);
  if (s) shapes.push(s);
  const layout = {
    ...PLOTLY_BASE_LAYOUT,
    xaxis: { ...PLOTLY_BASE_LAYOUT.xaxis, title: { text: 'Angle of incidence (°)', font: { size: 12, color: '#9aa5b1' } } },
    yaxis: { ...PLOTLY_BASE_LAYOUT.yaxis, title: { text: 'Reflectivity R', font: { size: 12, color: '#9aa5b1' } } },
    shapes,
  };
  return { traces, layout };
}

function buildQCMTraces(res) {
  const overtones = Object.keys(res.overtones || {});
  const n = overtones.length;
  const fr = res.fit_range_kHz;

  const tracesG = [], tracesB = [];
  overtones.forEach((key, i) => {
    const ov = res.overtones[key];
    const c = ovColor(i, n);
    if (ov.G_mS) {
      tracesG.push({ x: ov.f_off_kHz, y: ov.G_mS, type: 'scatter', mode: 'lines', name: `n=${key}`, line: { color: c, width: 2 }, xaxis: 'x', yaxis: 'y', legendgroup: key });
    }
    if (ov.B_mS) {
      tracesB.push({ x: ov.f_off_kHz, y: ov.B_mS, type: 'scatter', mode: 'lines', name: `n=${key}`, line: { color: c, width: 2, dash: 'dot' }, xaxis: 'x2', yaxis: 'y2', legendgroup: key, showlegend: false });
    }
    if (ov.data) {
      const df = ov.data, inFit = df.in_fit;
      const fIn  = df.f_off_kHz.filter((_, i) => inFit && inFit[i]);
      const fOut = df.f_off_kHz.filter((_, i) => !inFit || !inFit[i]);
      if (ov.G_mS && df.G_mS) {
        const gIn  = df.G_mS.filter((_, i) => inFit && inFit[i]);
        const gOut = df.G_mS.filter((_, i) => !inFit || !inFit[i]);
        if (fIn.length)  tracesG.push({ x: fIn,  y: gIn,  type: 'scatter', mode: 'markers', marker: { color: c, size: 4 }, name: `n=${key} fit`,  showlegend: false, xaxis: 'x',  yaxis: 'y',  legendgroup: key });
        if (fOut.length) tracesG.push({ x: fOut, y: gOut, type: 'scatter', mode: 'markers', marker: { color: '#5c6672', size: 3 }, name: `n=${key} excl.`, showlegend: false, xaxis: 'x',  yaxis: 'y',  legendgroup: key });
      }
      if (ov.B_mS && df.B_mS) {
        const bIn  = df.B_mS.filter((_, i) => inFit && inFit[i]);
        const bOut = df.B_mS.filter((_, i) => !inFit || !inFit[i]);
        if (fIn.length)  tracesB.push({ x: fIn,  y: bIn,  type: 'scatter', mode: 'markers', marker: { color: c, size: 4 }, name: `n=${key} fit`,  showlegend: false, xaxis: 'x2', yaxis: 'y2', legendgroup: key });
        if (fOut.length) tracesB.push({ x: fOut, y: bOut, type: 'scatter', mode: 'markers', marker: { color: '#5c6672', size: 3 }, name: `n=${key} excl.`, showlegend: false, xaxis: 'x2', yaxis: 'y2', legendgroup: key });
      }
    }
  });

  const shapes = [];
  const sg = fitRangeShape(fr?.[0], fr?.[1], TECH_COLORS.QCM);
  if (sg) { shapes.push({ ...sg, yref: 'y domain' }); shapes.push({ ...sg, yref: 'y2 domain', xref: 'x2' }); }

  const anyG = tracesG.length > 0, anyB = tracesB.length > 0;
  const layout = {
    ...PLOTLY_BASE_LAYOUT,
    grid: anyG && anyB ? { rows: 2, columns: 1, pattern: 'independent', roworder: 'top to bottom' } : undefined,
    xaxis:  { ...PLOTLY_BASE_LAYOUT.xaxis, title: { text: 'Δf (kHz)', font: { size: 12, color: '#9aa5b1' } } },
    yaxis:  { ...PLOTLY_BASE_LAYOUT.yaxis, title: { text: 'G (mS)', font: { size: 12, color: '#9aa5b1' } } },
    xaxis2: anyG && anyB ? { ...PLOTLY_BASE_LAYOUT.xaxis, title: { text: 'Δf (kHz)', font: { size: 12, color: '#9aa5b1' } } } : undefined,
    yaxis2: anyG && anyB ? { ...PLOTLY_BASE_LAYOUT.yaxis, title: { text: 'B (mS)', font: { size: 12, color: '#9aa5b1' } } } : undefined,
    shapes,
    margin: { l: 60, r: 16, t: 30, b: 50 },
  };
  return { traces: [...tracesG, ...tracesB], layout };
}

// ─── Tab management + Plotly pane rendering ────────────────────────────────

// Div IDs for Plotly panes, keyed by technique.
const PANE_ID = t => `plotpane-${t}`;

// Track which tab is active.
let _activeTab = null;

function renderPlotGrid() {
  const active = TECHNIQUES.filter(t => state.techActive[t]);
  const tabBar  = document.getElementById('plot-tabs');
  const plotArea = document.getElementById('plot-area');

  // Guard against mismatched HTML/JS versions.
  // If plot-tabs or plot-area are missing the user has the old index.html
  // with the new app.js (or vice-versa) -- give a clear message.
  if (!tabBar || !plotArea) {
    console.error(
      '[ModalFit] renderPlotGrid: #plot-tabs or #plot-area not found.\n' +
      'The HTML template (index.html) and app.js are mismatched.\n' +
      'Make sure you replaced BOTH files from the latest download.'
    );
    // Try to show the error in the old plot-grid if it still exists
    const oldGrid = document.getElementById('plot-grid');
    if (oldGrid) {
      oldGrid.innerHTML = '<div style="padding:20px;color:#e8615c;font-family:monospace">' +
        '<b>File mismatch:</b> index.html and app.js are from different versions.<br>' +
        'Please replace BOTH files from the latest download and hard-refresh (Ctrl+Shift+R).</div>';
    }
    return;
  }
  if (!active.length) {
    tabBar.innerHTML = '';
    plotArea.innerHTML = `
      <div class="empty-state" id="empty-state">
        ${!state.modelLoaded ? `
          <p class="empty-state-title">Welcome to ModalFit</p>
          <p class="hint">Load a slab model to start predicting. Loading a model and data are both optional and can be done at any time.</p>
          <div class="empty-state-actions">
            <button class="btn btn-accent" id="btn-empty-load-model">Load a model&hellip;</button>
            <button class="btn btn-ghost" id="btn-empty-open-datafed">Fetch from DataFed&hellip;</button>
          </div>
        ` : `
          <p class="empty-state-title">Model loaded</p>
          <p class="hint">Enable a technique (SE / SPR / QCM / XRR / NR) on the left to see its prediction here.</p>
        `}
      </div>`;
    if (!state.modelLoaded) {
      document.getElementById('btn-empty-load-model').addEventListener('click', () => document.getElementById('file-model').click());
      document.getElementById('btn-empty-open-datafed').addEventListener('click', () => document.getElementById('btn-open-datafed').click());
    }
    _activeTab = null;
    return;
  }

  // Build / update tabs and panes.
  // Preserve existing Plotly divs to avoid full re-init on every re-render.
  // Only create new panes for newly-activated techniques.
  if (!active.includes(_activeTab)) _activeTab = active[0];

  // Tab strip
  tabBar.innerHTML = '';
  active.forEach(tech => {
    const res = state.lastResults[tech];
    const chi2str = res?.chi2 != null ? `χ² ${res.chi2.toPrecision(4)}` : '';
    const tab = document.createElement('button');
    tab.className = 'plot-tab' + (tech === _activeTab ? ' active' : '');
    tab.style.setProperty('--tech-color', TECH_COLORS[tech]);
    tab.innerHTML = `
      <span>${tech}</span>
      <span class="tab-chi2">${chi2str}</span>
      <span class="tab-fs" title="Fullscreen">⛶</span>`;
    tab.addEventListener('click', (e) => {
      if (e.target.classList.contains('tab-fs')) {
        enterFullscreen(tech);
        return;
      }
      _activeTab = tech;
      renderPlotGrid();
    });
    tabBar.appendChild(tab);
  });

  // Panes: keep existing divs, add missing ones, remove stale ones
  const existingPanes = new Set([...plotArea.querySelectorAll('.plot-pane')].map(d => d.id));
  const wantedPanes = new Set(active.map(t => PANE_ID(t)));
  // Remove stale panes (technique deactivated)
  existingPanes.forEach(id => {
    if (!wantedPanes.has(id)) {
      const el = document.getElementById(id);
      if (el) { Plotly.purge(el.querySelector('.plotly-div')); el.remove(); }
    }
  });
  // Remove non-pane content (empty-state etc.) but keep panes
  [...plotArea.children].forEach(el => {
    if (!el.classList.contains('plot-pane')) el.remove();
  });
  // Create missing panes
  active.forEach(tech => {
    const pid = PANE_ID(tech);
    if (!document.getElementById(pid)) {
      const pane = document.createElement('div');
      pane.className = 'plot-pane';
      pane.id = pid;
      const pdiv = document.createElement('div');
      pdiv.className = 'plotly-div';
      pdiv.id = pid + '-div';
      pane.appendChild(pdiv);
      plotArea.appendChild(pane);
    }
  });

  // Show/hide panes
  active.forEach(tech => {
    const pane = document.getElementById(PANE_ID(tech));
    pane.classList.toggle('active', tech === _activeTab);
  });

  // Draw/update the active pane's Plotly chart
  if (_activeTab) drawPlotlyPane(_activeTab);
}

function drawPlotlyPane(tech) {
  const res = state.lastResults[tech];
  const divId = PANE_ID(tech) + '-div';
  const div = document.getElementById(divId);
  if (!div) return;

  const paneRoot = div.parentElement;
  let warnBanner = paneRoot ? paneRoot.querySelector('.pred-warning-banner') : null;
  if (res && res.warnings && res.warnings.length) {
    if (!warnBanner) {
      warnBanner = document.createElement('div');
      warnBanner.className = 'pred-warning-banner';
      warnBanner.style.cssText =
        'background:#3a2f12;border:1px solid #8a6d1a;color:#e8c667;' +
        'padding:8px 12px;border-radius:6px;margin-bottom:8px;font-size:13px;line-height:1.4;';
      paneRoot.insertBefore(warnBanner, div);
    }
    warnBanner.innerHTML = res.warnings.map(w => `\u26a0\ufe0f ${escapeHtml(w)}`).join('<br>');
    warnBanner.style.display = '';
  } else if (warnBanner) {
    warnBanner.style.display = 'none';
  }

  if (!res || res.error) {
    Plotly.purge(div);
    div.innerHTML = res?.error
      ? `<p class="hint" style="color:var(--danger);padding:20px">${escapeHtml(res.error)}</p>`
      : `<p class="hint" style="color:var(--text-faint);padding:20px">No prediction yet &mdash; enable this technique and a model will render here.</p>`;
    return;
  }

  let result;
  try {
    if (tech === 'SE') result = buildSETraces(res);
    else if (tech === 'XRR' || tech === 'NR') result = buildReflTraces(res, tech);
    else if (tech === 'SPR') result = buildSPRTraces(res);
    else if (tech === 'QCM') result = buildQCMTraces(res);
    else return;
  } catch (err) {
    console.error('Plot error:', err);
    return;
  }

  // react() updates in-place if already initialized, otherwise init fresh
  if (div._plotlyInitialized) {
    Plotly.react(div, result.traces, result.layout, PLOTLY_CONFIG);
  } else {
    Plotly.newPlot(div, result.traces, result.layout, PLOTLY_CONFIG);
    div._plotlyInitialized = true;
  }
}

// Refresh all visible panes after a predict result arrives
function refreshAllPlotlyPanes() {
  TECHNIQUES.filter(t => state.techActive[t]).forEach(tech => {
    if (tech === _activeTab) drawPlotlyPane(tech);
    // Pre-render other panes lazily when tab is switched to
  });
}

// When switching to a tab, draw its pane if it hasn't been drawn yet
// (or if results are newer). Handled by drawPlotlyPane called from renderPlotGrid.

// ─── Fullscreen ────────────────────────────────────────────────────────────

let _fullscreenTech = null;
const _fullscreenConfig = { ...PLOTLY_CONFIG, modeBarButtonsToRemove: ['select2d', 'lasso2d'] };

function enterFullscreen(tech) {
  const res = state.lastResults[tech];
  _fullscreenTech = tech;
  const overlay = document.getElementById('fullscreen-overlay');
  const fsDiv   = document.getElementById('fullscreen-plot');
  const title   = document.getElementById('fullscreen-title');
  title.textContent = `${tech} — ${TECH_NAMES[tech]}`;
  title.style.color = TECH_COLORS[tech];
  overlay.hidden = false;

  let result;
  try {
    if (tech === 'SE') result = buildSETraces(res);
    else if (tech === 'XRR' || tech === 'NR') result = buildReflTraces(res, tech);
    else if (tech === 'SPR') result = buildSPRTraces(res);
    else if (tech === 'QCM') result = buildQCMTraces(res);
    else return;
  } catch (err) { return; }

  const fsLayout = {
    ...result.layout,
    paper_bgcolor: '#2a2d30',
    plot_bgcolor:  '#323639',
    margin: { l: 70, r: 30, t: 40, b: 60 },
  };
  Plotly.newPlot(fsDiv, result.traces, fsLayout, _fullscreenConfig);
  // Make Plotly use the full overlay height
  requestAnimationFrame(() => Plotly.Plots.resize(fsDiv));
}

document.getElementById('btn-fullscreen-close').addEventListener('click', () => {
  const fsDiv = document.getElementById('fullscreen-plot');
  Plotly.purge(fsDiv);
  document.getElementById('fullscreen-overlay').hidden = true;
  _fullscreenTech = null;
});

// Keyboard: Escape closes fullscreen
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !document.getElementById('fullscreen-overlay').hidden) {
    document.getElementById('btn-fullscreen-close').click();
  }
});

// Resize all Plotly charts when the window is resized
// (Plotly's `responsive:true` handles most of this, but a manual trigger
//  is needed for panes that are hidden during a resize event)
window.addEventListener('resize', () => {
  TECHNIQUES.forEach(tech => {
    const div = document.getElementById(PANE_ID(tech) + '-div');
    if (div && div._plotlyInitialized) Plotly.Plots.resize(div);
  });
  const fsDiv = document.getElementById('fullscreen-plot');
  if (fsDiv && _fullscreenTech) Plotly.Plots.resize(fsDiv);
});

// ─────────────────────────────────────────────────────────────────────────────

// ───────────────────────────── Fitting ─────────────────────────────

function renderAlgorithmSelect() {
  const sel = document.getElementById('algorithm-select');
  sel.innerHTML = '';
  (state.algorithms.length ? state.algorithms :
    ['L-BFGS-B', 'Nelder-Mead', 'Differential Evolution', 'Basin-Hopping', 'DREAM (emcee)']
  ).forEach(a => {
    const opt = document.createElement('option');
    opt.value = a; opt.textContent = a;
    sel.appendChild(opt);
  });
  toggleDreamExtra();
}

document.getElementById('algorithm-select').addEventListener('change', toggleDreamExtra);
function toggleDreamExtra() {
  const sel = document.getElementById('algorithm-select');
  document.getElementById('dream-extra').hidden = sel.value !== 'DREAM (emcee)';
}

document.getElementById('btn-run-fit').addEventListener('click', async () => {
  const algorithm = document.getElementById('algorithm-select').value;
  const n_walkers = parseInt(document.getElementById('n-walkers').value, 10) || 32;
  const n_steps = parseInt(document.getElementById('n-steps').value, 10) || 500;
  try {
    await api('/api/fit/start', { method: 'POST', body: { algorithm, n_walkers, n_steps } });
    setFitStatus('running', 'Refining\u2026');
    document.getElementById('fit-log').hidden = false;
    document.getElementById('fit-log').textContent = '';
    state.fitLogLen = 0;
    startFitPolling();
  } catch (err) {
    toast(err.message, 'error');
  }
});

function setFitStatus(kind, text) {
  const el = document.getElementById('fit-status');
  el.className = 'fit-status' + (kind ? ' ' + kind : '');
  el.textContent = text;
}

function startFitPolling() {
  if (state.fitPolling) clearInterval(state.fitPolling);
  state.fitPolling = setInterval(pollFitStatus, 700);
}

async function pollFitStatus() {
  try {
    const data = await api(`/api/fit/status?since=${state.fitLogLen}`);
    if (data.log && data.log.length) {
      const logEl = document.getElementById('fit-log');
      data.log.forEach(line => { logEl.textContent += line + '\n'; });
      logEl.scrollTop = logEl.scrollHeight;
      state.fitLogLen = data.log_len;
    }
    if (data.params) state.params = data.params;
    if (!data.running) {
      clearInterval(state.fitPolling);
      state.fitPolling = null;
      setFitStatus('', 'Done.');
      renderParamTable();
      renderStackDiagram();
      await runPredictForActive();
    }
  } catch (err) {
    clearInterval(state.fitPolling);
    state.fitPolling = null;
    setFitStatus('error', 'Fit error.');
    toast(err.message, 'error');
  }
}

// ───────────────────────────── DataFed modal ─────────────────────────────
// Single-action flow: entering/scanning a Sample ID and hitting "Fetch
// sample" (or Enter) scans the tree AND immediately pulls + loads every
// linked SE/SPR/QCM/XRR/NR experiment in one go. No separate "select then pull"
// step -- the experiment list below is a live status readout, not a form
// the user has to act on a second time.

document.getElementById('btn-open-datafed').addEventListener('click', async () => {
  showModal('modal-datafed');
  document.getElementById('datafed-sample-id').focus();
  try {
    const data = await api('/api/datafed/available');
    if (!data.available) {
      document.getElementById('datafed-tree').innerHTML =
        '<p class="hint" style="color:var(--danger)">DataFed is not configured on the server. Install with <code>pip install datafed</code> and run <code>python -m datafed setup</code> once on the machine running this app.</p>';
    } else {
      document.getElementById('datafed-tree').innerHTML = '';
    }
  } catch (e) { /* ignore */ }
});

async function fetchSample() {
  const sid = document.getElementById('datafed-sample-id').value.trim();
  if (!sid) { toast('Enter a Sample ID first.', 'error'); return; }

  const btn = document.getElementById('btn-datafed-scan');
  btn.disabled = true;
  btn.textContent = 'Fetching\u2026';
  const root = document.getElementById('datafed-tree');
  root.innerHTML = '<p class="hint">Scanning sample and fetching linked data\u2026</p>';
  const logEl = document.getElementById('datafed-log');
  logEl.hidden = false;
  logEl.textContent = '';

  try {
    const data = await api('/api/datafed/fetch', { method: 'POST', body: { sample_id: sid } });
    const tree = data.tree;
    const rows = renderDatafedTree(tree);
    logEl.textContent = (data.log || []).join('\n');

    // If a model JSON was found on the sample root, apply it automatically
    if (data.model_state) {
      applyModelPayload({ loaded: true, ...data.model_state });
      toast('Model JSON loaded from DataFed root.');
      state.lastDatafedSampleId = sid;
    }

    const loadedTechs = Object.keys(data.loaded || {});
    Object.keys(rows).forEach(t => setRowStatus(rows, t, loadedTechs.includes(t) ? 'loaded' : 'failed'));

    Object.entries(data.loaded || {}).forEach(([tech, meta]) => {
      state.expDataMeta[tech] = meta;
      state.techActive[tech] = true;
    });
    if (data.tech_settings) state.techSettings = data.tech_settings;

    if (loadedTechs.length) {
      state.lastDatafedSampleId = sid;
      toast(`Loaded from DataFed: ${loadedTechs.join(', ')}`);
      renderTechniqueList();
      renderPlotGrid();
      await runPredictForActive();
      hideModal('modal-datafed');
    } else {
      toast('No data could be loaded for this sample.', 'error');
    }
  } catch (err) {
    document.getElementById('datafed-log').textContent += `\n[ERROR] ${err.message}`;
    toast(err.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Fetch sample';
  }
}

document.getElementById('btn-datafed-scan').addEventListener('click', fetchSample);
document.getElementById('datafed-sample-id').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { e.preventDefault(); fetchSample(); }
});

document.getElementById('btn-scan-qr').addEventListener('click', () => {
  document.getElementById('qr-file-input').click();
});
document.getElementById('qr-file-input').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  try {
    const data = await api('/api/datafed/qr_decode', { method: 'POST', body: fd });
    document.getElementById('datafed-sample-id').value = data.sample_id;
    toast('Sample ID decoded from QR code.');
    await fetchSample();
  } catch (err) {
    toast(err.message, 'error');
  }
  e.target.value = '';
});

const DF_STATUS_LABEL = { pulling: 'fetching\u2026', loaded: 'loaded', failed: 'failed' };

function setRowStatus(rows, tech, status) {
  const row = rows[tech];
  if (!row) return;
  row.statusEl.textContent = DF_STATUS_LABEL[status] || '';
  row.statusEl.className = 'df-status df-status-' + status;
}

function renderDatafedTree(tree) {
  const root = document.getElementById('datafed-tree');
  root.innerHTML = '';
  const title = document.createElement('div');
  title.className = 'df-sample';
  title.textContent = `${tree.sample_name}  (${tree.sample_id})`;
  root.appendChild(title);

  const rows = {};
  tree.experiments.forEach(exp => {
    const row = document.createElement('div');
    row.className = 'df-exp';
    const tag = document.createElement('span');
    tag.className = 'df-tag';
    const tech = exp.technique || '?';
    tag.textContent = tech;
    tag.style.background = TECH_COLORS[tech] ? TECH_COLORS[tech] + '33' : '#33373d';
    tag.style.color = TECH_COLORS[tech] || '#9aa5b1';
    const name = document.createElement('span');
    name.className = 'df-name';
    name.textContent = exp.name;
    const files = document.createElement('span');
    files.className = 'df-files';
    files.textContent = `${exp.n_files ?? exp.files.length} file(s)`;
    const status = document.createElement('span');
    status.className = 'df-status';
    status.textContent = TECHNIQUES.includes(tech) ? 'queued' : 'not supported';
    row.appendChild(tag);
    row.appendChild(name);
    row.appendChild(files);
    row.appendChild(status);
    root.appendChild(row);
    if (TECHNIQUES.includes(tech)) rows[tech] = { row, statusEl: status };
  });
  return rows;
}

// ───────────────────────────── Modal helpers ─────────────────────────────

function showModal(id) { document.getElementById(id).hidden = false; }
function hideModal(id) { document.getElementById(id).hidden = true; }
document.querySelectorAll('[data-close]').forEach(btn => {
  btn.addEventListener('click', (e) => {
    const overlay = e.target.closest('.modal-overlay');
    if (overlay) overlay.hidden = true;
  });
});
document.querySelectorAll('.modal-overlay').forEach(ov => {
  ov.addEventListener('click', (e) => { if (e.target === ov) ov.hidden = true; });
});

// ───────────────────────────── Master render ─────────────────────────────

function renderAll() {
  const nameEl = document.getElementById('model-name');
  if (state.modelLoaded) {
    nameEl.textContent = state.modelMeta.stack_id || state.modelMeta.filename || 'model';
    nameEl.classList.add('loaded');
    document.getElementById('btn-reset-model').disabled = false;
    document.getElementById('btn-export-model').disabled = false;
    document.getElementById('btn-save-model').disabled = false;
  } else {
    nameEl.textContent = 'No model loaded';
    nameEl.classList.remove('loaded');
    document.getElementById('btn-reset-model').disabled = true;
    document.getElementById('btn-export-model').disabled = true;
    document.getElementById('btn-save-model').disabled = true;
  }
  document.getElementById('btn-apply-substrate').disabled =
    !state.modelLoaded || !document.getElementById('substrate-select').value;

  renderTechniqueList();
  renderWeights();
  renderStackDiagram();
  renderParamTable();
  renderMolecularPanel();
  renderPlotGrid();
  renderAlgorithmSelect();
}

// ───────────────────────────── Init ─────────────────────────────
// The base screen must always render -- whether or not a model is loaded,
// whether or not the server has any data yet, and even if an individual
// startup request fails (e.g. transient network hiccup, cold server). Each
// step below is independently isolated so one failure can't blank the page.

(async function init() {
  try {
    await loadSubstrates();
  } catch (err) {
    console.error('Failed to load substrate list:', err);
    toast('Could not load substrate list (server may still be starting). You can still load a model.', 'error');
  }

  try {
    await loadModelState();
  } catch (err) {
    console.error('Failed to load model state:', err);
    // No model loaded yet is the normal first-run case -- fall through to
    // the empty base screen rather than leaving the page unrendered.
    state.modelLoaded = false;
  }

  // Always render, no matter what happened above -- this is what
  // guarantees the app opens to a usable base screen with "Load model..."
  // and "DataFed..." both available as optional first actions.
  renderAll();
})();