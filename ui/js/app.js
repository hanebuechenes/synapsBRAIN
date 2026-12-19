
const FIELD_HELP = {
  generator_bars: 'Erlaubte Taktlängen für neue Patterns (2–64). Höhere Werte kosten mehr RAM/CPU.',
  max_generated_per_cycle: 'Max. neu erzeugte Loops pro Kurationszyklus.',
  min_per_bucket: 'Mindestanzahl Loops pro Rolle/Bucket vor aggressivem Pruning.',
  prune_low_energy_below: 'Untergrenze für energy_score (0.0–1.0), darunter wird aussortiert.',
  promote_pool_limit: 'Wie viele Kandidaten aus pattern_candidates pro Lauf geprüft werden.',
  promote_top_k: 'Max. Anzahl Kandidaten, die pro Lauf in loops übernommen werden.',
  promote_min_score: 'Mindest-Score für die Promotion in loops.',
  loop_duration_scale: 'JSON-Faktoren für Pattern-Längen je Rolle.',
  keep_top: 'Anzahl behaltener Top-WAVs (0 = keine).',
  min_keep_reward: 'Mindest-Reward, ab dem WAVs behalten werden.',
  keep_per_role: '0 = Top-N gesamt, 1 = Top-N je Rolle.',
  keep_decisions: 'Retention-Limit für brain_decisions (schützt DB/WAL).',
  batch_iterations: 'Iterationen pro Self-Play-/WAV-Batch.',
  pattern_batch_size: 'Batch-Größe für synapsbrain-pattern-worker.',
  pattern_interval_sec: 'Pause in Sekunden zwischen Pattern-Worker-Batches.',
  loop_sleep_sec: 'Pause in Sekunden zwischen WAV-Worker-Zyklen.',
  selector_pool_size: 'Pool-Größe für den Loop-Selektor.',
  selector_query_limit: 'Max. SQL-Treffer für Kandidaten-/Loop-Abfragen.',
  quarantine_threshold: 'Anzahl Fehler bis ein DSP-.so-Modul in Quarantäne geht.',
  quarantine_cooldown_sec: 'Cooldown in Sekunden vor erneutem Test eines Moduls.',
  exploration_weight: 'Gewichtung für Exploration neuer Varianten/Module.',
  new_module_bonus: 'Bonus für selten genutzte oder neue DSP-Module.',
};

function fieldLabel(key, text, inputHtml) {
  const tip = FIELD_HELP[key] || text;
  const id = `hp_${key}_${Math.random().toString(36).slice(2, 7)}`;
  return `
    <label title="${tip.replace(/"/g, '&quot;')}">
      <span class="lbl-row"><span>${text}</span><button type="button" class="help-btn" data-hp="${id}" title="${tip.replace(/"/g, '&quot;')}">?</button></span>
      ${inputHtml}
      <span id="${id}" class="help-pop" style="display:none;">${tip}</span>
    </label>
  `;
}

function bindHelpPopovers(root) {
  root.querySelectorAll('[data-hp]').forEach(btn => {
    btn.addEventListener('click', (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      const pop = root.getElementById ? root.getElementById(btn.dataset.hp) : document.getElementById(btn.dataset.hp);
      if (pop) pop.style.display = pop.style.display === 'none' ? 'block' : 'none';
    });
  });
}

const state = {
  tab: location.hash.replace('#', '') || 'overview',
  status: null,
  workers: [],
  dropins: {},
  config: null,
  loops: [],
  wavs: [],
  modules: [],
  plugins: [],
  trackProfiles: [],
  tensorData: null,
  interlockData: null,
  bundleData: null,
  activeLogUnit: 'synapsbrain-pattern-worker.service',
  logLines: 150,
  logPaused: false,
  logText: '',
  loopFilter: { type: '', style: '', bars: '' },
};

async function api(path, opts = {}) {
  const res = await fetch(path, { cache: 'no-store', ...opts });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function renderOverview(root) {
  const s = state.status || {};
  const types = Object.entries(s.loops_by_type || {}).map(([k, v]) => `<span class="pill">${k}: ${v}</span>`).join('');
  const bars = Object.entries(s.loops_by_bars || {}).map(([k, v]) => `<span class="pill">${k} bars: ${v}</span>`).join('');
  const cand = Object.entries(s.pattern_candidates_by_status || {}).map(([k, v]) => `<span class="pill">${k}: ${v}</span>`).join('');
  root.innerHTML = `
    <div class="grid-4">
      <div class="card"><div class="muted">DB Loops</div><div class="kpi">${s.loops_total ?? 0}</div></div>
      <div class="card"><div class="muted">DB / WAL (MB)</div><div class="kpi">${s.db_mb ?? 0} / ${s.wal_mb ?? 0}</div></div>
      <div class="card"><div class="muted">Kandidaten</div><div class="kpi">${s.pattern_candidates_total ?? 0}</div></div>
      <div class="card"><div class="muted">WAV-Evals</div><div class="kpi">${s.wav_evaluations ?? 0}</div></div>
    </div>
    <div class="grid-2">
      <div class="card"><h3>Loops nach Typ</h3>${types || '<span class="muted">–</span>'}</div>
      <div class="card"><h3>Loops nach Taktlänge (Bars)</h3>${bars || '<span class="muted">–</span>'}</div>
    </div>
    <div class="card"><h3>Kandidaten-Status</h3>${cand || '<span class="muted">–</span>'}</div>
  `;
}

function renderWorkers(root) {
  const c = state.config || {};
  const services = (state.workers || []).filter(w => w.kind === 'service');
  const timers = (state.workers || []).filter(w => w.kind === 'timer');

  const unitCard = (w) => `
    <div class="card">
      <h3>${w.unit}</h3>
      <div><span class="pill ${w.active === 'active' ? 'ok' : 'off'}">${w.active} (${w.substate})</span> <span class="muted">PID ${w.pid}</span></div>
      <div class="muted" style="font-size:11px;margin-top:8px;word-break:break-all;">${w.exec_start || ''}</div>
      <div class="row-actions">
        <button class="btn primary" data-act="restart" data-unit="${w.unit}">Restart</button>
        <button class="btn" data-act="start" data-unit="${w.unit}">Start</button>
        <button class="btn danger" data-act="stop" data-unit="${w.unit}">Stop</button>
        <button class="btn" data-log="${w.unit}">Logs</button>
      </div>
    </div>
  `;

  const dropinEntries = Object.entries(state.dropins || {});
  const dropinHtml = dropinEntries.length
    ? dropinEntries.map(([fp, txt]) => `<div style="margin-bottom:10px;"><div class="muted" style="font-size:11px;">${fp}</div><pre class="logs" style="max-height:180px;">${txt}</pre></div>`).join('')
    : '<span class="muted">Keine Drop-Ins gefunden.</span>';

  root.innerHTML = `
    <h3 style="margin:0 0 8px;">Services (${services.length})</h3>
    <div class="grid-2">${services.map(unitCard).join('')}</div>
    <h3 style="margin:14px 0 8px;">Timer (${timers.length})</h3>
    <div class="grid-2">${timers.map(unitCard).join('')}</div>
    <div class="card" style="margin-bottom:14px;">
      <h3>Worker Drop-In Tuning (Systemd)</h3>
      <div class="form-grid">
        <label>WAV iterations<input id="wt_iter" type="number" value="${c.batch_iterations ?? 96}"></label>
        <label>WAV keep_top<input id="wt_top" type="number" value="${c.keep_top ?? 250}"></label>
        <label>WAV keep_decisions<input id="wt_dec" type="number" value="${c.keep_decisions ?? 10000}"></label>
        <label>WAV sleep_sec<input id="wt_sleep" type="number" step="0.05" value="${c.loop_sleep_sec ?? 0.35}"></label>
        <label>Pattern batch_size<input id="wt_pbatch" type="number" value="${c.pattern_batch_size ?? 400}"></label>
        <label>Pattern interval_sec<input id="wt_pint" type="number" step="0.25" value="${c.pattern_interval_sec ?? 2.0}"></label>
      </div>
      <div class="row-actions">
        <button class="btn primary" id="btnSaveTuningWav">Speichern &amp; WAV-Worker Restart</button>
        <button class="btn" id="btnSaveTuningBoth">Speichern &amp; Beide Restart</button>
        <span id="wtMsg" class="muted" style="font-size:12px;"></span>
      </div>
    </div>
    <div class="card" style="margin-bottom:14px;">
      <h3>Aktive Drop-Ins (Inspektor)</h3>
      ${dropinHtml}
    </div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <h3 style="margin:0;">Unit-Logs · ${state.activeLogUnit}</h3>
        <div class="tabs">
          ${(state.workers || []).map(w => `<button data-log="${w.unit}" class="${state.activeLogUnit === w.unit ? 'active' : ''}">${w.unit.replace(/\.(service|timer)$/,'')}</button>`).join('')}
          <button id="btnTogglePause">${state.logPaused ? 'Fortsetzen' : 'Pause'}</button>
        </div>
      </div>
      <pre class="logs">${state.logText || 'Keine Logs geladen.'}</pre>
    </div>
  `;

  root.querySelectorAll('[data-act]').forEach(btn => btn.addEventListener('click', async () => {
    await api(`/api/workers/${encodeURIComponent(btn.dataset.unit)}/${btn.dataset.act}`, { method: 'POST' });
    await refreshAll();
  }));
  root.querySelectorAll('[data-log]').forEach(btn => btn.addEventListener('click', async () => {
    state.activeLogUnit = btn.dataset.log;
    await loadLogs();
    render();
  }));
  root.querySelector('#btnTogglePause')?.addEventListener('click', () => {
    state.logPaused = !state.logPaused;
    render();
  });

  const saveTuning = async (restartPattern) => {
    const payload = {
      iterations: Number(document.getElementById('wt_iter').value),
      keep_top: Number(document.getElementById('wt_top').value),
      keep_decisions: Number(document.getElementById('wt_dec').value),
      sleep_sec: Number(document.getElementById('wt_sleep').value),
      pattern_batch_size: Number(document.getElementById('wt_pbatch').value),
      pattern_interval_sec: Number(document.getElementById('wt_pint').value),
      restart: true,
      restart_pattern: restartPattern,
    };
    await api('/api/workers/tuning', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    document.getElementById('wtMsg').textContent = 'Drop-Ins aktualisiert.';
    await refreshAll();
  };
  root.querySelector('#btnSaveTuningWav')?.addEventListener('click', () => saveTuning(false));
  root.querySelector('#btnSaveTuningBoth')?.addEventListener('click', () => saveTuning(true));
}


window.toggleLaneLock = async function(bundleId, laneId, nextLocked) {
  await api('/api/track/automation/flags', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ bundle_id: bundleId, lane_id: laneId, locked: !!nextLocked })
  });
  if (typeof loadLoops === 'function') await loadLoops();
};

window.toggleLaneMute = async function(bundleId, laneId, nextEnabled) {
  await api('/api/track/automation/flags', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ bundle_id: bundleId, lane_id: laneId, enabled: !!nextEnabled })
  });
  if (typeof loadLoops === 'function') await loadLoops();
};

function renderAutomationLanes(loopObj) {
  const auto = loopObj && loopObj.automation;
  const subs = (auto && auto.sub_tracks) || [];
  if (!subs.length) return '';
  const bid = String(auto.bundle_id || '');
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  return '<div class="auto-lanes" style="display:flex;flex-wrap:wrap;gap:4px;margin-top:4px;">' + subs.map(s => {
    const lid = String(s.lane_id || '');
    const role = esc(s.track_role || '');
    const locked = !!s.locked;
    const enabled = s.enabled !== false;
    const fb = s.latest_feedback ? `fb:${esc(s.latest_feedback.score ?? s.latest_feedback.status ?? 'ok')}` : (enabled ? 'on' : 'muted');
    return `<span class="pill" style="border-color:${locked ? '#f59e0b' : '#334155'};">` +
      `${esc(lid)} <span class="muted">[${role} · ${fb}]</span> ` +
      `<button class="btn" type="button" onclick="toggleLaneLock('${esc(bid)}','${esc(lid)}',${!locked})">${locked ? 'unlock' : 'lock'}</button>` +
      `<button class="btn" type="button" onclick="toggleLaneMute('${esc(bid)}','${esc(lid)}',${!enabled})">${enabled ? 'mute' : 'unmute'}</button>` +
      `</span>`;
  }).join('') + '</div>';
}

function renderLoops(root) {
  const c = state.config || {};
  const activeBars = new Set((c.generator_bars || [2, 4, 8, 16, 32, 64]).map(Number));
  const f = state.loopFilter;
  const rows = (state.loops || []).map(l =>
    `<tr><td>${l.id}</td><td>${l.name || ''}</td><td>${l.loop_type}</td><td>${l.style}</td><td>${l.bpm ?? ''}</td><td>${l.bars}</td><td>${Number(l.energy_score || 0).toFixed(3)}${renderAutomationLanes(l)}</td></tr>`
  ).join('');

  root.innerHTML = `
    <div class="card" style="margin-bottom:14px;">
      <h3>Generator-Bars &amp; Kurations-Pipeline</h3>
      <div style="display:flex;gap:14px;flex-wrap:wrap;margin-bottom:12px;">
        ${[2, 4, 8, 16, 32, 64].map(b => `<label style="flex-direction:row;align-items:center;gap:6px;"><input type="checkbox" class="bar-cb" value="${b}" ${activeBars.has(b) ? 'checked' : ''}>${b}</label>`).join('')}
      </div>
      <div class="form-grid">
        ${fieldLabel('max_generated_per_cycle', 'max_generated_per_cycle', `<input id="l_maxgen" type="number" value="${c.max_generated_per_cycle ?? 6}">`)}
        <label>min_per_bucket<input id="l_bucket" type="number" value="${c.min_per_bucket ?? 3}"></label>
        ${fieldLabel('prune_low_energy_below', 'prune_low_energy_below', `<input id="l_prune" type="number" step="0.01" value="${c.prune_low_energy_below ?? 0.08}">`)}
        <label>promote_pool_limit<input id="l_ppool" type="number" value="${c.promote_pool_limit ?? 100}"></label>
        <label>promote_top_k<input id="l_ptop" type="number" value="${c.promote_top_k ?? 10}"></label>
        <label>promote_min_score<input id="l_pmin" type="number" step="0.01" value="${c.promote_min_score ?? 0}"></label>
        <label style="flex-direction:row;align-items:center;gap:6px;"><input id="l_pen" type="checkbox" ${c.promote_enabled ? 'checked' : ''}>promote_enabled</label>
      </div>
      <label style="margin-top:10px;">loop_duration_scale (JSON)<input id="l_scale" type="text" value='${JSON.stringify(c.loop_duration_scale || {})}'></label>
      <div class="row-actions"><button class="btn primary" id="btnSaveLoopsCfg">Speichern</button><span id="loopsMsg" class="muted"></span></div>
    </div>
    <div class="card">
      <h3>Loop-Pool</h3>
      <div class="form-grid" style="margin-bottom:10px;">
        <label>Typ<input id="f_type" value="${f.type}" placeholder="melody, rhythm..."></label>
        <label>Stil<input id="f_style" value="${f.style}" placeholder="deep_techno..."></label>
        <label>Bars<input id="f_bars" value="${f.bars}" placeholder="2,4,8,16,32,64"></label>
        <button class="btn" id="btnFilterLoops">Filtern</button>
      </div>
      <div style="overflow:auto;max-height:380px;">
        <table style="width:100%;border-collapse:collapse;font-size:12px;">
          <thead><tr><th>ID</th><th>Name</th><th>Typ</th><th>Stil</th><th>BPM</th><th>Bars</th><th>Energy</th></tr></thead>
          <tbody>${rows || '<tr><td colspan="7" class="muted">Keine Loops</td></tr>'}</tbody>
        </table>
      </div>
    </div>
  `;


  const plHtml = (state.plugins || []).map(pl => `<span class="pill">${pl.name} (${pl.kind})</span>`).join('');
  root.insertAdjacentHTML('beforeend', `<div class="card" style="margin-top:14px;"><h3>Generator-Plugins (${(state.plugins || []).length})</h3>${plHtml || '<span class="muted">Keine Plugins geladen</span>'}</div>`);


      const td = state.tensorData || { tensors: [], qd_cells: [], experiments: [] };
      const expRows = (td.experiments || []).map(e => `<tr><td>${e.experiment_id}</td><td>${e.samples}</td><td>${e.avg_score}</td><td>${e.avg_delta}</td></tr>`).join('');
      const qdRows = (td.qd_cells || []).slice(0, 25).map(q => `<tr><td>${q.cell_key}</td><td>${q.role}</td><td>${q.bars}</td><td>${q.style_primary}</td><td>${Number(q.qd_score||0).toFixed(3)}</td><td>${Number(q.novelty_score||0).toFixed(3)}</td></tr>`).join('');
      root.insertAdjacentHTML('beforeend', `
        <div class="card" style="margin-top:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
            <h3 style="margin:0;">Tensor-Labor v2 · Shadow-Experimente &amp; QD-Archive</h3>
            <button class="btn primary" id="btnBackfillTensors">Tensoren &amp; QD berechnen (300)</button>
          </div>
          <div class="grid-2">
            <div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>Hypothese</th><th>N</th><th>Avg</th><th>Delta</th></tr></thead><tbody>${expRows || '<tr><td colspan="4" class="muted">Noch keine Läufe</td></tr>'}</tbody></table></div>
            <div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>Zelle</th><th>Rolle</th><th>Bars</th><th>Stil</th><th>QD</th><th>Novelty</th></tr></thead><tbody>${qdRows || '<tr><td colspan="6" class="muted">Leer</td></tr>'}</tbody></table></div>
          </div>
        </div>
      `);
      root.querySelector('#btnBackfillTensors')?.addEventListener('click', async () => {
        await api('/api/tensors/backfill', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ limit: 300 }) });
        await refreshAll();
      });
    

      const il = state.interlockData || { links: [], control_loops: [] };
      const linkRows = (il.links || []).slice(0, 25).map(l => `<tr><td>${l.src_loop_id} → ${l.dst_loop_id}</td><td>${l.relation}</td><td>${l.lag_steps}</td><td>${Number(l.compat_score||0).toFixed(3)}</td><td>${Number(l.transfer_entropy||0).toFixed(3)}</td><td>${Number(l.masking_penalty||0).toFixed(3)}</td></tr>`).join('');
      const ctrlRows = (il.control_loops || []).map(c => `<tr><td>${c.name}</td><td>${c.control_type}</td><td>${c.target_param}</td><td>${c.bars}</td><td>${c.polarity}</td></tr>`).join('');
      root.insertAdjacentHTML('beforeend', `
        <div class="card" style="margin-top:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
            <h3 style="margin:0;">Drum-Interlock &amp; Control-Loops (v2)</h3>
            <button class="btn primary" id="btnRunInterlock">Interlock-Matching starten</button>
          </div>
          <div class="grid-2">
            <div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>Paar</th><th>Typ</th><th>Lag</th><th>Match</th><th>TE</th><th>Mask</th></tr></thead><tbody>${linkRows || '<tr><td colspan="6" class="muted">Noch keine Matches</td></tr>'}</tbody></table></div>
            <div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>Control-Loop</th><th>Typ</th><th>Ziel</th><th>Bars</th><th>Polarität</th></tr></thead><tbody>${ctrlRows || '<tr><td colspan="5" class="muted">Leer</td></tr>'}</tbody></table></div>
          </div>
        </div>
      `);
      root.querySelector('#btnRunInterlock')?.addEventListener('click', async () => {
        await api('/api/interlock/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ limit_loops: 160 }) });
        await refreshAll();
      });
    

      const bd = state.bundleData || { bundles: [] };
      const bRows = (bd.bundles || []).slice(0, 20).map(b => `<tr><td>${b.name}</td><td>${b.bars}</td><td>${Number(b.bpm||0).toFixed(1)}</td><td>${b.rhythm_loop_id ?? '-'} / ${b.bass_loop_id ?? '-'} / ${b.control_loop_id ?? '-'}</td><td>${Number(b.bundle_score||0).toFixed(3)}</td><td><code>${b.deterministic_hash || '-'}</code></td></tr>`).join('');
      root.insertAdjacentHTML('beforeend', `
        <div class="card" style="margin-top:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
            <h3 style="margin:0;">Arrangement-Bundles &amp; TRACK-Bridge (v1)</h3>
            <button class="btn primary" id="btnSolveBundles">Bundles optimieren (SA)</button>
          </div>
          <div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>Bundle</th><th>Bars</th><th>BPM</th><th>R/B/CV</th><th>Score</th><th>Hash</th></tr></thead><tbody>${bRows || '<tr><td colspan="6" class="muted">Noch keine Bundles</td></tr>'}</tbody></table></div>
        </div>
      `);
      root.querySelector('#btnSolveBundles')?.addEventListener('click', async () => {
        await api('/api/bundles/solve', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ limit_bundles: 24, annealing_steps: 240 }) });
        await refreshAll();
      });
    
  root.querySelector('#btnSaveLoopsCfg')?.addEventListener('click', async () => {
    let scale = c.loop_duration_scale || {};
    try { scale = JSON.parse(document.getElementById('l_scale').value); } catch (_) {}
    const patch = {
      generator_bars: Array.from(root.querySelectorAll('.bar-cb:checked')).map(el => Number(el.value)),
      max_generated_per_cycle: Number(document.getElementById('l_maxgen').value),
      min_per_bucket: Number(document.getElementById('l_bucket').value),
      prune_low_energy_below: Number(document.getElementById('l_prune').value),
      promote_pool_limit: Number(document.getElementById('l_ppool').value),
      promote_top_k: Number(document.getElementById('l_ptop').value),
      promote_min_score: Number(document.getElementById('l_pmin').value),
      promote_enabled: Boolean(document.getElementById('l_pen').checked),
      loop_duration_scale: scale,
    };
    await api('/api/config', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patch) });
    document.getElementById('loopsMsg').textContent = 'Gespeichert.';
    await refreshAll();
  });
  root.querySelector('#btnFilterLoops')?.addEventListener('click', async () => {
    state.loopFilter = {
      type: document.getElementById('f_type').value.trim(),
      style: document.getElementById('f_style').value.trim(),
      bars: document.getElementById('f_bars').value.trim(),
    };
    await loadLoops();
    render();
  });
}

function renderWavs(root) {
  const c = state.config || {};
  const wavRows = (state.wavs || []).map(w =>
    `<tr><td>${w.name}</td><td>${w.size_kb} KB</td><td><audio controls preload="none" src="${w.url}" style="height:28px;"></audio></td></tr>`
  ).join('');
  root.innerHTML = `
    <div class="card" style="margin-bottom:14px;">
      <h3>Loop-Selektor (Kurator → WAV-Generator)</h3>
      <div class="form-grid">
        <label>enabled<select id="ls_en"><option value="1" ${c.loop_selector_enabled ? 'selected' : ''}>1 (an)</option><option value="0" ${!c.loop_selector_enabled ? 'selected' : ''}>0 (aus)</option></select></label>
        <label>type<input id="ls_type" value="${c.loop_selector_type ?? 'auto'}"></label>
        <label>style<input id="ls_style" value="${c.loop_selector_style ?? 'deep_techno'}"></label>
        <label>min_energy<input id="ls_energy" type="number" step="0.01" value="${c.loop_selector_min_energy ?? 0.25}"></label>
        <label>bpm_tol<input id="ls_bpm" type="number" step="0.5" value="${c.loop_selector_bpm_tol ?? 6}"></label>
        <label>mode<select id="ls_mode">${['diverse','top_energy','newest','random'].map(m => `<option ${c.loop_selector_mode===m?'selected':''}>${m}</option>`).join('')}</select></label>
        <label style="flex-direction:row;align-items:center;gap:6px;"><input id="ls_trim" type="checkbox" ${c.trim_trailing_silence_enabled ? 'checked' : ''}>trim_trailing_silence</label>
      </div>
      <div class="row-actions"><button class="btn primary" id="btnSaveLs">Selektor speichern</button><span id="lsMsg" class="muted"></span></div>
    </div>
    <div class="card" style="margin-bottom:14px;">
      <h3>Top-WAVs (${(state.wavs || []).length})</h3>
      <div style="overflow:auto;max-height:360px;"><table style="width:100%;border-collapse:collapse;font-size:12px;"><tbody>${wavRows || '<tr><td class="muted">Keine WAVs</td></tr>'}</tbody></table></div>
    </div>
    <div class="card"><div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;"><h3 style="margin:0;">Module-Registry (${(state.modules || []).length})</h3><button class="btn danger" id="btnClearQuarantine">Quarantäne lösen</button></div><div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>Modul</th><th>Runs</th><th>OK</th><th>Fail</th><th>Avg Reward</th><th>Quarantäne</th><th>Letzter Fehler</th></tr></thead><tbody>${
  (state.modules || []).map(m => `<tr><td>${m.module_name || ''}</td><td>${m.runs ?? 0}</td><td>${m.successes ?? 0}</td><td>${m.failures ?? 0}</td><td>${Number(m.avg_reward || 0).toFixed(3)}</td><td><span class="pill ${m.quarantined ? 'badge-q' : 'ok'}">${m.quarantined ? 'JA' : 'nein'}</span></td><td class="muted">${m.last_error || ''}</td></tr>`).join('') || '<tr><td colspan="7" class="muted">Keine Module</td></tr>'
}</tbody></table></div></div>
  `;
  root.querySelector('#btnClearQuarantine')?.addEventListener('click', async () => { await api('/api/modules/clear-quarantine', { method: 'POST' }); await refreshAll(); });
  root.querySelector('#btnSaveLs')?.addEventListener('click', async () => {
    const patch = {
      loop_selector_enabled: Number(document.getElementById('ls_en').value),
      loop_selector_type: document.getElementById('ls_type').value.trim() || 'auto',
      loop_selector_style: document.getElementById('ls_style').value.trim() || 'deep_techno',
      loop_selector_min_energy: Number(document.getElementById('ls_energy').value),
      loop_selector_bpm_tol: Number(document.getElementById('ls_bpm').value),
      loop_selector_mode: document.getElementById('ls_mode').value,
      trim_trailing_silence_enabled: Boolean(document.getElementById('ls_trim').checked),
    };
    await api('/api/config', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patch) });
    document.getElementById('lsMsg').textContent = 'Gespeichert.';
    await refreshAll();
  });
}

function renderConfig(root) {
  const c = state.config || {};
  root.innerHTML = `
    <div class="card" style="margin-bottom:14px;">
      <h3>admin_config.json (Alle Felder)</h3>
      <div class="form-grid">
        ${fieldLabel('keep_top', 'keep_top', `<input id="c_ktop" type="number" value="${c.keep_top ?? 250}">`)}
        <label>min_keep_reward<input id="c_rew" type="number" step="0.01" value="${c.min_keep_reward ?? 0.5}"></label>
        <label>keep_per_role<input id="c_kpr" type="number" value="${c.keep_per_role ?? 1}"></label>
        ${fieldLabel('keep_decisions', 'keep_decisions', `<input id="c_kdec" type="number" value="${c.keep_decisions ?? 10000}">`)}
        <label>batch_iterations<input id="c_iter" type="number" value="${c.batch_iterations ?? 96}"></label>
        <label>pattern_batch_size<input id="c_pbatch" type="number" value="${c.pattern_batch_size ?? 400}"></label>
        <label>pattern_interval_sec<input id="c_pint" type="number" step="0.25" value="${c.pattern_interval_sec ?? 2.0}"></label>
        <label>loop_sleep_sec<input id="c_sleep" type="number" step="0.05" value="${c.loop_sleep_sec ?? 0.35}"></label>
        <label>selector_pool_size<input id="c_spool" type="number" value="${c.selector_pool_size ?? 32}"></label>
        <label>selector_query_limit<input id="c_slim" type="number" value="${c.selector_query_limit ?? 256}"></label>
        <label>quarantine_threshold<input id="c_qth" type="number" value="${c.quarantine_threshold ?? 3}"></label>
        <label>quarantine_cooldown_sec<input id="c_qcd" type="number" step="10" value="${c.quarantine_cooldown_sec ?? 900}"></label>
        <label>exploration_weight<input id="c_ew" type="number" step="0.05" value="${c.exploration_weight ?? 1.35}"></label>
        <label>new_module_bonus<input id="c_nmb" type="number" step="0.1" value="${c.new_module_bonus ?? 2.5}"></label>
        <label>default_profile<input id="c_prof" type="text" value="${c.default_profile ?? 'deep_techno'}"></label>
        <label>seed_mode<input id="c_seed" type="text" value="${c.seed_mode ?? 'random'}"></label>
        <label>selection_mode<input id="c_sel" type="text" value="${c.selection_mode ?? 'diverse'}"></label>
      </div>
      <div class="row-actions"><button class="btn primary" id="btnSaveCfgForm">Formular speichern</button><span id="cfgMsg" class="muted"></span></div>
    </div>
    
    <div class="card" style="margin-bottom:14px;">
      <h3>DB-Wartung &amp; TRACK-Profile</h3>
      <div class="row-actions">
        <button class="btn" id="btnWalCheckpoint">WAL Checkpoint (RESTART)</button>
        <span id="maintMsg" class="muted"></span>
      </div>
      <div class="tbl-wrap"><table class="data-tbl"><thead><tr><th>Profil</th><th>BPM Min–Max</th><th>Target</th><th>Explore</th><th>Wildcard</th><th>Preset</th></tr></thead><tbody>${
  (state.trackProfiles || []).map(t => `<tr><td>${t.profile_id || ''}</td><td>${t.bpm_min ?? ''}–${t.bpm_max ?? ''}</td><td>${t.bpm_target ?? ''}</td><td>${t.explore_rate ?? ''}</td><td>${t.wildcard_rate ?? ''}</td><td>${t.preserve_preset ? 'ja' : 'nein'}</td></tr>`).join('') || '<tr><td colspan="6" class="muted">Keine Profile</td></tr>'
}</tbody></table></div>
    </div>
    
    <div class="card">
      <h3>Raw JSON</h3>
      <textarea id="cfgRaw" style="width:100%;min-height:260px;background:#050811;color:#e6edf7;border:1px solid var(--border);border-radius:8px;padding:10px;font:inherit;font-size:12px;">${JSON.stringify(c, null, 2)}</textarea>
      <div class="row-actions"><button class="btn" id="btnSaveCfgRaw">JSON speichern</button></div>
    </div>
  `;
  root.querySelector('#btnWalCheckpoint')?.addEventListener('click', async () => { const r = await api('/api/db/checkpoint', { method: 'POST' }); document.getElementById('maintMsg').textContent = JSON.stringify(r.checkpoint); await refreshAll(); });
  root.querySelector('#btnSaveCfgForm')?.addEventListener('click', async () => {
    const patch = {
      keep_top: Number(document.getElementById('c_ktop').value),
      min_keep_reward: Number(document.getElementById('c_rew').value),
      keep_per_role: Number(document.getElementById('c_kpr').value),
      keep_decisions: Number(document.getElementById('c_kdec').value),
      batch_iterations: Number(document.getElementById('c_iter').value),
      pattern_batch_size: Number(document.getElementById('c_pbatch').value),
      pattern_interval_sec: Number(document.getElementById('c_pint').value),
      loop_sleep_sec: Number(document.getElementById('c_sleep').value),
      selector_pool_size: Number(document.getElementById('c_spool').value),
      selector_query_limit: Number(document.getElementById('c_slim').value),
      quarantine_threshold: Number(document.getElementById('c_qth').value),
      quarantine_cooldown_sec: Number(document.getElementById('c_qcd').value),
      exploration_weight: Number(document.getElementById('c_ew').value),
      new_module_bonus: Number(document.getElementById('c_nmb').value),
      default_profile: document.getElementById('c_prof').value.trim() || 'deep_techno',
      seed_mode: document.getElementById('c_seed').value.trim() || 'random',
      selection_mode: document.getElementById('c_sel').value.trim() || 'diverse',
    };
    await api('/api/config', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patch) });
    document.getElementById('cfgMsg').textContent = 'Gespeichert.';
    await refreshAll();
  });
  root.querySelector('#btnSaveCfgRaw')?.addEventListener('click', async () => {
    const parsed = JSON.parse(document.getElementById('cfgRaw').value);
    await api('/api/config', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(parsed) });
    await refreshAll();
  });
}

function render() {
  document.querySelectorAll('#navTabs button').forEach(b => b.classList.toggle('active', b.dataset.tab === state.tab));
  const root = document.getElementById('appRoot');
  if (state.tab === 'workers') renderWorkers(root);
  else if (state.tab === 'loops') renderLoops(root);
  else if (state.tab === 'wavs') renderWavs(root);
  else if (state.tab === 'config') renderConfig(root);
  else renderOverview(root);
  bindHelpPopovers(root);
}

async function loadLogs() {
  const data = await api(`/api/workers/${encodeURIComponent(state.activeLogUnit)}/logs?lines=${state.logLines}`);
  state.logText = data.text || '';
}
async function loadLoops() {
  const q = new URLSearchParams({ ...state.loopFilter, limit: '120' });
  const data = await api(`/api/loops?${q.toString()}`);
  state.loops = data.loops || [];
}
async function refreshAll() {
  const [st, wk, cfg] = await Promise.all([api('/api/status'), api('/api/workers'), api('/api/config')]);
  state.status = st;
  state.workers = wk.workers || [];
  state.dropins = wk.dropins || {};
  state.config = cfg.config || {};
  if (state.tab === 'workers' && !state.logPaused) await loadLogs();
  if (state.tab === 'loops') { const [td, il, bd] = await Promise.all([api('/api/tensors'), api('/api/interlock'), api('/api/bundles')]); state.tensorData = td; state.interlockData = il; state.bundleData = bd; const pl = await api('/api/plugins'); state.plugins = pl.plugins || []; await loadLoops(); }
  if (state.tab === 'config') { const tp = await api('/api/track/profiles'); state.trackProfiles = tp.profiles || []; }
  if (state.tab === 'wavs') {
    const [wv, md, pl] = await Promise.all([api('/api/wavs'), api('/api/modules'), api('/api/plugins')]);
    state.wavs = wv.wavs || [];
    state.modules = md.modules || [];
    state.plugins = pl.plugins || [];
  }
  render();
}

document.querySelectorAll('#navTabs button').forEach(b => b.addEventListener('click', async () => {
  state.tab = b.dataset.tab;
  location.hash = state.tab;
  await refreshAll();
}));
document.getElementById('btnRefreshNow').addEventListener('click', refreshAll);

refreshAll().catch(err => {
  document.getElementById('appRoot').innerHTML = `<div class="card">Fehler: ${err.message}</div>`;
});
setInterval(() => { if (state.tab === 'workers' && !state.logPaused) refreshAll().catch(() => {}); }, 5000);
