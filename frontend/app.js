// ═══════════════════════════════════════════════════════════════════════════
// QuantumLand — app.js  v2.5
// All UI logic: tabs, upload, predict, training polling, results, charts
// Fully matched to app.py API response format
// ═══════════════════════════════════════════════════════════════════════════

'use strict';

// ── EuroSAT Class Definitions ──────────────────────────────────────────────
const EUROSAT_CLASSES = [
  { id: 'AnnualCrop',             emoji: '🌾', label: 'Annual Crop',        desc: 'Seasonal cropland',                 tags: ['Agricultural', 'Farmland'] },
  { id: 'Forest',                 emoji: '🌲', label: 'Forest',             desc: 'Dense forest / green cover',        tags: ['Vegetation', 'Carbon Sink'] },
  { id: 'HerbaceousVegetation',   emoji: '🌿', label: 'Herbaceous Veg.',   desc: 'Grassland / shrub areas',           tags: ['Vegetation', 'Natural Land'] },
  { id: 'Highway',                emoji: '🛣️',  label: 'Highway',            desc: 'Urban road infrastructure',         tags: ['Urban', 'Transport'] },
  { id: 'Industrial',             emoji: '🏭', label: 'Industrial',         desc: 'Factories / industrial zones',      tags: ['Urban', 'Industry'] },
  { id: 'Pasture',                emoji: '🐄', label: 'Pasture',            desc: 'Grazing land for livestock',        tags: ['Agricultural', 'Rural'] },
  { id: 'PermanentCrop',          emoji: '🍇', label: 'Permanent Crop',     desc: 'Orchards / vineyards',              tags: ['Agricultural', 'Perennial'] },
  { id: 'Residential',            emoji: '🏠', label: 'Residential',        desc: 'Housing / settlement areas',        tags: ['Urban', 'Settlement'] },
  { id: 'River',                  emoji: '🌊', label: 'River',              desc: 'River / stream waterways',          tags: ['Water Body', 'Natural'] },
  { id: 'SeaLake',                emoji: '💧', label: 'Sea / Lake',         desc: 'Open water bodies',                 tags: ['Water Body', 'Natural'] },
];

// Real-world insights per class (shown in insight box after prediction)
const INSIGHTS = {
  AnnualCrop:           { msg: 'Seasonal agricultural activity detected. Land is actively farmed with rotational crops.',                         tags: ['Farming Zone', 'Seasonal Use', 'Food Production'] },
  Forest:               { msg: 'Dense forest cover detected. This area plays a key role in carbon sequestration and biodiversity.',               tags: ['Carbon Sink', 'Biodiversity', 'Green Zone'] },
  HerbaceousVegetation: { msg: 'Natural grassland or shrubland detected. Low-density vegetation typical of rural transition zones.',              tags: ['Natural Land', 'Grazing Potential', 'Rural Zone'] },
  Highway:              { msg: 'Road infrastructure detected. Indicates urban connectivity and potential high-traffic corridors.',                 tags: ['Transport Network', 'Urban Edge', 'Infrastructure'] },
  Industrial:           { msg: 'Industrial facilities detected. Area shows large-scale structures associated with manufacturing.',                 tags: ['Industrial Zone', 'Urban Use', 'High Density'] },
  Pasture:              { msg: 'Open pastureland detected. Suitable for livestock grazing and rural land management.',                            tags: ['Livestock Zone', 'Agricultural', 'Rural'] },
  PermanentCrop:        { msg: 'Permanent crop structures detected — likely orchards, vineyards, or plantations.',                                tags: ['Perennial Farming', 'High-Value Crop', 'Agricultural'] },
  Residential:          { msg: 'Residential settlement detected. Mixed housing patterns indicate human habitation zones.',                        tags: ['Urban Settlement', 'Population Zone', 'Built Area'] },
  River:                { msg: 'Riverine water body detected. Important for freshwater ecology and local climate regulation.',                    tags: ['Water Body', 'Freshwater', 'Ecological Corridor'] },
  SeaLake:              { msg: 'Open water body detected — sea or lake surface. Key resource for climate and aquatic ecosystems.',                tags: ['Water Resource', 'Aquatic Zone', 'Climate Regulator'] },
};

// ── App State ──────────────────────────────────────────────────────────────
const state = {
  uploadedFile:              null,
  predictionMode:            'pretrained',   // 'pretrained' | 'custom'
  selectedModelId:           null,           // id of chosen user-trained model
  classMode:                 'binary',       // 'binary' | 'multi'
  selectedClasses:           [],
  isTraining:                false,
  trainingResults:           null,
  predictionHistory:         [],             // last 5 predictions
  // Chart instances
  lossChartInstance:         null,
  accuracyChartInstance:     null,
  lossResultsChartInstance:  null,
  confidenceChartInstance:   null,
  activeCMModel:             'svm',
};

// ── DOM helpers ────────────────────────────────────────────────────────────
const $  = id  => document.getElementById(id);
const $$ = sel => document.querySelectorAll(sel);

// ══════════════════════════════════════════════════════════════════════════════
// INIT
// ══════════════════════════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initUpload();
  initModeToggle();
  initPredictBtn();
  initClassSelector();
  initConfigSliders();
  initTrainBtn();
  initStopBtn();
  initCMTabs();
  buildAboutLegend();
  updateEstimatedTime();
  setStatus('ready', 'System Ready');
});

// ══════════════════════════════════════════════════════════════════════════════
// TABS
// ══════════════════════════════════════════════════════════════════════════════
function initTabs() {
  $$('.nav-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab;
      $$('.nav-btn').forEach(b => b.classList.remove('active'));
      $$('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      $(`tab-${tab}`).classList.add('active');
      if (tab === 'results') renderResultsTab();
    });
  });

  // "View Full Results" button in training done panel
  const navBtn = $('navResultsBtn');
  if (navBtn) {
    navBtn.addEventListener('click', () => {
      $$('.nav-btn').forEach(b => b.classList.remove('active'));
      $$('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelector('[data-tab="results"]').classList.add('active');
      $('tab-results').classList.add('active');
      renderResultsTab();
    });
  }
}

// ══════════════════════════════════════════════════════════════════════════════
// IMAGE UPLOAD
// ══════════════════════════════════════════════════════════════════════════════
function initUpload() {
  const zone      = $('uploadZone');
  const input     = $('fileInput');
  const idle      = $('uploadIdle');
  const preview   = $('uploadPreview');
  const img       = $('previewImg');
  const removeBtn = $('removeBtn');

  // Click to open file picker (only when no preview showing)
  zone.addEventListener('click', e => {
    if (e.target.closest('#removeBtn')) return;
    if (!preview.classList.contains('hidden'))  return;
    input.click();
  });

  // Drag & drop
  zone.addEventListener('dragover',  e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', ()  => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) handleFile(file);
    else showToast('warn', '⚠ Please drop an image file.');
  });

  input.addEventListener('change', () => {
    if (input.files[0]) handleFile(input.files[0]);
  });

  removeBtn.addEventListener('click', e => {
    e.stopPropagation();
    clearUpload();
  });

  function handleFile(file) {
    const allowed = ['image/jpeg', 'image/png', 'image/tiff', 'image/tif', 'image/webp'];
    if (!allowed.includes(file.type) && !file.name.match(/\.(jpg|jpeg|png|tif|tiff)$/i)) {
      showToast('error', '❌ Unsupported format. Use JPG, PNG, or TIFF.');
      return;
    }

    state.uploadedFile = file;
    const reader = new FileReader();
    reader.onload = ev => {
      img.src = ev.target.result;
      idle.classList.add('hidden');
      preview.classList.remove('hidden');
      $('predictBtn').disabled = false;

      // Show file info strip
      const strip = $('imgInfoStrip');
      if (strip) {
        strip.classList.remove('hidden');
        $('imgInfoName').textContent = file.name.length > 28 ? file.name.slice(0, 25) + '…' : file.name;
        $('imgInfoSize').textContent = formatBytes(file.size);
      }

      showIdle();
    };
    reader.readAsDataURL(file);
  }

  function clearUpload() {
    state.uploadedFile = null;
    input.value = '';
    img.src = '';
    idle.classList.remove('hidden');
    preview.classList.add('hidden');
    $('predictBtn').disabled = true;
    const strip = $('imgInfoStrip');
    if (strip) strip.classList.add('hidden');
    showIdle();
  }
}

function formatBytes(bytes) {
  if (bytes < 1024)       return bytes + ' B';
  if (bytes < 1048576)    return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / 1048576).toFixed(1) + ' MB';
}

// ══════════════════════════════════════════════════════════════════════════════
// PREDICTION MODE TOGGLE
// ══════════════════════════════════════════════════════════════════════════════
function initModeToggle() {
  $$('.mode-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      $$('.mode-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.predictionMode = btn.dataset.mode;

      if (btn.dataset.mode === 'custom') {
        showCustomModelSelector();
      } else {
        hideCustomModelSelector();
      }
    });
  });
}

// ── Custom model selector helpers ─────────────────────────────────────────────

function showCustomModelSelector() {
  const selector = $('customModelSelector');
  if (!selector) return;
  selector.classList.remove('hidden');
  loadUserModels();
}

function hideCustomModelSelector() {
  const selector = $('customModelSelector');
  if (selector) selector.classList.add('hidden');
  state.selectedModelId = null;
}

async function loadUserModels() {
  const loading = $('customModelLoading');
  const empty   = $('customModelEmpty');
  const select  = $('customModelSelect');
  const info    = $('customModelInfo');

  // Reset to loading state
  loading.classList.remove('hidden');
  empty.classList.add('hidden');
  select.classList.add('hidden');
  info.classList.add('hidden');

  try {
    const res  = await fetch('/user_models');
    const data = await res.json();
    const models = data.models || [];

    loading.classList.add('hidden');

    if (models.length === 0) {
      empty.classList.remove('hidden');
      state.selectedModelId = null;
      return;
    }

    // Build <option> elements
    select.innerHTML = models.map(m => {
      const classStr = m.class_names.join(' · ');
      const modeStr  = m.binary_mode ? 'Binary' : 'Multi';
      const dateStr  = m.trained_at ? m.trained_at.replace('T', ' ') : '';
      return `<option value="${m.id}" data-classes="${classStr}" data-mode="${modeStr}" data-date="${dateStr}">
        ${classStr}  [${modeStr}]
      </option>`;
    }).join('');

    select.classList.remove('hidden');

    // Auto-select first model
    updateCustomModelInfo(select, models);
    state.selectedModelId = select.value;

    // Update info panel + state on change
    select.addEventListener('change', () => {
      updateCustomModelInfo(select, models);
      state.selectedModelId = select.value;
    });

  } catch (err) {
    loading.classList.add('hidden');
    empty.classList.remove('hidden');
    empty.innerHTML = '<span class="empty-icon">❌</span> Could not load models. Is the server running?';
    state.selectedModelId = null;
  }
}

function updateCustomModelInfo(select, models) {
  const info     = $('customModelInfo');
  const selected = models.find(m => m.id === select.value);
  if (!selected || !info) return;

  const modeStr = selected.binary_mode ? 'Binary' : 'Multi-class (OvR)';
  const dateStr = selected.trained_at  ? selected.trained_at.replace('T', ' ') : 'Unknown';
  info.innerHTML = `
    <div class="model-info-row"><span class="info-key">Classes</span><span class="info-val">${selected.class_names.join(', ')}</span></div>
    <div class="model-info-row"><span class="info-key">Mode</span><span class="info-val">${modeStr}</span></div>
    <div class="model-info-row"><span class="info-key">Qubits</span><span class="info-val">${selected.n_qubits}</span></div>
    <div class="model-info-row"><span class="info-key">Trained</span><span class="info-val">${dateStr}</span></div>
  `;
  info.classList.remove('hidden');
}

// ══════════════════════════════════════════════════════════════════════════════
// PREDICT
// ══════════════════════════════════════════════════════════════════════════════
function initPredictBtn() {
  $('predictBtn').addEventListener('click', runPrediction);
}

async function runPrediction() {
  if (!state.uploadedFile) return;

  // Guard: custom mode requires a model to be selected
  if (state.predictionMode === 'custom') {
    if (!state.selectedModelId) {
      showToast('warn', '⚠ Select a custom model first, or train one in the Train tab.');
      return;
    }
  }

  showLoading('Uploading image…');
  setStatus('busy', 'Analysing…');
  $('predictBtn').disabled = true;

  // Step-by-step loading messages matched to backend processing
  const STEPS = [
    { id: 'lstep0', msg: 'Uploading image…' },
    { id: 'lstep1', msg: 'Resizing to 32×32 grayscale…' },
    { id: 'lstep2', msg: 'Applying PCA reduction to ' + ($('nQubits') ? $('nQubits').value : '4') + ' components…' },
    { id: 'lstep3', msg: 'Running SVM classifier…' },
    { id: 'lstep4', msg: 'Initialising quantum circuit · AngleEmbedding · Variational layers · PauliZ measurement…' },
    { id: 'lstep5', msg: 'Aggregating results…' },
  ];

  let stepIdx = 0;
  highlightStep(stepIdx);

  const stepInterval = setInterval(() => {
    stepIdx = Math.min(stepIdx + 1, STEPS.length - 1);
    $('loadingStatus').textContent = STEPS[stepIdx].msg;
    highlightStep(stepIdx);
  }, 900);

  // Build form data
  const formData = new FormData();
  formData.append('image', state.uploadedFile);
  formData.append('mode',  state.predictionMode);
  if (state.predictionMode === 'custom' && state.selectedModelId) {
    formData.append('model_id', state.selectedModelId);
  }

  try {
    const response = await fetch('/predict', { method: 'POST', body: formData });

    clearInterval(stepInterval);
    highlightStep(STEPS.length - 1);

    if (!response.ok) {
      const err = await response.json().catch(() => ({ error: 'Server error' }));
      throw new Error(err.error || `Server returned ${response.status}`);
    }

    const data = await response.json();

    if (!data.success) throw new Error(data.error || 'Prediction failed');

    displayResults(data);
    addToHistory(data);
    setStatus('ready', 'Analysis complete');
    showToast('success', '✅ Classification complete!');

  } catch (err) {
    clearInterval(stepInterval);
    showIdle();
    setStatus('error', 'Error');
    showToast('error', '❌ ' + err.message);
  } finally {
    $('predictBtn').disabled = false;
  }
}

function highlightStep(idx) {
  $$('.lstep').forEach((el, i) => {
    el.classList.toggle('active',  i === idx);
    el.classList.toggle('done',    i < idx);
  });
}

// ── Display prediction results ─────────────────────────────────────────────
// Data keys from app.py /predict:
//   { success, svm_label, svm_confidence, qvc_label, qvc_confidence, class_names }
function displayResults(data) {
  const { svm_label, svm_confidence, qvc_label, qvc_confidence } = data;

  // Primary prediction = QVC (quantum is the highlight of the project)
  const primaryLabel = qvc_label || svm_label;
  const classDef     = EUROSAT_CLASSES.find(c => c.id === primaryLabel) || { emoji: '🛰', label: primaryLabel };
  const insight      = INSIGHTS[primaryLabel] || { msg: 'Land use class detected.', tags: [] };

  // Badge
  $('resultIcon').textContent    = classDef.emoji;
  $('resultClass').textContent   = classDef.label;
  $('resultInsight').textContent = classDef.desc;

  // SVM panel
  $('svmClass').textContent = getClassLabel(svm_label);
  $('svmConf').textContent  = svm_confidence != null ? `${svm_confidence.toFixed(1)}% confidence` : '—';
  setTimeout(() => { $('svmBar').style.width = svm_confidence != null ? `${Math.min(svm_confidence, 100)}%` : '0%'; }, 120);

  // QVC panel
  $('qvcClass').textContent = getClassLabel(qvc_label);
  $('qvcConf').textContent  = qvc_confidence != null ? `${qvc_confidence.toFixed(1)}% confidence` : '—';
  setTimeout(() => { $('qvcBar').style.width = qvc_confidence != null ? `${Math.min(qvc_confidence, 100)}%` : '0%'; }, 220);

  // Insight box
  $('insightBody').textContent = insight.msg;
  $('insightTags').innerHTML   = insight.tags.map(t => `<span class="insight-tag">${t}</span>`).join('');

  // Agreement indicator
  const agree = svm_label === qvc_label;
  $('agreementIcon').textContent = agree ? '✓' : '⚠';
  $('agreementText').textContent = agree
    ? 'Both models agree on this classification'
    : `Models disagree — SVM: ${getClassLabel(svm_label)}, QVC: ${getClassLabel(qvc_label)}`;
  $('agreementRow').style.color = agree ? 'var(--accent2)' : 'var(--warn)';

  // Mini confidence doughnut chart
  renderConfidenceMini(svm_confidence, qvc_confidence);

  // Show output
  $('resultsIdle').classList.add('hidden');
  $('resultsLoading').classList.add('hidden');
  $('resultsOutput').classList.remove('hidden');
}

function renderConfidenceMini(svmConf, qvcConf) {
  const ctx = $('confidenceChart');
  if (!ctx) return;
  if (state.confidenceChartInstance) {
    state.confidenceChartInstance.destroy();
    state.confidenceChartInstance = null;
  }
  state.confidenceChartInstance = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['SVM', 'QVC'],
      datasets: [{
        data: [svmConf ?? 0, qvcConf ?? 0],
        backgroundColor: ['rgba(77,166,255,.35)', 'rgba(0,255,157,.3)'],
        borderColor:     ['#4da6ff', '#00ff9d'],
        borderWidth: 2,
      }],
    },
    options: {
      cutout: '65%',
      responsive: true,
      plugins: {
        legend: { labels: { color: '#7aa0c0', font: { family: 'Share Tech Mono', size: 10 } } },
        tooltip: { callbacks: { label: ctx => `${ctx.label}: ${ctx.raw.toFixed(1)}%` } },
      },
    },
  });
}

function getClassLabel(id) {
  if (!id) return '—';
  const c = EUROSAT_CLASSES.find(x => x.id === id);
  return c ? `${c.emoji} ${c.label}` : id;
}

function showIdle() {
  $('resultsIdle').classList.remove('hidden');
  $('resultsLoading').classList.add('hidden');
  $('resultsOutput').classList.add('hidden');
}

function showLoading(msg = 'Processing…') {
  $('loadingStatus').textContent = msg;
  $('resultsIdle').classList.add('hidden');
  $('resultsLoading').classList.remove('hidden');
  $('resultsOutput').classList.add('hidden');
  $$('.lstep').forEach(el => { el.classList.remove('active', 'done'); });
}

// ── Prediction history strip ───────────────────────────────────────────────
function addToHistory(data) {
  const { svm_label, svm_confidence, qvc_label, qvc_confidence } = data;
  const primaryLabel = qvc_label || svm_label;
  const classDef = EUROSAT_CLASSES.find(c => c.id === primaryLabel) || { emoji: '🛰', label: primaryLabel };
  const imgSrc   = $('previewImg').src;

  state.predictionHistory.unshift({
    label:     classDef.label,
    emoji:     classDef.emoji,
    svmConf:   svm_confidence,
    qvcConf:   qvc_confidence,
    img:       imgSrc,
    time:      new Date().toLocaleTimeString(),
  });
  if (state.predictionHistory.length > 5) state.predictionHistory.pop();

  renderHistory();
}

function renderHistory() {
  const section = $('historySection');
  const strip   = $('historyStrip');
  if (!section || !strip) return;
  section.style.display = 'block';

  strip.innerHTML = state.predictionHistory.map((h, i) => `
    <div class="history-item" title="${h.label} · SVM ${h.svmConf?.toFixed(1)}% · QVC ${h.qvcConf?.toFixed(1)}%">
      <img src="${h.img}" alt="" class="history-thumb" />
      <div class="history-info">
        <span class="history-emoji">${h.emoji}</span>
        <span class="history-label">${h.label}</span>
        <span class="history-time">${h.time}</span>
      </div>
    </div>
  `).join('');
}

// ══════════════════════════════════════════════════════════════════════════════
// CLASS SELECTOR (Train Tab)
// ══════════════════════════════════════════════════════════════════════════════
function initClassSelector() {
  const grid = $('classGrid');
  grid.innerHTML = EUROSAT_CLASSES.map(c => `
    <div class="class-item" data-id="${c.id}" title="${c.desc}">
      <div class="class-cb"></div>
      <span class="class-emoji">${c.emoji}</span>
      <span class="class-name">${c.label}</span>
    </div>
  `).join('');

  $$('.class-item').forEach(item => {
    item.addEventListener('click', () => toggleClass(item.dataset.id));
  });

  $('binaryModeBtn').addEventListener('click', () => setClassMode('binary'));
  $('multiModeBtn').addEventListener('click',  () => setClassMode('multi'));
}

function setClassMode(mode) {
  state.classMode       = mode;
  state.selectedClasses = [];

  $('binaryModeBtn').classList.toggle('active', mode === 'binary');
  $('multiModeBtn').classList.toggle('active',  mode === 'multi');

  $('classHint').innerHTML = mode === 'binary'
    ? 'Select exactly <strong>2</strong> classes for binary classification.'
    : 'Select <strong>3–4</strong> classes for multi-class (One-vs-Rest).';

  $$('.class-item').forEach(item => {
    item.classList.remove('selected', 'disabled');
    item.querySelector('.class-cb').classList.remove('checked');
  });

  updateSelectedSummary();
  updateEstimatedTime();
}

function toggleClass(id) {
  const item   = document.querySelector(`.class-item[data-id="${id}"]`);
  const maxSel = state.classMode === 'binary' ? 2 : 4;

  if (state.selectedClasses.includes(id)) {
    state.selectedClasses = state.selectedClasses.filter(c => c !== id);
    item.classList.remove('selected');
    item.querySelector('.class-cb').classList.remove('checked');
  } else {
    if (state.selectedClasses.length >= maxSel) {
      showToast('warn', `⚠ Max ${maxSel} classes for ${state.classMode} mode`);
      return;
    }
    state.selectedClasses.push(id);
    item.classList.add('selected');
    item.querySelector('.class-cb').classList.add('checked');
  }

  const atMax = state.selectedClasses.length >= maxSel;
  $$('.class-item').forEach(el => {
    el.classList.toggle('disabled', atMax && !state.selectedClasses.includes(el.dataset.id));
  });

  updateSelectedSummary();
  updateEstimatedTime();
}

function updateSelectedSummary() {
  $('selectedCount').textContent = state.selectedClasses.length;
}

// ══════════════════════════════════════════════════════════════════════════════
// CONFIG SLIDERS + ESTIMATED TIME
// ══════════════════════════════════════════════════════════════════════════════
function initConfigSliders() {
  [['nQubits','nQubitsVal'], ['nLayers','nLayersVal'], ['nEpochs','nEpochsVal'], ['nImages','nImagesVal']].forEach(([id, valId]) => {
    $(id).addEventListener('input', () => {
      $(valId).textContent = $(id).value;
      updateEstimatedTime();
    });
  });
}

function updateEstimatedTime() {
  const epochs  = parseInt($('nEpochs')?.value  || 20);
  const images  = parseInt($('nImages')?.value  || 50);
  const layers  = parseInt($('nLayers')?.value  || 2);
  const nClass  = state.classMode === 'binary' ? 1 : (state.selectedClasses.length || 3);
  // Rough estimate: ~2s per epoch per class with 50 images
  const estSec  = Math.round(epochs * nClass * layers * (images / 50) * 2);
  const estEl   = $('estTime');
  if (!estEl) return;
  if (estSec < 60)       estEl.textContent = `~${estSec}s`;
  else if (estSec < 3600) estEl.textContent = `~${Math.ceil(estSec/60)} min`;
  else                   estEl.textContent = `~${(estSec/3600).toFixed(1)} hr`;
}

// ══════════════════════════════════════════════════════════════════════════════
// TRAINING
// ══════════════════════════════════════════════════════════════════════════════
function initTrainBtn() {
  $('trainBtn').addEventListener('click', startTraining);
}

function initStopBtn() {
  const btn = $('stopBtn');
  if (btn) btn.addEventListener('click', stopTraining);
}

async function stopTraining() {
  await fetch('/train/stop', { method: 'POST' }).catch(() => {});
  state.isTraining = false;
  $('progressActive').classList.add('hidden');
  $('progressIdle').classList.remove('hidden');
  $('trainBtn').disabled = false;
  setStatus('ready', 'Training stopped');
  showToast('warn', '⏹ Training stopped by user.');
}

async function startTraining() {
  const minClasses = state.classMode === 'binary' ? 2 : 3;
  const maxClasses = state.classMode === 'binary' ? 2 : 4;

  if (state.selectedClasses.length < minClasses) {
    showToast('warn', `⚠ Select at least ${minClasses} classes to start.`);
    return;
  }
  if (state.selectedClasses.length > maxClasses) {
    showToast('warn', `⚠ Max ${maxClasses} classes for ${state.classMode} mode.`);
    return;
  }

  state.isTraining = true;
  $('trainBtn').disabled = true;
  setStatus('busy', 'Training…');

  $('progressIdle').classList.add('hidden');
  $('progressDone').classList.add('hidden');
  $('progressActive').classList.remove('hidden');

  const epochs = parseInt($('nEpochs').value);
  $('epochTotal').textContent = epochs;
  $('epochNum').textContent   = '0';
  $('progressFill').style.width = '0%';
  $('phaseLabel').textContent   = 'Starting…';
  $('currentLoss').textContent  = '—';
  $('bestLoss').textContent     = '—';

  initLossChart(epochs);

  const payload = {
    classes:          state.selectedClasses,
    mode:             state.classMode,          // "binary" | "multi"
    n_qubits:         parseInt($('nQubits').value),
    n_layers:         parseInt($('nLayers').value),
    epochs:           epochs,
    images_per_class: parseInt($('nImages').value),
    learning_rate:    parseFloat($('learningRate').value),
  };

  try {
    const res = await fetch('/train', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(payload),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: 'Training request failed' }));
      throw new Error(err.error || 'Training failed');
    }

    // Start polling /train_status
    await pollTrainingProgress(epochs);

  } catch (err) {
    $('progressActive').classList.add('hidden');
    $('progressIdle').classList.remove('hidden');
    $('trainBtn').disabled  = false;
    state.isTraining        = false;
    setStatus('error', 'Training failed');
    showToast('error', '❌ ' + err.message);
  }
}

// ── Poll /train_status every 1 second ─────────────────────────────────────
// app.py returns: { status, epoch, loss, phase, message, results }
async function pollTrainingProgress(totalEpochs) {
  let lossData = [];
  let bestLoss = Infinity;

  const poll = async () => {
    if (!state.isTraining) return;

    try {
      const res  = await fetch('/train_status');
      const data = await res.json();

      // ── TRAINING IN PROGRESS ──────────────────────────────────────────────
      if (data.status === 'training') {
        const epoch = data.epoch || 0;
        const loss  = data.loss  || 0;
        const phase = data.phase || 'Processing…';

        $('epochNum').textContent       = epoch;
        $('progressFill').style.width   = `${Math.min((epoch / totalEpochs) * 100, 100)}%`;
        $('phaseLabel').textContent     = phase;
        $('currentLoss').textContent    = loss.toFixed(4);
        if (loss > 0 && loss < bestLoss) { bestLoss = loss; $('bestLoss').textContent = bestLoss.toFixed(4); }

        if (loss > 0) { lossData.push(loss); updateLossChart(lossData); }

        setTimeout(poll, 1000);

      // ── COMPLETE ──────────────────────────────────────────────────────────
      } else if (data.status === 'complete') {
        state.isTraining     = false;
        state.trainingResults = data.results;

        $('progressActive').classList.add('hidden');
        $('progressDone').classList.remove('hidden');

        if (data.results) {
          const r = data.results;
          const savedPath = r.run_name
            ? `saved_models/user_trained/${r.run_name}/`
            : 'saved_models/user_trained/';
          $('doneMetrics').innerHTML = `
            <div class="done-metric"><span style="color:var(--svm)">SVM</span> Accuracy: <strong>${(r.svm_acc * 100).toFixed(1)}%</strong>  F1: ${r.svm_f1?.toFixed(3) ?? '—'}</div>
            <div class="done-metric"><span style="color:var(--qvc)">QVC</span> Accuracy: <strong>${(r.qvc_acc * 100).toFixed(1)}%</strong>  F1: ${r.qvc_f1?.toFixed(3) ?? '—'}</div>
            <div class="done-metric">Classes: <strong>${r.class_names?.join(', ') ?? '—'}</strong></div>
            <div class="done-metric">Model saved to <code>${savedPath}</code></div>
            <div class="done-metric" style="color:var(--accent2)">✓ Available in Predict → Custom model selector</div>
          `;
        }

        $('trainBtn').disabled = false;
        setStatus('ready', 'Training complete');
        showToast('success', '✅ Training complete! Model saved and ready for prediction.');

      // ── ERROR ─────────────────────────────────────────────────────────────
      } else if (data.status === 'error') {
        state.isTraining = false;
        $('progressActive').classList.add('hidden');
        $('progressIdle').classList.remove('hidden');
        $('trainBtn').disabled = false;
        setStatus('error', 'Training failed');
        showToast('error', '❌ Training error: ' + (data.message || 'Unknown error'));

      // ── IDLE (not started yet) ─────────────────────────────────────────────
      } else {
        setTimeout(poll, 1500);
      }

    } catch (_) {
      // Network blip — retry
      setTimeout(poll, 2000);
    }
  };

  poll();
}

// ── Live loss chart (during training) ─────────────────────────────────────
function initLossChart(epochs) {
  const ctx = $('lossChart');
  if (!ctx) return;
  if (state.lossChartInstance) { state.lossChartInstance.destroy(); state.lossChartInstance = null; }

  state.lossChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [{
        label:           'QVC Loss',
        data:            [],
        borderColor:     '#00ff9d',
        backgroundColor: 'rgba(0,255,157,.07)',
        tension:         .4,
        pointRadius:     2,
        fill:            true,
      }],
    },
    options: {
      responsive: true,
      animation:  false,
      plugins: { legend: { labels: { color: '#7aa0c0', font: { family: 'Share Tech Mono', size: 10 } } } },
      scales: {
        x: { ticks: { color: '#3d6080', font: { size: 9 } },  grid: { color: '#1a3050' } },
        y: { ticks: { color: '#3d6080', font: { size: 9 } },  grid: { color: '#1a3050' } },
      },
    },
  });
}

function updateLossChart(lossData) {
  const chart = state.lossChartInstance;
  if (!chart) return;
  chart.data.labels              = lossData.map((_, i) => i + 1);
  chart.data.datasets[0].data   = lossData;
  chart.update('none');
}

// ══════════════════════════════════════════════════════════════════════════════
// RESULTS TAB
// ══════════════════════════════════════════════════════════════════════════════
function renderResultsTab() {
  const r = state.trainingResults;

  // Toggle visibility
  const noMsg     = $('noResultsMsg');
  const resGrid   = $('resultsGrid');
  if (!r) {
    if (noMsg)   noMsg.style.display   = 'block';
    if (resGrid) resGrid.style.display = 'none';
    return;
  }
  if (noMsg)   noMsg.style.display   = 'none';
  if (resGrid) resGrid.style.display = 'grid';

  // ── Metrics table ─────────────────────────────────────────────────────────
  // Use querySelectorAll to get SVM and QVC value spans in each row
  const setRow = (rowId, svmVal, qvcVal) => {
    const spans = $$(` #${rowId} span`);
    if (spans[1]) spans[1].textContent = svmVal;
    if (spans[2]) spans[2].textContent = qvcVal;
  };

  setRow('mAccuracy', `${(r.svm_acc * 100).toFixed(1)}%`, `${(r.qvc_acc * 100).toFixed(1)}%`);
  setRow('mF1',       r.svm_f1?.toFixed(4) ?? '—',        r.qvc_f1?.toFixed(4) ?? '—');
  setRow('mTime',     r.svm_time ? `${r.svm_time.toFixed(1)}s` : '—', r.qvc_time ? `${r.qvc_time.toFixed(1)}s` : '—');

  const pcaEl = $('pcaVariance');
  if (pcaEl) pcaEl.textContent = r.pca_variance ? `${r.pca_variance.toFixed(1)}%` : '—';

  // Winner badge
  const badge = $('winnerBadge');
  if (badge) {
    badge.style.display = 'block';
    const winner = r.qvc_acc >= r.svm_acc ? '⚛ QVC wins!' : '🤖 SVM wins!';
    const winnerColor = r.qvc_acc >= r.svm_acc ? 'var(--qvc)' : 'var(--svm)';
    $('winnerText').textContent = winner;
    $('winnerText').style.color = winnerColor;
  }

  renderAccuracyChart(r);
  renderLossResultsChart(r);
  renderConfusionMatrix(state.activeCMModel, r);
}

// ── Accuracy bar chart ────────────────────────────────────────────────────
function renderAccuracyChart(r) {
  const ctx = $('accuracyChart');
  if (!ctx) return;
  if (state.accuracyChartInstance) { state.accuracyChartInstance.destroy(); }

  state.accuracyChartInstance = new Chart(ctx, {
    type: 'bar',
    data: {
      labels:   ['Classical SVM', 'Quantum QVC'],
      datasets: [{
        data:            [r.svm_acc * 100, r.qvc_acc * 100],
        backgroundColor: ['rgba(77,166,255,.3)', 'rgba(0,255,157,.25)'],
        borderColor:     ['#4da6ff', '#00ff9d'],
        borderWidth:     2,
        borderRadius:    6,
      }],
    },
    options: {
      responsive: true,
      plugins: {
        legend:  { display: false },
        tooltip: { callbacks: { label: ctx => `${ctx.raw.toFixed(1)}%` } },
      },
      scales: {
        x: { ticks: { color: '#7aa0c0', font: { family: 'Share Tech Mono', size: 10 } }, grid: { color: '#1a3050' } },
        y: { min: 0, max: 100, ticks: { color: '#7aa0c0', font: { size: 9 }, callback: v => `${v}%` }, grid: { color: '#1a3050' } },
      },
    },
  });
}

// ── Loss results chart ────────────────────────────────────────────────────
function renderLossResultsChart(r) {
  const ctx = $('lossChartResults');
  if (!ctx) return;
  if (state.lossResultsChartInstance) { state.lossResultsChartInstance.destroy(); }

  const lossData = r.loss_history || [];
  const isOvR    = Array.isArray(lossData[0]);  // OvR = array of arrays

  const labels   = isOvR ? lossData[0].map((_, i) => i + 1) : lossData.map((_, i) => i + 1);
  const COLORS   = ['#00ff9d', '#4da6ff', '#ff6b35', '#ffb347'];

  const datasets = isOvR
    ? lossData.map((hist, i) => ({
        label:       r.class_names?.[i] || `Class ${i}`,
        data:        hist,
        tension:     .4,
        pointRadius: 1,
        borderColor: COLORS[i] || '#ccc',
        fill:        false,
      }))
    : [{
        label:           'QVC Loss',
        data:            lossData,
        borderColor:     '#00ff9d',
        backgroundColor: 'rgba(0,255,157,.07)',
        tension:         .4,
        pointRadius:     1,
        fill:            true,
      }];

  state.lossResultsChartInstance = new Chart(ctx, {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: '#7aa0c0', font: { family: 'Share Tech Mono', size: 10 } } } },
      scales: {
        x: { ticks: { color: '#3d6080', font: { size: 9 } }, grid: { color: '#1a3050' } },
        y: { ticks: { color: '#3d6080', font: { size: 9 } }, grid: { color: '#1a3050' } },
      },
    },
  });
}

// ── Confusion matrix tabs ─────────────────────────────────────────────────
function initCMTabs() {
  $$('.cm-tab').forEach(btn => {
    btn.addEventListener('click', () => {
      $$('.cm-tab').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.activeCMModel = btn.dataset.cm;
      if (state.trainingResults) renderConfusionMatrix(state.activeCMModel, state.trainingResults);
    });
  });
}

// ── Confusion matrix renderer ─────────────────────────────────────────────
// r.svm_cm and r.qvc_cm are 2D arrays from app.py (confusion_matrix(...).tolist())
function renderConfusionMatrix(modelKey, r) {
  const container  = $('cmContainer');
  const cmData     = modelKey === 'svm' ? r.svm_cm : r.qvc_cm;
  const classNames = r.class_names || [];

  if (!cmData || !cmData.length) {
    container.innerHTML = '<p class="cm-empty">No confusion matrix data.</p>';
    return;
  }

  const n      = classNames.length;
  const maxVal = Math.max(...cmData.flat(), 1);

  let html = `<div class="cm-grid" style="grid-template-columns: 60px ${'60px '.repeat(n).trim()}">`;

  // Top-left blank + column headers
  html += `<div class="cm-cell cm-header-cell cm-corner">Pred→</div>`;
  classNames.forEach(name => {
    html += `<div class="cm-cell cm-header-cell" title="${name}">${name.slice(0, 5)}</div>`;
  });

  // Data rows: row header + cells
  cmData.forEach((row, ri) => {
    html += `<div class="cm-cell cm-header-cell" title="${classNames[ri]}">${classNames[ri].slice(0, 5)}</div>`;
    row.forEach((val, ci) => {
      const intensity = val / maxVal;
      const isDiag    = ri === ci;
      const bg        = isDiag
        ? `rgba(0,255,157,${0.15 + intensity * 0.7})`
        : `rgba(255,107,53,${intensity * 0.55})`;
      const textColor = intensity > 0.3 ? '#fff' : 'var(--text3)';
      html += `<div class="cm-cell" style="background:${bg};color:${textColor}" title="True: ${classNames[ri]}, Pred: ${classNames[ci]}">${val}</div>`;
    });
  });

  html += '</div>';

  // Accuracy annotation
  const correctTotal = cmData.reduce((sum, row, i) => sum + row[i], 0);
  const grandTotal   = cmData.flat().reduce((a, b) => a + b, 0);
  const acc          = grandTotal > 0 ? ((correctTotal / grandTotal) * 100).toFixed(1) : '—';
  html += `<div class="cm-accuracy">Accuracy from matrix: <strong>${acc}%</strong></div>`;

  container.innerHTML = html;
}

// ══════════════════════════════════════════════════════════════════════════════
// ABOUT TAB — Class Legend
// ══════════════════════════════════════════════════════════════════════════════
function buildAboutLegend() {
  const container = $('classLegend');
  if (!container) return;
  container.innerHTML = EUROSAT_CLASSES.map(c => `
    <div class="legend-row">
      <span class="legend-emoji">${c.emoji}</span>
      <span class="legend-name">${c.label}</span>
      <span class="legend-desc">${c.desc}</span>
    </div>
  `).join('');
}

// ══════════════════════════════════════════════════════════════════════════════
// STATUS BAR
// ══════════════════════════════════════════════════════════════════════════════
function setStatus(type, msg) {
  const dot  = $('statusDot');
  const text = $('statusText');
  dot.className  = 'status-dot' + (type !== 'ready' ? ` ${type}` : '');
  text.textContent = msg;
}

// ══════════════════════════════════════════════════════════════════════════════
// TOAST NOTIFICATIONS
// ══════════════════════════════════════════════════════════════════════════════
function showToast(type, message, duration = 4500) {
  const container = $('toastContainer');
  const toast     = document.createElement('div');
  toast.className   = `toast ${type}`;
  toast.textContent = message;
  container.appendChild(toast);

  // Animate out after duration
  setTimeout(() => {
    toast.style.opacity   = '0';
    toast.style.transform = 'translateX(30px)';
    toast.style.transition = 'all .35s ease';
    setTimeout(() => toast.remove(), 380);
  }, duration);
}