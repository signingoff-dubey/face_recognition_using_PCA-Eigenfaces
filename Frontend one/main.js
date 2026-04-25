/* ─────────────────────────────────────────────────────────
   EIGENFACES — main.js
   Handles all API calls, chart rendering, and UI interactions
   ───────────────────────────────────────────────────────── */

const API = '';          // same origin (Flask serves both)
let faceIdx = 0;         // current reconstruction face index
let distChart = null;    // Chart.js instance for distance bar
let screeChart = null;
let accChart   = null;

// ── Chart.js global defaults ──────────────────────────────
Chart.defaults.color           = '#5a5a7a';
Chart.defaults.borderColor     = '#1e1e2e';
Chart.defaults.font.family     = "'IBM Plex Mono', monospace";
Chart.defaults.font.size       = 11;

// ── Helpers ───────────────────────────────────────────────
function b64ToSrc(b64) { return `data:image/png;base64,${b64}`; }

function setPill(state) {
  const p = document.getElementById('status-pill');
  p.className = 'pill pill--' + state;
  const labels = { idle:'No Dataset', loading:'Processing…', ready:'Model Ready' };
  p.textContent = labels[state] || state;
}

function setProgress(pct, label) {
  document.getElementById('progress-fill').style.width = pct + '%';
  document.getElementById('progress-label').textContent = label;
}

function showMain() {
  document.getElementById('stats-strip').style.display = 'flex';
  document.getElementById('main-content').style.display = 'block';
}

// ── Dataset Upload ─────────────────────────────────────────
const uploadZone  = document.getElementById('upload-zone');
const datasetInput = document.getElementById('dataset-input');

uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.style.borderColor = 'var(--accent)'; });
uploadZone.addEventListener('dragleave', () => { uploadZone.style.borderColor = ''; });
uploadZone.addEventListener('drop', e => {
  e.preventDefault();
  uploadZone.style.borderColor = '';
  const file = e.dataTransfer.files[0];
  if (file) handleDatasetUpload(file);
});
datasetInput.addEventListener('change', () => {
  if (datasetInput.files[0]) handleDatasetUpload(datasetInput.files[0]);
});

async function handleDatasetUpload(file) {
  if (!file.name.endsWith('.zip')) {
    alert('Please upload orl_faces.zip');
    return;
  }

  setPill('loading');
  document.getElementById('upload-progress').style.display = 'block';

  // Animate progress bar (fake-ish — backend does the real work)
  const stages = [
    [10, 'Uploading…'],
    [25, 'Extracting dataset…'],
    [45, 'Loading 400 images…'],
    [60, 'Computing mean face…'],
    [75, 'Running Dual PCA…'],
    [88, 'Computing eigenfaces…'],
    [95, 'Projecting faces…'],
  ];
  let si = 0;
  const stageTimer = setInterval(() => {
    if (si < stages.length) { setProgress(...stages[si]); si++; }
  }, 800);

  const fd = new FormData();
  fd.append('file', file);

  try {
    const res  = await fetch(`${API}/api/upload-dataset`, { method:'POST', body:fd });
    const data = await res.json();
    clearInterval(stageTimer);

    if (data.error) { alert(data.error); setPill('idle'); return; }

    setProgress(100, 'Done!');
    setPill('ready');

    // ── Populate stats ──
    document.getElementById('stat-images').textContent   = data.stats.n_images;
    document.getElementById('stat-subjects').textContent = data.stats.n_subjects;
    document.getElementById('stat-k').textContent        = data.stats.k;
    document.getElementById('stat-acc').textContent      = data.stats.accuracy + '%';
    document.getElementById('stat-time').textContent     = data.stats.elapsed + 's';

    // ── Sample grid ──
    const sg = document.getElementById('sample-grid');
    sg.innerHTML = '';
    data.samples.forEach((b64, i) => {
      const img = document.createElement('img');
      img.src   = b64ToSrc(b64);
      img.title = `Subject s${i+1}`;
      sg.appendChild(img);
    });

    // ── Mean face ──
    document.getElementById('mean-face-img').src = b64ToSrc(data.mean_face);

    // ── Eigenface gallery ──
    const eg = document.getElementById('eigenface-grid');
    eg.innerHTML = '';
    data.eigenfaces.forEach((b64, i) => {
      const wrap = document.createElement('div');
      wrap.className = 'eigenface-item';
      const img = document.createElement('img');
      img.src   = b64ToSrc(b64);
      img.title = `Eigenface #${i+1}`;
      const num = document.createElement('div');
      num.className   = 'eigenface-num';
      num.textContent = `#${i+1}`;
      wrap.appendChild(img);
      wrap.appendChild(num);
      eg.appendChild(wrap);
    });

    // ── Scree chart ──
    renderScreeChart(data.scree.x, data.scree.y);

    // ── Accuracy vs k ──
    renderAccChart(data.acc_vs_k.k, data.acc_vs_k.acc);

    // ── Show everything ──
    showMain();

    // ── Load first reconstruction ──
    loadReconstruction(0);

  } catch (e) {
    clearInterval(stageTimer);
    alert('Error: ' + e.message);
    setPill('idle');
  }
}

// ── Charts ────────────────────────────────────────────────

function renderScreeChart(x, y) {
  if (screeChart) screeChart.destroy();
  const ctx = document.getElementById('scree-chart').getContext('2d');
  screeChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: x,
      datasets: [{
        label: 'Cumulative variance (%)',
        data: y,
        borderColor: '#c8f04a',
        backgroundColor: 'rgba(200,240,74,.06)',
        borderWidth: 2,
        pointRadius: 0,
        fill: true,
        tension: .4,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: { label: ctx => `${ctx.parsed.y.toFixed(1)}%` }
        },
        annotation: {},
      },
      scales: {
        x: { title: { display:true, text:'k (eigenfaces)' }, grid: { color:'#1e1e2e' } },
        y: { title: { display:true, text:'Variance Explained (%)' }, min: 0, max: 100,
             grid: { color:'#1e1e2e' } },
      }
    }
  });

  // Draw threshold lines manually as datasets
  const thresholds = [
    { val:80, color:'#f0a04a' },
    { val:90, color:'#f04a4a' },
    { val:95, color:'#b04af0' },
  ];
  thresholds.forEach(t => {
    screeChart.data.datasets.push({
      label: `${t.val}%`,
      data: x.map(() => t.val),
      borderColor: t.color,
      borderWidth: 1,
      borderDash: [4,4],
      pointRadius: 0,
      fill: false,
      tension: 0,
    });
  });
  screeChart.update();
}

function renderAccChart(ks, accs) {
  if (accChart) accChart.destroy();
  const ctx = document.getElementById('acc-chart').getContext('2d');
  accChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: ks,
      datasets: [{
        label: 'Accuracy (%)',
        data: accs,
        borderColor: '#6af0d0',
        backgroundColor: 'rgba(106,240,208,.08)',
        borderWidth: 2,
        pointRadius: 4,
        pointBackgroundColor: '#6af0d0',
        fill: true,
        tension: .3,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display:true, text:'k (eigenfaces)' }, grid: { color:'#1e1e2e' } },
        y: { title: { display:true, text:'Accuracy (%)' }, min:0, max:102,
             grid: { color:'#1e1e2e' } },
      }
    }
  });
}

function renderDistChart(data) {
  if (distChart) distChart.destroy();
  const ctx = document.getElementById('dist-chart').getContext('2d');
  const colors = data.values.map((_, i) =>
    i === data.predicted ? '#c8f04a' : 'rgba(106,240,208,.35)'
  );
  distChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: data.subjects,
      datasets: [{
        label: 'Distance',
        data: data.values,
        backgroundColor: colors,
        borderWidth: 0,
        borderRadius: 2,
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: ctx => `Distance: ${ctx.parsed.y.toFixed(1)}` } }
      },
      scales: {
        x: { grid: { display: false }, ticks: { maxRotation:90, font:{ size:9 } } },
        y: { title: { display:true, text:'Euclidean Distance' }, grid: { color:'#1e1e2e' } },
      }
    }
  });
}

// ── Reconstruction ────────────────────────────────────────

async function loadReconstruction(idx) {
  const strip = document.getElementById('recon-strip');
  strip.innerHTML = '<div class="recon-loading">Loading…</div>';
  try {
    const res  = await fetch(`${API}/api/reconstruct`, {
      method: 'POST',
      headers: { 'Content-Type':'application/json' },
      body: JSON.stringify({ face_idx: idx }),
    });
    const data = await res.json();
    if (data.error) { strip.innerHTML = `<span style="color:var(--muted)">${data.error}</span>`; return; }

    strip.innerHTML = '';

    // Original
    const orig = document.createElement('div');
    orig.className = 'recon-item original';
    orig.innerHTML = `<img src="${b64ToSrc(data.original)}" alt="Original" />
      <div class="recon-item-label">Original</div>`;
    strip.appendChild(orig);

    data.reconstructions.forEach(r => {
      const item = document.createElement('div');
      item.className = 'recon-item';
      item.innerHTML = `<img src="${b64ToSrc(r.img)}" alt="k=${r.k}" />
        <div class="recon-item-label">k = ${r.k}</div>
        <div class="recon-rmse">RMSE ${r.rmse}</div>`;
      strip.appendChild(item);
    });
  } catch (e) {
    strip.innerHTML = `<span style="color:var(--muted)">Error: ${e.message}</span>`;
  }
}

document.getElementById('btn-next-face').addEventListener('click', () => {
  faceIdx++;
  loadReconstruction(faceIdx);
});

// ── Live Recognition ──────────────────────────────────────

const recogZone  = document.getElementById('recog-zone');
const recogInput = document.getElementById('recog-input');
const recogPreview = document.getElementById('recog-preview');
const recogPlaceholder = document.getElementById('recog-placeholder');
const btnRecognize = document.getElementById('btn-recognize');

recogZone.addEventListener('dragover', e => { e.preventDefault(); });
recogZone.addEventListener('drop', e => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file) previewRecogFile(file);
});
recogInput.addEventListener('change', () => {
  if (recogInput.files[0]) previewRecogFile(recogInput.files[0]);
});

function previewRecogFile(file) {
  const reader = new FileReader();
  reader.onload = e => {
    recogPreview.src = e.target.result;
    recogPreview.style.display = 'block';
    recogPlaceholder.style.display = 'none';
    btnRecognize.style.display = 'block';
    // Store file for submission
    recogZone._file = file;
  };
  reader.readAsDataURL(file);
}

btnRecognize.addEventListener('click', async () => {
  const file = recogZone._file;
  if (!file) return;

  btnRecognize.disabled = true;
  btnRecognize.textContent = 'Recognising…';

  const fd = new FormData();
  fd.append('file', file);

  try {
    const res  = await fetch(`${API}/api/recognize`, { method:'POST', body:fd });
    const data = await res.json();

    if (data.error) { alert(data.error); return; }

    // Show result panel
    document.getElementById('result-placeholder').style.display = 'none';
    document.getElementById('result-content').style.display     = 'block';
    document.getElementById('result-subject').textContent       = `Subject s${data.predicted_subject}`;
    document.getElementById('result-dist').textContent          = `Eigenspace distance: ${data.min_distance}`;
    document.getElementById('result-upload-img').src = b64ToSrc(data.uploaded_img);
    document.getElementById('result-match-img').src  = b64ToSrc(data.match_img);

    // Distance chart
    document.getElementById('dist-panel').style.display = 'block';
    renderDistChart(data.distances);

  } catch (e) {
    alert('Recognition error: ' + e.message);
  } finally {
    btnRecognize.disabled = false;
    btnRecognize.textContent = 'Run Recognition →';
  }
});

// ── Check server status on load ───────────────────────────
(async () => {
  try {
    const res  = await fetch(`${API}/api/status`);
    const data = await res.json();
    if (data.loaded) {
      setPill('ready');
    }
  } catch (_) {
    // backend not reachable — that's fine, user hasn't started it yet
  }
})();
