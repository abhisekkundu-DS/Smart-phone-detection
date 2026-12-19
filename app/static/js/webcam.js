/* Minimal webcam capture helper for Live Detection page only. */
(() => {
  const webcam = document.getElementById('webcam');
  const canvas = document.getElementById('overlayCanvas');
  if (!webcam || !canvas) return;

  const ctx = canvas.getContext('2d');
  const cap = document.createElement('canvas');
  const capCtx = cap.getContext('2d');
  const startBtn = document.getElementById('startBtn');
  const stopBtn = document.getElementById('stopBtn');
  const snapshotBtn = document.getElementById('snapshotBtn');
  const placeholder = document.getElementById('placeholder');
  const alertEl = document.getElementById('detectionAlert');
  const alertTextEl = document.getElementById('detectionAlertText');
  const boxCheck = document.getElementById('boxToggleCheck');
  const statusDot = document.getElementById('statusDot');
  const statusText = document.getElementById('systemStatus');
  const confidenceEl = document.getElementById('confidenceValue');
  const detectionCountEl = document.getElementById('detectionCount');
  const thresholdSelect = document.getElementById('thresholdSelect');
  const mode = document.body.dataset.detectorMode || 'mock';

  let currentThreshold = Number(thresholdSelect?.value || 0.7);
  let running = false;
  let inFlight = false;
  let lastSent = 0;
  let lastSnap = 0;
  let lastDetectLog = 0;
  let lastFrame = performance.now();
  let frames = Number(document.getElementById('frameCount')?.textContent || 0);
  let detectionsTotal = Number(detectionCountEl?.textContent || 0);
  let lastDets = [];

  const log = (msg, cls = '') => {
    const box = document.getElementById('logContainer');
    const div = document.createElement('div');
    div.className = `log-entry ${cls}`.trim();
    div.textContent = `[${new Date().toLocaleTimeString('en-US', { hour12: false })}] ${msg}`;
    box.prepend(div);
    if (box.children.length > 15) box.lastChild.remove();
  };

  function syncCanvasSize() {
    if (webcam.videoWidth > 0 && webcam.videoHeight > 0) {
      if (canvas.width !== webcam.videoWidth || canvas.height !== webcam.videoHeight) {
        canvas.width = webcam.videoWidth;
        canvas.height = webcam.videoHeight;
      }
      return true;
    }
    return false;
  }

  function updateConfidenceUI(conf) {
    if (typeof conf !== 'number' || Number.isNaN(conf)) return;
    const pct = (conf * 100).toFixed(1);
    confidenceEl.innerHTML = `${pct}<span class="stat-unit">%</span>`;
    if (alertTextEl) {
      alertTextEl.textContent = `Mobile Phone Detected • ${pct}%`;
    }
  }

  function prependSnapshotCard(snap) {
    const grid = document.getElementById('galleryGrid');
    const empty = document.getElementById('galleryEmpty');
    if (!grid || !snap) return;
    if (empty) empty.remove();

    const confPct = `${Math.round((Number(snap.confidence || 0)) * 100)}%`;
    const card = document.createElement('div');
    card.className = 'snapshot-card';
    card.innerHTML = `
      <a href="#snap-zoom-${snap.id}" title="Click to preview">
        <img src="${snap.image}" loading="lazy" alt="Phone snapshot ${snap.id}">
        <span class="snapshot-badge">${confPct}</span>
      </a>
    `;

    const lightbox = document.createElement('div');
    lightbox.className = 'css-lightbox';
    lightbox.id = `snap-zoom-${snap.id}`;
    lightbox.innerHTML = `
      <a href="#" class="css-lightbox-backdrop" aria-label="Close preview"></a>
      <img src="${snap.image}" alt="Phone snapshot ${snap.id}">
    `;

    grid.prepend(lightbox);
    grid.prepend(card);
  }

  async function saveSnap(det, source) {
    if (!webcam.videoWidth || !webcam.videoHeight) return;
    if (source === 'auto') {
      const now = performance.now();
      if (!det || now - lastSnap < 1500 || det.confidence < currentThreshold) return;
      lastSnap = now;
    }
    const w = Math.min(480, webcam.videoWidth);
    const h = Math.max(1, Math.round((webcam.videoHeight / webcam.videoWidth) * w));
    cap.width = w;
    cap.height = h;
    capCtx.drawImage(webcam, 0, 0, w, h);

    const conf = det ? det.confidence : 1.0;
    const res = await fetch('/api/snapshots', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image: cap.toDataURL('image/jpeg', 0.75),
        confidence: conf,
        source,
        model_label: det?.label || 'Smart Phone',
        predicted_phone: Boolean(det),
      }),
    });
    if (res.ok) {
      const data = await res.json();
      const countEl = document.getElementById('snapshotCount');
      countEl.textContent = String(Number(countEl.textContent || 0) + 1);
      prependSnapshotCard(data.snapshot);
      log(`Snapshot saved (${(conf * 100).toFixed(1)}%)`, 'success');
    }
  }

  async function detectStep() {
    const now = performance.now();
    if (inFlight || !running || now - lastSent < 250) return;
    if (!syncCanvasSize()) return;

    inFlight = true;
    lastSent = now;
    const t0 = performance.now();
    try {
      let image = null;
      let reqW = canvas.width;
      let reqH = canvas.height;
      if (mode !== 'mock' && webcam.videoWidth > 0) {
        reqW = Math.min(480, webcam.videoWidth);
        reqH = Math.max(1, Math.round((webcam.videoHeight / webcam.videoWidth) * reqW));
        cap.width = reqW;
        cap.height = reqH;
        capCtx.drawImage(webcam, 0, 0, reqW, reqH);
        image = cap.toDataURL('image/jpeg', 0.6);
      }

      const res = await fetch('/api/detect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image, width: reqW, height: reqH }),
      });
      if (!res.ok || !running) return;

      const data = await res.json();
      const sx = canvas.width / (reqW || canvas.width);
      const sy = canvas.height / (reqH || canvas.height);
      lastDets = (data.detections || []).map((d) => ({
        ...d,
        x: d.x * sx,
        y: d.y * sy,
        width: d.width * sx,
        height: d.height * sy,
      }));

      const e2eMs = performance.now() - t0;
      document.getElementById('inferenceLatency').textContent = `${(data.inference_ms || 0).toFixed(2)} ms`;
      document.getElementById('e2eLatency').textContent = `${e2eMs.toFixed(2)} ms`;
      document.getElementById('inferenceBar').style.width = `${Math.min(100, ((data.inference_ms || 0) / 20) * 100)}%`;
      document.getElementById('e2eBar').style.width = `${Math.min(100, (e2eMs / 60) * 100)}%`;

      if (lastDets.length > 0) {
        detectionsTotal += lastDets.length;
        detectionCountEl.textContent = detectionsTotal;
        updateConfidenceUI(lastDets[0].confidence);
        if (now - lastDetectLog > 2000) {
          lastDetectLog = now;
          log(`${lastDets[0].label || 'Smart Phone'} (${(lastDets[0].confidence * 100).toFixed(1)}%)`, 'success');
        }
        saveSnap(lastDets[0], 'auto').catch(console.error);
      } else if (data.stats && typeof data.stats.last_confidence === 'number') {
        updateConfidenceUI(data.stats.last_confidence);
      }
    } finally {
      inFlight = false;
    }
  }

  function loop() {
    if (!running) return;
    syncCanvasSize();

    const now = performance.now();
    const dt = now - lastFrame;
    lastFrame = now;
    if (dt > 0) {
      document.getElementById('fpsValue').innerHTML = `${Math.round(1000 / dt)}<span class="stat-unit">fps</span>`;
    }
    document.getElementById('frameCount').textContent = ++frames;

    detectStep();
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (lastDets.length > 0) {
      alertEl.classList.add('show');
      updateConfidenceUI(lastDets[0].confidence);
      if (boxCheck.checked) {
        lastDets.forEach((d) => {
          ctx.strokeStyle = '#1b54f8';
          ctx.lineWidth = 3;
          ctx.strokeRect(d.x, d.y, d.width, d.height);
          const lbl = `${d.label || 'Smart Phone'} ${(d.confidence * 100).toFixed(1)}%`;
          ctx.font = 'bold 14px Inter, sans-serif';
          const tw = ctx.measureText(lbl).width;
          const ly = d.y >= 28 ? d.y - 28 : d.y;
          ctx.fillStyle = '#1b54f8';
          ctx.fillRect(d.x, ly, tw + 20, 28);
          ctx.fillStyle = '#fff';
          ctx.fillText(lbl, d.x + 10, ly + 19);
        });
      }
    } else {
      alertEl.classList.remove('show');
    }
    requestAnimationFrame(loop);
  }

  startBtn.addEventListener('click', async () => {
    try {
      startBtn.disabled = true;
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      webcam.srcObject = stream;
      await webcam.play();
      syncCanvasSize();
      placeholder.classList.add('hidden');
      stopBtn.disabled = false;
      snapshotBtn.disabled = false;
      statusDot.classList.add('busy');
      statusText.textContent = `Camera Active (${mode.toUpperCase()})`;
      running = true;
      lastFrame = performance.now();
      log('Webcam active.', 'success');
      requestAnimationFrame(loop);
    } catch (err) {
      startBtn.disabled = false;
      log(`Camera error: ${err.message}`, 'error');
    }
  });

  stopBtn.addEventListener('click', () => {
    running = false;
    lastDets = [];
    if (webcam.srcObject) webcam.srcObject.getTracks().forEach((t) => t.stop());
    webcam.srcObject = null;
    placeholder.classList.remove('hidden');
    startBtn.disabled = false;
    stopBtn.disabled = true;
    snapshotBtn.disabled = true;
    statusDot.classList.remove('busy');
    statusText.textContent = `System Ready (${mode.toUpperCase()})`;
    alertEl.classList.remove('show');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    log('Camera stopped.');
  });

  snapshotBtn.addEventListener('click', () => saveSnap(lastDets[0] || null, 'manual'));

  if (thresholdSelect) {
    thresholdSelect.addEventListener('change', async () => {
      const val = Number(thresholdSelect.value);
      if (Number.isNaN(val)) return;
      currentThreshold = val;
      try {
        const res = await fetch('/api/threshold', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ threshold: val }),
        });
        if (res.ok) {
          log(`Threshold updated to ${Math.round(val * 100)}%`, 'success');
        }
      } catch (err) {
        log(`Threshold update error: ${err.message}`, 'error');
      }
    });
  }
})();
