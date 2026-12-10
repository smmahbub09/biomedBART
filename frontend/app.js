/**
 * app.js — BiomedBERT Medical Text Classifier Frontend
 *
 * Responsibilities:
 *  1. Collect text input and SHAP checkbox state
 *  2. POST to /predict — render prediction card + probability bars
 *  3. Optionally POST to /explain — render SHAP token highlights + table
 */

'use strict';

// ── Config ────────────────────────────────────────────────────────────────────
// Empty string = same origin as the page (works locally AND via ngrok/any public URL)
const API_BASE = '';

/** Circumference of the confidence ring (r=50, C = 2πr ≈ 314.16) */
const RING_CIRCUMFERENCE = 2 * Math.PI * 50;

/** Label → CSS class colour suffix */
const LABEL_COLOURS = {
  background:  '#6c63ff',
  objective:   '#3ecfff',
  methods:     '#f7a848',
  results:     '#00d9c0',
  conclusions: '#ff6b9d',
};

/**
 * Example sentences, one per rhetorical category.
 * Each click of the Random button cycles to the next entry (wraps around).
 * Order: conclusions → results → methods → background → objective
 */
const EXAMPLE_SENTENCES = [
  {
    label: 'conclusions',
    text:  'These findings suggest that early intervention significantly reduces long-term morbidity in pediatric patients with type 1 diabetes.',
  },
  {
    label: 'results',
    text:  'The treatment group showed a statistically significant reduction in systolic blood pressure compared to placebo (p < 0.001, 95% CI: −12.4 to −6.8 mmHg).',
  },
  {
    label: 'methods',
    text:  'Participants were randomized in a 1:1 ratio to receive either 10 mg atorvastatin daily or matching placebo for 24 weeks, with monthly clinical assessments.',
  },
  {
    label: 'background',
    text:  'Cardiovascular disease remains the leading cause of mortality worldwide, accounting for approximately 17.9 million deaths annually.',
  },
  {
    label: 'objective',
    text:  'The aim of this study was to evaluate the efficacy and safety of hydroxychloroquine as an adjunct therapy in patients with moderate COVID-19.',
  },
];

/** Index into EXAMPLE_SENTENCES; advances on every Random click. */
let randomIndex = 0;

// ── DOM refs ──────────────────────────────────────────────────────────────────
const inputText       = document.getElementById('input-text');
const shapToggle      = document.getElementById('shap-toggle');
const classifyBtn     = document.getElementById('classify-btn');
const randomBtn       = document.getElementById('random-btn');

const loadingSection  = document.getElementById('loading-section');
const loadingMsg      = document.getElementById('loading-msg');
const errorSection    = document.getElementById('error-section');
const errorMsg        = document.getElementById('error-msg');

const resultsSection  = document.getElementById('results-section');
const predLabel       = document.getElementById('pred-label');
const confPct         = document.getElementById('conf-pct');
const confArc         = document.getElementById('conf-arc');
const probBars        = document.getElementById('prob-bars');

const shapCard        = document.getElementById('shap-card');
const shapLoading     = document.getElementById('shap-loading');
const shapText        = document.getElementById('shap-text');
const shapTableBody   = document.getElementById('shap-table-body');
const shapTableContainer = document.getElementById('shap-table-container');

// ── Helpers ───────────────────────────────────────────────────────────────────

function showLoading(message) {
  loadingMsg.textContent = message;
  loadingSection.classList.remove('hidden');
  errorSection.classList.add('hidden');
  resultsSection.classList.add('hidden');
  classifyBtn.disabled = true;
}

function hideLoading() {
  loadingSection.classList.add('hidden');
  classifyBtn.disabled = false;
}

function showError(message) {
  errorMsg.textContent = message;
  errorSection.classList.remove('hidden');
  hideLoading();
}

function clearError() {
  errorSection.classList.add('hidden');
}

/**
 * Map a SHAP value to an rgba colour string.
 * Positive → green channel, negative → red channel.
 * Alpha scales with magnitude (capped at 0 – 1).
 */
function shapColour(value, maxAbs) {
  if (maxAbs === 0) return 'transparent';
  const normalised = Math.min(Math.abs(value) / maxAbs, 1);
  const alpha = 0.15 + normalised * 0.65; // range 0.15 – 0.80

  if (value > 0) {
    // Green: rgb(76, 219, 143)
    return `rgba(76, 219, 143, ${alpha.toFixed(2)})`;
  } else if (value < 0) {
    // Red: rgb(255, 112, 112)
    return `rgba(255, 112, 112, ${alpha.toFixed(2)})`;
  }
  return 'transparent';
}

// ── Render helpers ────────────────────────────────────────────────────────────

/**
 * Animate the SVG confidence ring and update the centre percentage.
 * @param {number} confidence  0 – 1
 */
function renderConfidenceRing(confidence, label) {
  const offset = RING_CIRCUMFERENCE * (1 - confidence);
  // Delay so CSS transition plays
  requestAnimationFrame(() => {
    confArc.style.strokeDashoffset = offset;
    confArc.style.stroke = LABEL_COLOURS[label] ?? 'var(--teal)';
  });
  confPct.textContent = `${(confidence * 100).toFixed(1)}%`;
}

/**
 * Build the probability bars section.
 * @param {Object} probabilities  { label: probability }
 * @param {string} predictedLabel
 */
function renderProbBars(probabilities, predictedLabel) {
  probBars.innerHTML = '';

  // Sort descending so predicted class is always first
  const sorted = Object.entries(probabilities).sort(([, a], [, b]) => b - a);

  for (const [label, prob] of sorted) {
    const isActive = label === predictedLabel;
    const pct = (prob * 100).toFixed(2);

    const bar = document.createElement('div');
    bar.className = 'prob-bar';
    bar.setAttribute('role', 'listitem');
    bar.innerHTML = `
      <div class="prob-bar__header">
        <span class="prob-bar__label ${isActive ? 'prob-bar__label--active' : ''}">${label}</span>
        <span class="prob-bar__pct ${isActive ? 'prob-bar__pct--active' : ''}">${pct}%</span>
      </div>
      <div class="prob-bar__track" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100" aria-label="${label} probability">
        <div class="prob-bar__fill fill--${label}" style="width: 0%"></div>
      </div>
    `;
    probBars.appendChild(bar);

    // Trigger animation after DOM insertion
    requestAnimationFrame(() => {
      const fill = bar.querySelector('.prob-bar__fill');
      requestAnimationFrame(() => { fill.style.width = `${pct}%`; });
    });
  }
}

/**
 * Render the prediction card with label, confidence ring, and prob bars.
 * @param {Object} data  /predict response body
 */
function renderPrediction(data) {
  // Label heading
  predLabel.textContent = data.predicted_label;
  predLabel.className = `prediction-card__label label--${data.predicted_label}`;

  // Confidence ring (reset first, then animate)
  confArc.style.strokeDashoffset = RING_CIRCUMFERENCE;
  confArc.style.transition = 'none';
  requestAnimationFrame(() => {
    confArc.style.transition = 'stroke-dashoffset 1.2s cubic-bezier(0.25,0.46,0.45,0.94), stroke 0.4s';
    renderConfidenceRing(data.confidence, data.predicted_label);
  });

  // Probability bars
  renderProbBars(data.probabilities, data.predicted_label);

  // Show results (without SHAP)
  resultsSection.classList.remove('hidden');
}

/**
 * Render the SHAP token highlights and top-token table.
 * @param {Object} data  /explain response body
 */
function renderShap(data) {
  const { tokens, shap_values, shap_min, shap_max } = data;

  const maxAbs = Math.max(Math.abs(shap_min), Math.abs(shap_max));

  // ── Highlighted text ──────────────────────────────────────────
  shapText.innerHTML = '';

  tokens.forEach((token, i) => {
    const val = shap_values[i];
    const bg  = shapColour(val, maxAbs);

    const span = document.createElement('span');
    span.className = 'shap-token';
    span.style.backgroundColor = bg;
    span.title = `SHAP: ${val >= 0 ? '+' : ''}${val.toFixed(4)}`;

    // BiomedBERT WordPiece tokens starting with ## are continuations;
    // strip the prefix and attach directly without a space.
    if (token.startsWith('##')) {
      span.textContent = token.slice(2);
    } else {
      // Add a space before most tokens (not the first)
      span.textContent = (i === 0 ? '' : ' ') + token;
    }

    shapText.appendChild(span);
  });

  // ── Top-token table (top 10 by absolute SHAP) ────────────────
  const indexed = tokens.map((t, i) => ({ token: t, value: shap_values[i] }));

  // Sort by absolute SHAP value descending
  indexed.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));

  const top = indexed.slice(0, 10);

  shapTableBody.innerHTML = '';
  for (const { token, value } of top) {
    const isPositive = value >= 0;
    const tr = document.createElement('tr');

    const tokenCell = document.createElement('td');
    tokenCell.textContent = token.replace('##', '');

    const valueCell = document.createElement('td');
    valueCell.textContent = `${value >= 0 ? '+' : ''}${value.toFixed(4)}`;

    const dirCell = document.createElement('td');
    dirCell.className = isPositive ? 'dir--positive' : 'dir--negative';
    dirCell.textContent = isPositive ? '▲ supports' : '▼ opposes';

    tr.append(tokenCell, valueCell, dirCell);
    shapTableBody.appendChild(tr);
  }
}

// ── Main classify flow ────────────────────────────────────────────────────────

async function classify() {
  const text = inputText.value.trim();
  if (!text) {
    showError('Please enter a sentence before classifying.');
    return;
  }

  clearError();
  const wantShap = shapToggle.checked;

  // ── Step 1: Predict ───────────────────────────────────────────
  showLoading('Running inference…');

  let predictData;
  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail ?? `HTTP ${res.status}`);
    }

    predictData = await res.json();
  } catch (err) {
    showError(`Prediction failed: ${err.message}. Is the backend running on ${API_BASE}?`);
    return;
  }

  hideLoading();
  renderPrediction(predictData);

  // ── Step 2: SHAP (optional) ────────────────────────────────────
  if (!wantShap) {
    shapCard.classList.add('hidden');
    return;
  }

  shapCard.classList.remove('hidden');
  shapLoading.classList.remove('hidden');
  shapText.innerHTML = '';
  shapTableContainer.classList.add('hidden');

  try {
    const res = await fetch(`${API_BASE}/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail ?? `HTTP ${res.status}`);
    }

    const explainData = await res.json();
    shapLoading.classList.add('hidden');
    shapTableContainer.classList.remove('hidden');
    renderShap(explainData);
  } catch (err) {
    shapLoading.classList.add('hidden');
    // Show SHAP error inline rather than hiding the prediction result
    shapText.innerHTML = `<span style="color:#ff8080">SHAP failed: ${err.message}</span>`;
  }
}

// ── Event listeners ───────────────────────────────────────────────────────────

classifyBtn.addEventListener('click', classify);

randomBtn.addEventListener('click', () => {
  const { text } = EXAMPLE_SENTENCES[randomIndex];
  inputText.value = text;
  randomIndex = (randomIndex + 1) % EXAMPLE_SENTENCES.length;
  // Fire an input event so any auto-resize listeners can react
  inputText.dispatchEvent(new Event('input'));
});

inputText.addEventListener('keydown', (e) => {
  // Ctrl/Cmd + Enter to classify
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    classify();
  }
});
