/* ═══════════════════════════════════════════════════
   Auto-Agent · Frontend Refactor
   ═══════════════════════════════════════════════════ */

// ── DOM helpers ──
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ── App State ──
const State = {
  modelReady: false,
  phase: 'idle',
  currentSpec: null,
  currentRequirement: null,
  sceneKey: 'generic',
  sceneLabel: '—',
  yamlContent: '',
  artifactId: '',
  candidates: [],
  selectedCandidateId: '',
  warnings: [],
  healthPollId: null,

  reset() {
    this.currentSpec = null;
    this.currentRequirement = null;
    this.sceneKey = 'generic';
    this.sceneLabel = '—';
    this.yamlContent = '';
    this.artifactId = '';
    this.candidates = [];
    this.selectedCandidateId = '';
    this.warnings = [];
    this.phase = 'idle';
  }
};

// ── API Service ──
const api = {
  async request(method, url, body) {
    const opts = { method, headers: { 'Content-Type': 'application/json' } };
    if (body) opts.body = JSON.stringify(body);
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `${method} ${url} failed`);
    return data;
  },

  health()        { return this.request('GET', '/health'); },
  analyze(input)  { return this.request('POST', '/analyze', { user_input: input }); },
  generate(payload) { return this.request('POST', '/generate', payload); },
  validateSpec(spec) { return this.request('POST', '/validate_spec', { workflow_spec: spec }); },
  repairSpec(spec, req) { return this.request('POST', '/repair_spec', { workflow_spec: spec, requirement: req }); },
  getArtifact(id) { return this.request('GET', `/artifact/${id}`); },
  getComplexDemo() { return this.request('GET', '/template/complex_demo'); }
};

// ── Router ──
const Router = {
  routes: {},
  currentView: null,

  register(hash, renderFn) {
    this.routes[hash] = renderFn;
  },

  navigate(hash) {
    window.location.hash = hash;
  },

  resolve() {
    const hash = window.location.hash || '#/';
    const base = hash.split('?')[0];
    const match = this.routes[base] || this.routes['#/'];
    if (this.currentView === base) return;
    this.currentView = base;
    const root = $('#app-root');
    root.innerHTML = '';
    match(root);
    this.highlightNav(base);
  },

  highlightNav(hash) {
    $$('[data-nav]').forEach(el => {
      const target = el.getAttribute('data-nav');
      const route = '#/' + target;
      el.classList.toggle('active', hash.startsWith(route));
    });
  }
};

window.addEventListener('hashchange', () => Router.resolve());
window.addEventListener('DOMContentLoaded', () => Router.resolve());

// ── Utilities ──
function makeTraceId() {
  return `web_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`;
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function showToast(message, type) {
  type = type || '';
  const container = $('#toastContainer');
  const toast = document.createElement('div');
  toast.className = `toast${type ? ' toast--' + type : ''}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(function() {
    toast.style.opacity = '0';
    toast.style.transition = 'opacity 0.3s';
    setTimeout(function() { toast.remove(); }, 300);
  }, 3500);
}

function setTopbarStatus(tone) {
  const dot = $('#topbarStatus');
  if (dot) dot.setAttribute('data-tone', tone || '');
}

function setTopbarPhase(text) {
  const el = $('#topbarPhase');
  if (el) el.textContent = text;
}

function updateTopbar() {
  var phaseMap = {
    idle:            { status: '',    text: 'Ready' },
    health_blocked:  { status: 'warn', text: 'No Model' },
    analyzing:       { status: 'info', text: 'Analyzing...' },
    analyzed:        { status: 'ok',   text: 'Ready' },
    validating:      { status: 'info', text: 'Validating...' },
    invalid:         { status: 'warn', text: 'Invalid' },
    generating:      { status: 'info', text: 'Generating...' },
    generated:       { status: 'ok',   text: 'Done' }
  };
  var m = phaseMap[State.phase] || { status: '', text: State.phase };
  setTopbarStatus(m.status);
  setTopbarPhase(m.text);
}

async function checkHealth() {
  try {
    var data = await api.health();
    var isReady = data.model_ready === true || data.model_ready === 'true' ||
                  data.model_ready === 1 || data.model_ready === '1' ||
                  (!!data.active_provider && !!data.active_model);
    State.modelReady = isReady;
    if (!isReady && State.phase !== 'health_blocked') {
      State.phase = 'health_blocked';
      showToast('No model available — check your API keys', 'error');
    }
    if (isReady && State.phase === 'health_blocked') {
      State.phase = State.currentSpec ? 'analyzed' : 'idle';
    }
    updateTopbar();
  } catch (e) {
    State.modelReady = false;
    State.phase = 'health_blocked';
    updateTopbar();
  }
}

// ── App Initialization ──
(async function init() {
  await checkHealth();
  State.healthPollId = setInterval(checkHealth, 30000);
  Router.resolve();
})();
