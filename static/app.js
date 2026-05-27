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

// ── Home View ──
function renderHome(root) {
  State.phase = 'idle';
  updateTopbar();

  root.innerHTML = '<div class="page">' +
    '<div class="hero">' +
      '<h1 class="hero__title">Build Dify Workflows<br><span>with Natural Language</span></h1>' +
      '<p class="hero__subtitle">Describe your workflow in plain language. The AI plans, scores, and validates multiple candidates — then compiles the best one into production-ready Dify YAML.</p>' +
      '<div style="margin-top:28px;display:flex;gap:12px;justify-content:center;flex-wrap:wrap">' +
        '<button class="btn btn--primary btn--lg" id="heroStartBtn">' +
          '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>' +
          'Create New Workflow' +
        '</button>' +
        '<button class="btn btn--secondary btn--lg" id="heroTemplatesBtn">Templates</button>' +
      '</div>' +
    '</div>' +

    '<div class="section">' +
      '<div class="section__header">' +
        '<h2 class="section__title">Quick Start Templates</h2>' +
        '<p class="section__desc">Pick a template to pre-fill the builder with a common workflow pattern.</p>' +
      '</div>' +
      '<div class="grid-3" id="templateGrid"></div>' +
    '</div>' +

    '<div class="section">' +
      '<div class="section__header">' +
        '<h2 class="section__title">How It Works</h2>' +
      '</div>' +
      '<div class="grid-3">' +
        '<div class="card">' +
          '<div style="font-size:28px;margin-bottom:8px">1</div>' +
          '<div style="font-weight:600;margin-bottom:4px">Describe</div>' +
          '<div style="font-size:13px;color:var(--ink-dim)">Write 2-5 sentences describing what your workflow should do.</div>' +
        '</div>' +
        '<div class="card">' +
          '<div style="font-size:28px;margin-bottom:8px">2</div>' +
          '<div style="font-weight:600;margin-bottom:4px">Review & Edit</div>' +
          '<div style="font-size:13px;color:var(--ink-dim)">The AI generates a workflow plan. Review nodes, edit prompts, and validate the structure.</div>' +
        '</div>' +
        '<div class="card">' +
          '<div style="font-size:28px;margin-bottom:8px">3</div>' +
          '<div style="font-weight:600;margin-bottom:4px">Generate & Export</div>' +
          '<div style="font-size:13px;color:var(--ink-dim)">Compile to Dify DSL YAML. Download, copy, or auto-import to your Dify instance.</div>' +
        '</div>' +
      '</div>' +
    '</div>' +
  '</div>';

  renderTemplateCards();
  bindHomeEvents(root);
}

function bindHomeEvents(root) {
  root.querySelector('#heroStartBtn').addEventListener('click', function() {
    Router.navigate('#/builder');
  });

  root.querySelector('#heroTemplatesBtn').addEventListener('click', function() {
    var grid = root.querySelector('#templateGrid');
    if (grid) grid.scrollIntoView({ behavior: 'smooth' });
  });
}

function renderTemplateCards() {
  var grid = $('#templateGrid');
  if (!grid) return;

  var templates = [
    { id: 'translate', name: 'Translation Pipeline', desc: 'Language detection → Translation → Quality check → Formatted output.', icon: 'A' },
    { id: 'summary',   name: 'Smart Summarizer',     desc: 'Extract key points, risks, and action items. Output structured summary.', icon: 'S' },
    { id: 'complex',   name: 'Multi-Branch Router',   desc: 'Intent understanding → Branching (RAG, tools, code execution) → Unified output.', icon: 'M' }
  ];

  var descriptions = {
    translate: "Create a translation workflow: language detection, translation, quality check, formatted output.",
    summary:   "Create a summary workflow: extract key points, risks, actions, output structured summary.",
    complex:   "Create a complex workflow: intent understanding → branching (retrieval, tools, code) → unified output."
  };

  var html = '';
  for (var i = 0; i < templates.length; i++) {
    var t = templates[i];
    html += '<div class="template-card" data-template="' + t.id + '">' +
      '<div class="template-card__icon">' + t.icon + '</div>' +
      '<div class="template-card__name">' + t.name + '</div>' +
      '<div class="template-card__desc">' + t.desc + '</div>' +
    '</div>';
  }
  grid.innerHTML = html;

  var cards = grid.querySelectorAll('.template-card');
  for (var j = 0; j < cards.length; j++) {
    cards[j].addEventListener('click', function() {
      var id = this.getAttribute('data-template');
      var desc = descriptions[id] || '';
      State._pendingTemplate = { id: id, desc: desc };
      Router.navigate('#/builder');
    });
  }
}

Router.register('#/', renderHome);
