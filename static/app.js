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

// ── Builder View ──
function renderBuilder(root) {
  root.innerHTML = '<div class="page page--wide">' +
    '<div class="section">' +
      '<ul class="stepper" id="builderStepper">' +
        '<li class="stepper__step active" data-step="1"><span class="stepper__label">Describe</span></li>' +
        '<li class="stepper__step" data-step="2"><span class="stepper__label">Review & Edit</span></li>' +
        '<li class="stepper__step" data-step="3"><span class="stepper__label">Generate & Export</span></li>' +
      '</ul>' +
    '</div>' +
    buildWizardStep1() +
    buildWizardStep2() +
    buildWizardStep3() +
  '</div>';

  if (State._pendingTemplate) {
    var t = State._pendingTemplate;
    var ta = root.querySelector('#builderInput');
    if (ta) ta.value = t.desc;
    delete State._pendingTemplate;
  }

  showWizardStep(1);
  bindBuilderEvents(root);
  syncBuilderControls(root);
}

function buildWizardStep1() {
  return '<div class="wizard-step active" data-wizard-step="1">' +
    '<div class="card" style="max-width:720px;margin:0 auto">' +
      '<div class="card__header">' +
        '<div class="card__title">Describe Your Workflow</div>' +
        '<div class="card__desc">Write a clear description of what you want to build</div>' +
      '</div>' +
      '<div class="form-group">' +
        '<div class="field">' +
          '<label class="field__label" for="builderInput">Requirement Description</label>' +
          '<textarea id="builderInput" class="textarea" placeholder="Describe your workflow: goals, inputs, outputs, key steps, tools needed, constraints..." style="min-height:160px"></textarea>' +
          '<div class="field__hint">Include: objective, input sources, key steps, output format, fallback handling. 2-5 sentences work best.</div>' +
        '</div>' +
        '<div class="form-row">' +
          '<div class="field">' +
            '<label class="field__label" for="builderTemplate">Quick Template</label>' +
            '<select id="builderTemplate" class="select">' +
              '<option value="">Select a template...</option>' +
              '<option value="translate">Translation Pipeline</option>' +
              '<option value="summary">Smart Summarizer</option>' +
              '<option value="complex">Multi-Branch Router</option>' +
            '</select>' +
          '</div>' +
          '<div class="field">' +
            '<label class="field__label" for="builderAppName">App Name (optional)</label>' +
            '<input id="builderAppName" class="input" type="text" placeholder="e.g. Smart Summary Assistant">' +
          '</div>' +
        '</div>' +
        '<div class="form-row" style="justify-content:space-between;align-items:center">' +
          '<div class="field" style="flex:0">' +
            '<label class="checkbox">' +
              '<input id="builderAdvancedToggle" type="checkbox">' +
              '<span>Advanced options</span>' +
            '</label>' +
          '</div>' +
          '<button class="btn btn--primary btn--lg" id="builderAnalyzeBtn">Analyze Requirements</button>' +
        '</div>' +
        '<div id="builderAdvancedOptions" style="display:none">' +
          '<div class="form-row" style="margin-top:12px">' +
            '<div class="field">' +
              '<label class="field__label" for="builderBudget">Budget</label>' +
              '<select id="builderBudget" class="select">' +
                '<option value="balanced">Balanced (recommended)</option>' +
                '<option value="low">Low (cost-saving)</option>' +
                '<option value="high">High (full coverage)</option>' +
              '</select>' +
            '</div>' +
            '<div class="field">' +
              '<label class="field__label" for="builderMaxExecNodes">Max Exec Nodes</label>' +
              '<input id="builderMaxExecNodes" class="input" type="number" min="0" max="3" placeholder="0-3">' +
            '</div>' +
            '<div class="field">' +
              '<label class="field__label" for="builderAnswers">Additional Answers</label>' +
              '<input id="builderAnswers" class="input" type="text" placeholder="One per line (optional)">' +
            '</div>' +
          '</div>' +
        '</div>' +
      '</div>' +
    '</div>' +
    '<div class="card" style="max-width:720px;margin:16px auto 0" id="builderChatCard">' +
      '<div class="card__header">' +
        '<div class="card__title">Conversation Log</div>' +
      '</div>' +
      '<div class="chat-box" id="builderChat"></div>' +
    '</div>' +
  '</div>';
}

function bindBuilderEvents(root) {
  var templateSel = root.querySelector('#builderTemplate');
  if (templateSel) {
    templateSel.addEventListener('change', function() {
      var map = {
        translate: "Create a translation workflow: language detection, translation, quality check, formatted output.",
        summary: "Create a summary workflow: extract key points, risks, actions, output structured summary.",
        complex: "Create a complex workflow: intent understanding → branching (retrieval, tools, code) → unified output."
      };
      var val = templateSel.value;
      if (val && map[val]) {
        var ta = root.querySelector('#builderInput');
        if (ta) ta.value = map[val];
      }
    });
  }

  var advToggle = root.querySelector('#builderAdvancedToggle');
  if (advToggle) {
    advToggle.addEventListener('change', function() {
      var opts = root.querySelector('#builderAdvancedOptions');
      if (opts) opts.style.display = advToggle.checked ? 'block' : 'none';
    });
  }

  var analyzeBtn = root.querySelector('#builderAnalyzeBtn');
  if (analyzeBtn) {
    analyzeBtn.addEventListener('click', function() { handleAnalyze(root); });
  }
}

function appendChatMessage(root, text, role) {
  var chat = root.querySelector('#builderChat');
  if (!chat) return;
  var div = document.createElement('div');
  div.className = 'chat-msg chat-msg--' + role;
  div.textContent = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

async function handleAnalyze(root) {
  var input = root.querySelector('#builderInput');
  var userText = (input ? input.value : '').trim();
  if (!userText || userText.length < 4) {
    showToast('Please provide a more detailed description (2-5 sentences).', 'error');
    return;
  }

  State.phase = 'analyzing';
  updateTopbar();
  syncBuilderControls(root);

  var btn = root.querySelector('#builderAnalyzeBtn');
  var origText = btn.textContent;
  btn.textContent = 'Analyzing...';
  btn.disabled = true;

  appendChatMessage(root, userText, 'user');

  try {
    var data = await api.analyze(userText);

    State.currentSpec = data.workflow_spec;
    State.currentRequirement = data.requirement;
    State.sceneKey = data.scene_key || 'generic';
    State.sceneLabel = data.scene_label || 'Generic Workflow';
    State.candidates = data.candidates_brief || [];
    State.selectedCandidateId = data.selected_candidate_id || '';
    State.warnings = data.validation_warnings || [];
    State.artifactId = data.artifact_id || '';
    State.phase = 'analyzed';

    if (data.app_name_suggestion) {
      var nameInput = root.querySelector('#builderAppName');
      if (nameInput && !nameInput.value) nameInput.value = data.app_name_suggestion;
    }

    if (data.followup_text) appendChatMessage(root, data.followup_text, 'system');

    refreshStep2(root);
    showWizardStep(2);
    showToast('Analysis complete! Review the workflow plan below.', 'success');
  } catch (err) {
    showToast('Analysis failed: ' + err.message, 'error');
    State.phase = State.currentSpec ? 'analyzed' : 'idle';
  } finally {
    btn.textContent = origText;
    btn.disabled = false;
    updateTopbar();
    syncBuilderControls(root);
  }
}

function showWizardStep(stepNum) {
  var root = document;
  var steps = root.querySelectorAll('.wizard-step');
  for (var i = 0; i < steps.length; i++) {
    var el = steps[i];
    el.classList.toggle('active', el.getAttribute('data-wizard-step') === String(stepNum));
  }
  var stepperItems = root.querySelectorAll('.stepper__step');
  for (var j = 0; j < stepperItems.length; j++) {
    var s = stepperItems[j];
    var num = Number(s.getAttribute('data-step'));
    s.classList.remove('active', 'done');
    if (num === stepNum) s.classList.add('active');
    if (num < stepNum) s.classList.add('done');
  }
}

function syncBuilderControls(root) {
  var busy = State.phase === 'analyzing' || State.phase === 'generating';
  var blocked = !State.modelReady;

  var analyzeBtn = root.querySelector('#builderAnalyzeBtn');
  if (analyzeBtn) analyzeBtn.disabled = blocked || busy;

  var generateBtn = root.querySelector('#builderGenerateBtn');
  if (generateBtn) generateBtn.disabled = blocked || busy || !State.currentSpec;

  var validateBtn = root.querySelector('#builderValidateBtn');
  if (validateBtn) validateBtn.disabled = blocked || busy || !State.currentSpec;

  var backBtns = root.querySelectorAll('[data-goto-step]');
  for (var i = 0; i < backBtns.length; i++) {
    backBtns[i].disabled = busy;
  }
}

// Stubs for Step 2 and Step 3 (implemented in Tasks 7 and 8)
function buildWizardStep2() { return '<div class="wizard-step" data-wizard-step="2"><div class="card" style="max-width:720px;margin:0 auto;padding:40px;text-align:center"><p style="color:var(--ink-dim)">Step 2 coming soon...</p></div></div>'; }
function buildWizardStep3() { return '<div class="wizard-step" data-wizard-step="3"><div class="card" style="max-width:720px;margin:0 auto;padding:40px;text-align:center"><p style="color:var(--ink-dim)">Step 3 coming soon...</p></div></div>'; }
function refreshStep2(root) { /* will be implemented in Task 7 */ }
function refreshStep3(root) { /* will be implemented in Task 8 */ }

Router.register('#/builder', renderBuilder);
