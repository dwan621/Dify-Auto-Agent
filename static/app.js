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
function buildWizardStep2() {
  return '<div class="wizard-step" data-wizard-step="2">' +
    '<div class="grid-2" style="align-items:start">' +
      '<div>' +
        '<div class="card" style="margin-bottom:var(--gap)">' +
          '<div class="card__header"><div class="card__title">Overview</div></div>' +
          '<div class="grid-2" style="margin-bottom:12px">' +
            '<div class="card card--accent" style="padding:16px">' +
              '<div style="font-size:11px;color:var(--ink-faint);text-transform:uppercase;letter-spacing:0.04em;font-family:var(--display);font-weight:600;margin-bottom:4px">Scene</div>' +
              '<div id="step2Scene" style="font-size:18px;font-weight:600">' + escapeHtml(State.sceneLabel) + '</div>' +
            '</div>' +
            '<div class="card" style="padding:16px;background:var(--abyss)">' +
              '<div style="font-size:11px;color:var(--ink-faint);text-transform:uppercase;letter-spacing:0.04em;font-family:var(--display);font-weight:600;margin-bottom:4px">Plan</div>' +
              '<div id="step2PlanMeta" style="font-size:12px;color:var(--ink-dim);font-family:var(--mono)">Not analyzed</div>' +
            '</div>' +
          '</div>' +
        '</div>' +
        '<div class="card" style="margin-bottom:var(--gap)">' +
          '<div class="card__header"><div class="card__title">Candidates</div></div>' +
          '<div id="step2CandidateList" style="display:flex;flex-direction:column;gap:6px"></div>' +
        '</div>' +
        '<div class="card">' +
          '<div class="card__header"><div class="card__title">Validation</div></div>' +
          '<ul id="step2WarningList" class="warning-list"></ul>' +
        '</div>' +
      '</div>' +
      '<div>' +
        '<div class="card" style="margin-bottom:var(--gap)">' +
          '<div class="card__header" style="flex-direction:row;align-items:center;justify-content:space-between">' +
            '<div>' +
              '<div class="card__title">Nodes</div>' +
              '<div class="card__desc">Review and edit each node</div>' +
            '</div>' +
            '<div class="btn-group">' +
              '<button class="btn btn--ghost" id="step2ExpandAll">Expand All</button>' +
              '<button class="btn btn--ghost" id="step2CollapseAll">Collapse All</button>' +
            '</div>' +
          '</div>' +
          '<div id="step2NodeList" class="node-list"></div>' +
        '</div>' +
      '</div>' +
    '</div>' +
    '<div style="display:flex;justify-content:space-between;margin-top:var(--gap-lg)">' +
      '<button class="btn btn--secondary" data-goto-step="1">Back to Describe</button>' +
      '<div class="btn-group">' +
        '<button class="btn btn--secondary" id="builderValidateBtn">Validate Spec</button>' +
        '<button class="btn btn--primary btn--lg" data-goto-step="3" id="step2NextBtn">Continue to Generate</button>' +
      '</div>' +
    '</div>' +
  '</div>';
}
function buildWizardStep3() {
  return '<div class="wizard-step" data-wizard-step="3">' +
    '<div style="max-width:720px;margin:0 auto">' +
      '<div class="card" style="margin-bottom:var(--gap)">' +
        '<div class="card__header">' +
          '<div class="card__title">Configuration</div>' +
          '<div class="card__desc">Final settings before generation</div>' +
        '</div>' +
        '<div class="form-group">' +
          '<div class="form-row">' +
            '<div class="field">' +
              '<label class="field__label" for="step3AppName">App Name</label>' +
              '<input id="step3AppName" class="input" type="text" placeholder="e.g. Smart Summary Assistant">' +
            '</div>' +
            '<div class="field">' +
              '<label class="field__label" for="step3AppDesc">Description</label>' +
              '<input id="step3AppDesc" class="input" type="text" placeholder="Brief description of the workflow">' +
            '</div>' +
          '</div>' +
          '<div class="field">' +
            '<label class="checkbox">' +
              '<input id="step3AutoImport" type="checkbox">' +
              '<span>Auto-import to Dify after generation</span>' +
            '</label>' +
          '</div>' +
        '</div>' +
      '</div>' +
      '<div class="card" style="margin-bottom:var(--gap)">' +
        '<div class="card__header"><div class="card__title">Result</div></div>' +
        '<div id="step3Result" class="result-bar">' +
          '<div class="result-bar__status">' +
            '<span id="step3ResultMsg" style="color:var(--ink-dim)">Ready to generate</span>' +
          '</div>' +
          '<div class="result-bar__actions">' +
            '<button class="btn btn--secondary" id="step3CopyBtn" disabled>Copy YAML</button>' +
            '<a id="step3DownloadLink" class="btn btn--secondary" href="#" target="_blank" style="display:none">Download</a>' +
          '</div>' +
        '</div>' +
      '</div>' +
      '<div class="card">' +
        '<div class="card__header" style="flex-direction:row;align-items:center;justify-content:space-between">' +
          '<div><div class="card__title">YAML Preview</div></div>' +
          '<button class="btn btn--ghost" id="step3CopyTopBtn">Copy</button>' +
        '</div>' +
        '<div class="code-block" id="step3YamlPreview" style="min-height:300px">' +
          '<span style="color:var(--ink-faint)">Generated YAML will appear here.</span>' +
        '</div>' +
      '</div>' +
      '<div style="display:flex;justify-content:space-between;margin-top:var(--gap-lg)">' +
        '<button class="btn btn--secondary" data-goto-step="2">Back to Review</button>' +
        '<button class="btn btn--primary btn--lg" id="builderGenerateBtn">Generate YAML</button>' +
      '</div>' +
    '</div>' +
  '</div>';
}
function refreshStep2(root) {
  var sceneEl = root.querySelector('#step2Scene');
  if (sceneEl) sceneEl.textContent = State.sceneLabel;

  var planEl = root.querySelector('#step2PlanMeta');
  if (planEl) {
    planEl.textContent = [
      'candidate=' + (State.selectedCandidateId || 'n/a'),
      'nodes=' + (State.currentSpec && State.currentSpec.steps ? State.currentSpec.steps.length : 0),
      'edges=' + (State.currentSpec && State.currentSpec.edges ? State.currentSpec.edges.length : 0)
    ].join('  ');
  }

  renderCandidateList(root);
  renderWarningList(root);
  renderNodeEditor(root);
  bindStep2Events(root);
}
function refreshStep3(root) {
  var appNameInput = root.querySelector('#step3AppName');
  if (appNameInput && !appNameInput.value && State.currentSpec && State.currentSpec.workflow_name) {
    appNameInput.value = State.currentSpec.workflow_name;
  }
  syncStep3Yaml(root);

  var generateBtn = root.querySelector('#builderGenerateBtn');
  if (generateBtn) {
    generateBtn.addEventListener('click', function() { handleGenerate(root); });
  }

  var backBtns = root.querySelectorAll('[data-goto-step="2"]');
  for (var i = 0; i < backBtns.length; i++) {
    backBtns[i].addEventListener('click', function() { showWizardStep(2); });
  }

  bindStep3CopyButtons(root);
}

function renderCandidateList(root) {
  var container = root.querySelector('#step2CandidateList');
  if (!container) return;

  if (!State.candidates || !State.candidates.length) {
    container.innerHTML = '<div style="padding:12px;color:var(--ink-faint);font-size:13px">Run analysis to see candidate scores.</div>';
    return;
  }

  var html = '';
  for (var i = 0; i < State.candidates.length; i++) {
    var c = State.candidates[i];
    html += '<div class="list__item" style="display:flex;justify-content:space-between;align-items:center">' +
      '<div style="display:flex;align-items:center;gap:8px">' +
        '<span style="font-family:var(--mono);font-size:12px">' + escapeHtml(c.id) + '</span>' +
        (c.id === State.selectedCandidateId ? '<span class="tag tag--accent">SELECTED</span>' : '') +
      '</div>' +
      '<span style="font-size:11px;color:var(--ink-faint);font-family:var(--mono)">score=' + c.score + '  nllm=' + (c.non_llm_node_ratio != null ? c.non_llm_node_ratio : 0) + '</span>' +
    '</div>';
  }
  container.innerHTML = html;
}

function renderWarningList(root) {
  var container = root.querySelector('#step2WarningList');
  if (!container) return;

  if (!State.warnings || !State.warnings.length) {
    container.innerHTML = '<li class="warning-item">No warnings. Run validation before generating.</li>';
    return;
  }

  var html = '';
  for (var i = 0; i < State.warnings.length; i++) {
    html += '<li class="warning-item">' + escapeHtml(State.warnings[i]) + '</li>';
  }
  container.innerHTML = html;
}

function renderNodeEditor(root) {
  var container = root.querySelector('#step2NodeList');
  if (!container) return;

  var steps = State.currentSpec && State.currentSpec.steps;
  if (!steps || !steps.length) {
    container.innerHTML = '<div style="padding:12px;color:var(--ink-faint);font-size:13px">No nodes yet. Run analysis first.</div>';
    return;
  }

  var html = '';
  for (var idx = 0; idx < steps.length; idx++) {
    var step = steps[idx];
    html += '<div class="node-card" data-node-idx="' + idx + '">' +
      '<div class="node-card__header" data-toggle-node="' + idx + '">' +
        '<div class="node-card__header-left">' +
          '<span class="tag">' + escapeHtml((step.type || 'unknown').toUpperCase()) + '</span>' +
          '<span class="node-card__title">' + escapeHtml(step.title || step.id || 'node') + '</span>' +
          '<span style="font-size:11px;color:var(--ink-faint);font-family:var(--mono)">#' + escapeHtml(step.id || '') + '</span>' +
        '</div>' +
        '<span class="node-card__chevron">&#9660;</span>' +
      '</div>' +
      '<div class="node-card__body">' +
        '<div class="field">' +
          '<label class="field__label">Title</label>' +
          '<input class="input node-edit-title" type="text" value="' + escapeHtml(step.title || step.id || '') + '" placeholder="Node title" data-node-idx="' + idx + '">' +
        '</div>' +
        (step.prompt !== undefined ?
          '<div class="field">' +
            '<label class="field__label">Prompt</label>' +
            '<textarea class="textarea node-edit-prompt" placeholder="Node prompt" data-node-idx="' + idx + '" style="min-height:80px">' + escapeHtml(step.prompt || '') + '</textarea>' +
          '</div>' : '') +
        (step.config && typeof step.config === 'object' ?
          '<div class="field">' +
            '<label class="field__label">Config JSON</label>' +
            '<textarea class="textarea node-edit-config" placeholder="Node config JSON" data-node-idx="' + idx + '" style="min-height:80px;font-family:var(--mono);font-size:12px">' + escapeHtml(JSON.stringify(step.config, null, 2)) + '</textarea>' +
            '<div class="field__hint config-hint" data-node-idx="' + idx + '">Edit then blur to save.</div>' +
          '</div>' : '') +
      '</div>' +
    '</div>';
  }
  container.innerHTML = html;
}

function bindStep2Events(root) {
  var toggleHeaders = root.querySelectorAll('[data-toggle-node]');
  for (var i = 0; i < toggleHeaders.length; i++) {
    toggleHeaders[i].addEventListener('click', function() {
      var card = this.closest('.node-card');
      if (card) card.classList.toggle('open');
    });
  }

  var titleInputs = root.querySelectorAll('.node-edit-title');
  for (var j = 0; j < titleInputs.length; j++) {
    titleInputs[j].addEventListener('input', function() {
      var idx = Number(this.getAttribute('data-node-idx'));
      if (State.currentSpec && State.currentSpec.steps && State.currentSpec.steps[idx]) {
        State.currentSpec.steps[idx].title = this.value.trim() || State.currentSpec.steps[idx].id || '';
        var card = root.querySelector('.node-card[data-node-idx="' + idx + '"]');
        if (card) {
          var titleEl = card.querySelector('.node-card__title');
          if (titleEl) titleEl.textContent = State.currentSpec.steps[idx].title;
        }
      }
    });
  }

  var promptInputs = root.querySelectorAll('.node-edit-prompt');
  for (var k = 0; k < promptInputs.length; k++) {
    promptInputs[k].addEventListener('input', function() {
      var idx = Number(this.getAttribute('data-node-idx'));
      if (State.currentSpec && State.currentSpec.steps && State.currentSpec.steps[idx]) {
        State.currentSpec.steps[idx].prompt = this.value;
      }
    });
  }

  var configInputs = root.querySelectorAll('.node-edit-config');
  for (var m = 0; m < configInputs.length; m++) {
    configInputs[m].addEventListener('change', function() {
      var idx = Number(this.getAttribute('data-node-idx'));
      var hint = root.querySelector('.config-hint[data-node-idx="' + idx + '"]');
      try {
        if (State.currentSpec && State.currentSpec.steps && State.currentSpec.steps[idx]) {
          State.currentSpec.steps[idx].config = JSON.parse(this.value || '{}');
        }
        if (hint) hint.textContent = 'Saved.';
      } catch (e) {
        if (hint) hint.textContent = 'Invalid JSON — not saved.';
      }
    });
  }

  var expandBtn = root.querySelector('#step2ExpandAll');
  if (expandBtn) {
    expandBtn.addEventListener('click', function() {
      var cards = root.querySelectorAll('.node-card');
      for (var n = 0; n < cards.length; n++) { cards[n].classList.add('open'); }
    });
  }

  var collapseBtn = root.querySelector('#step2CollapseAll');
  if (collapseBtn) {
    collapseBtn.addEventListener('click', function() {
      var cards = root.querySelectorAll('.node-card');
      for (var p = 0; p < cards.length; p++) { cards[p].classList.remove('open'); }
    });
  }

  var backBtns = root.querySelectorAll('[data-goto-step="1"]');
  for (var q = 0; q < backBtns.length; q++) {
    backBtns[q].addEventListener('click', function() { showWizardStep(1); });
  }

  var nextBtns = root.querySelectorAll('[data-goto-step="3"]');
  for (var r = 0; r < nextBtns.length; r++) {
    nextBtns[r].addEventListener('click', function() {
      refreshStep3(root);
      showWizardStep(3);
    });
  }

  var validateBtn = root.querySelector('#builderValidateBtn');
  if (validateBtn) {
    validateBtn.addEventListener('click', async function() {
      if (!State.currentSpec) return;
      State.phase = 'validating';
      updateTopbar();
      try {
        var data = await api.validateSpec(State.currentSpec);
        State.warnings = (data.errors || []).concat(data.warnings || []);
        renderWarningList(root);
        State.phase = data.ok ? 'analyzed' : 'invalid';
        showToast(data.ok ? 'Spec is valid!' : 'Spec has warnings — review before generating.', data.ok ? 'success' : 'error');
      } catch (err) {
        showToast('Validation failed: ' + err.message, 'error');
        State.phase = 'analyzed';
      } finally {
        updateTopbar();
        syncBuilderControls(root);
      }
    });
  }
}

function syncStep3Yaml(root) {
  var preview = root.querySelector('#step3YamlPreview');
  if (!preview) return;

  if (State.yamlContent) {
    preview.textContent = State.yamlContent;
    var copyBtns = root.querySelectorAll('#step3CopyBtn, #step3CopyTopBtn');
    for (var i = 0; i < copyBtns.length; i++) { copyBtns[i].disabled = false; }
    var dl = root.querySelector('#step3DownloadLink');
    if (dl) dl.style.display = '';
  }
}

function bindStep3CopyButtons(root) {
  async function copyHandler() {
    if (!State.yamlContent) return;
    var ok = await copyToClipboard(State.yamlContent);
    showToast(ok ? 'YAML copied to clipboard!' : 'Copy failed — select and copy manually.', ok ? 'success' : 'error');
    var btn = root.querySelector('#step3CopyBtn');
    if (btn) {
      var orig = btn.textContent;
      btn.textContent = 'Copied!';
      btn.style.color = 'var(--success)';
      setTimeout(function() { btn.textContent = orig; btn.style.color = ''; }, 1500);
    }
  }

  var copyBtn = root.querySelector('#step3CopyBtn');
  if (copyBtn) copyBtn.addEventListener('click', copyHandler);
  var copyTop = root.querySelector('#step3CopyTopBtn');
  if (copyTop) copyTop.addEventListener('click', copyHandler);
}

async function copyToClipboard(text) {
  if (!text) return false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (e) {}
  try {
    var el = document.createElement('textarea');
    el.value = text;
    el.setAttribute('readonly', 'true');
    el.style.position = 'fixed'; el.style.left = '-9999px'; el.style.top = '0';
    document.body.appendChild(el);
    el.select();
    var ok = document.execCommand('copy');
    el.remove();
    return !!ok;
  } catch (e) {
    return false;
  }
}

async function handleGenerate(root) {
  if (!State.currentSpec) {
    showToast('No workflow spec to generate. Run analysis first.', 'error');
    return;
  }

  State.phase = 'generating';
  updateTopbar();
  syncBuilderControls(root);

  var btn = root.querySelector('#builderGenerateBtn');
  var origText = btn.textContent;
  btn.textContent = 'Generating...';
  btn.disabled = true;

  var msgEl = root.querySelector('#step3ResultMsg');
  if (msgEl) msgEl.textContent = 'Generating YAML...';

  try {
    var answersEl = root.querySelector('#builderAnswers');
    var answersRaw = answersEl ? answersEl.value.trim() : '';
    var answers = answersRaw ? answersRaw.split('\n').map(function(s) { return s.trim(); }).filter(Boolean) : [];

    var maxExecEl = root.querySelector('#builderMaxExecNodes');
    var maxExecRaw = maxExecEl ? maxExecEl.value.trim() : '';

    var budgetEl = root.querySelector('#builderBudget');
    var importEl = root.querySelector('#step3AutoImport');

    var payload = {
      scene_key: State.sceneKey,
      scene_label: State.sceneLabel,
      app_name: (root.querySelector('#step3AppName') ? root.querySelector('#step3AppName').value.trim() : ''),
      description: (root.querySelector('#step3AppDesc') ? root.querySelector('#step3AppDesc').value.trim() : ''),
      answers: answers,
      workflow_spec: State.currentSpec,
      requirement: State.currentRequirement,
      strict_validation: true,
      budget_level: budgetEl ? budgetEl.value : 'balanced',
      max_exec_nodes: maxExecRaw ? Number(maxExecRaw) : null,
      import_mode: (importEl && importEl.checked) ? 'download_and_import' : 'download_only',
      auto_import_to_dify: !!(importEl && importEl.checked)
    };

    var data = await api.generate(payload);

    State.yamlContent = data.yaml_content || '';
    State.phase = 'generated';

    if (data.workflow_spec) State.currentSpec = data.workflow_spec;

    syncStep3Yaml(root);
    if (msgEl) msgEl.textContent = data.message + ' (' + data.filename + ')';

    var dl = root.querySelector('#step3DownloadLink');
    if (dl && data.download_url) {
      dl.href = data.download_url;
      dl.style.display = '';
    }

    var importStatus = data.dify_import_status;
    if (importStatus === 'success') {
      showToast('Successfully imported to Dify!', 'success');
    } else if (importStatus === 'failed') {
      showToast('Dify import failed — YAML is available for download.', 'error');
    } else {
      showToast('YAML generated successfully!', 'success');
    }
  } catch (err) {
    showToast('Generation failed: ' + err.message, 'error');
    State.phase = 'invalid';
    if (msgEl) msgEl.textContent = 'Generation failed. Check warnings and try again.';
  } finally {
    btn.textContent = origText;
    btn.disabled = false;
    updateTopbar();
    syncBuilderControls(root);
  }
}

Router.register('#/builder', renderBuilder);

// ── Artifacts View ──
function renderArtifacts(root) {
  State.phase = 'idle';
  updateTopbar();

  root.innerHTML = '<div class="page">' +
    '<div class="section__header">' +
      '<h2 class="section__title">Artifacts</h2>' +
      '<p class="section__desc">Previously generated workflow analysis artifacts</p>' +
    '</div>' +
    '<div id="artifactListContainer">' +
      '<div class="loading-overlay">' +
        '<div class="spinner spinner--lg"></div>' +
        '<div class="loading-overlay__text">Loading artifacts...</div>' +
      '</div>' +
    '</div>' +
  '</div>';

  loadArtifactList(root);
}

async function loadArtifactList(root) {
  var container = root.querySelector('#artifactListContainer');
  try {
    var res = await fetch('/artifact-list');
    if (!res.ok) throw new Error('Failed to load artifacts');
    var data = await res.json();
    var artifacts = data.artifacts || [];

    if (!artifacts.length) {
      container.innerHTML = '<div class="empty-state">' +
        '<div class="empty-state__icon">📁</div>' +
        '<div class="empty-state__title">No artifacts yet</div>' +
        '<div class="empty-state__desc">Generate a workflow to see it here.</div>' +
        '<button class="btn btn--primary" style="margin-top:16px" onclick="window.location.hash=\'#/builder\'">Create Your First Workflow</button>' +
      '</div>';
      return;
    }

    var html = '<div style="display:flex;flex-direction:column;gap:8px">';
    for (var i = 0; i < artifacts.length; i++) {
      var a = artifacts[i];
      html += '<div class="card card--clickable" data-artifact-id="' + escapeHtml(a.id) + '" style="display:flex;align-items:center;justify-content:space-between">' +
        '<div>' +
          '<div style="font-weight:600;margin-bottom:2px">' + escapeHtml(a.label || a.id) + '</div>' +
          '<div style="font-size:12px;color:var(--ink-faint);font-family:var(--mono)">' + escapeHtml(a.id) + '</div>' +
        '</div>' +
        '<div style="text-align:right">' +
          '<div style="font-size:12px;color:var(--ink-dim)">' + escapeHtml(a.date || '') + '</div>' +
          (a.node_count ? '<div style="font-size:11px;color:var(--ink-faint)">' + a.node_count + ' nodes</div>' : '') +
        '</div>' +
      '</div>';
    }
    html += '</div>';
    container.innerHTML = html;

    var cards = container.querySelectorAll('.card--clickable');
    for (var j = 0; j < cards.length; j++) {
      cards[j].addEventListener('click', function() {
        var id = this.getAttribute('data-artifact-id');
        Router.navigate('#/artifact/' + id);
      });
    }
  } catch (err) {
    container.innerHTML = '<div class="empty-state">' +
      '<div class="empty-state__title">Could not load artifacts</div>' +
      '<div class="empty-state__desc">' + escapeHtml(err.message) + '</div>' +
    '</div>';
  }
}

Router.register('#/artifacts', renderArtifacts);

// ── Artifact Detail View ──
function renderArtifactDetail(root) {
  var hash = window.location.hash;
  var id = hash.split('/artifact/')[1];
  if (id) id = id.split('?')[0];

  root.innerHTML = '<div class="page">' +
    '<div style="margin-bottom:var(--gap-lg)">' +
      '<button class="btn btn--ghost" onclick="window.history.back()">' +
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="15 18 9 12 15 6"/></svg>' +
        'Back' +
      '</button>' +
    '</div>' +
    '<div id="artifactDetailContent">' +
      '<div class="loading-overlay">' +
        '<div class="spinner spinner--lg"></div>' +
        '<div class="loading-overlay__text">Loading artifact...</div>' +
      '</div>' +
    '</div>' +
  '</div>';

  loadArtifactDetail(root, id);
}

async function loadArtifactDetail(root, id) {
  var container = root.querySelector('#artifactDetailContent');
  try {
    var data = await api.getArtifact(id);
    var spec = data.workflow_spec || {};
    var req = data.requirement || {};
    var steps = spec.steps || [];
    var edges = spec.edges || [];

    var meta = spec.meta || {};
    var planningMode = meta.planning_mode || data.planning_mode || '';

    var html = '<div class="section__header">' +
      '<h2 class="section__title">' + escapeHtml(spec.workflow_name || (req && req.app_name) || id) + '</h2>' +
      '<p class="section__desc">' +
        '<span class="tag">' + steps.length + ' nodes</span> ' +
        '<span class="tag">' + edges.length + ' edges</span>' +
        (planningMode ? ' <span class="tag">' + escapeHtml(planningMode) + '</span>' : '') +
      '</p>' +
    '</div>';

    html += '<div class="grid-2" style="margin-bottom:var(--gap-lg)">' +
      '<div class="card">' +
        '<div class="card__header"><div class="card__title">Scene</div></div>' +
        '<div style="font-size:15px;font-weight:500">' + escapeHtml((req && req.scene) || spec.scene || 'generic') + '</div>' +
        (spec.description ? '<div style="font-size:13px;color:var(--ink-dim);margin-top:4px">' + escapeHtml(spec.description) + '</div>' : '') +
      '</div>' +
      '<div class="card">' +
        '<div class="card__header"><div class="card__title">Meta</div></div>' +
        '<div style="font-size:12px;font-family:var(--mono);color:var(--ink-dim);line-height:1.8">' +
          '<div>ID: ' + escapeHtml(id) + '</div>' +
          (data.planning_mode ? '<div>Mode: ' + escapeHtml(data.planning_mode) + '</div>' : '') +
          (data.selected_candidate_id ? '<div>Candidate: ' + escapeHtml(data.selected_candidate_id) + '</div>' : '') +
          (data.repair_rounds !== undefined ? '<div>Repairs: ' + data.repair_rounds + '</div>' : '') +
        '</div>' +
      '</div>' +
    '</div>';

    html += '<div class="card" style="margin-bottom:var(--gap-lg)">' +
      '<div class="card__header"><div class="card__title">Nodes</div></div>' +
      '<div class="node-list">';

    for (var i = 0; i < steps.length; i++) {
      var s = steps[i];
      html += '<div class="node-card">' +
        '<div class="node-card__header" data-toggle-node>' +
          '<div class="node-card__header-left">' +
            '<span class="tag">' + escapeHtml((s.type || 'unknown').toUpperCase()) + '</span>' +
            '<span class="node-card__title">' + escapeHtml(s.title || s.id || 'node') + '</span>' +
          '</div>' +
          '<span class="node-card__chevron">&#9660;</span>' +
        '</div>' +
        '<div class="node-card__body">' +
          '<pre style="font-size:12px;color:var(--ink-dim);white-space:pre-wrap;line-height:1.6">' + escapeHtml(JSON.stringify(s, null, 2)) + '</pre>' +
        '</div>' +
      '</div>';
    }
    html += '</div></div>';

    html += '<div class="card">' +
      '<div class="card__header"><div class="card__title">Edges</div></div>' +
      '<div style="font-family:var(--mono);font-size:12px;color:var(--ink-dim);line-height:1.8">';

    if (edges.length) {
      for (var j = 0; j < edges.length; j++) {
        var e = edges[j];
        html += '<div>' + escapeHtml(e.source) + ' → ' + escapeHtml(e.target) + (e.branch ? ' [' + escapeHtml(e.branch) + ']' : '') + '</div>';
      }
    } else {
      html += '<div style="color:var(--ink-faint)">No edges</div>';
    }
    html += '</div></div>';

    container.innerHTML = html;

    var toggleHeaders = container.querySelectorAll('[data-toggle-node]');
    for (var k = 0; k < toggleHeaders.length; k++) {
      toggleHeaders[k].addEventListener('click', function() {
        var card = this.closest('.node-card');
        if (card) card.classList.toggle('open');
      });
    }
  } catch (err) {
    container.innerHTML = '<div class="empty-state">' +
      '<div class="empty-state__title">Failed to load artifact</div>' +
      '<div class="empty-state__desc">' + escapeHtml(err.message) + '</div>' +
    '</div>';
  }
}

Router.register('#/artifact/', renderArtifactDetail);
