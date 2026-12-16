const fs = require('fs');
const path = require('path');
const {JSDOM} = require(process.env.JSDOM_PATH || '/tmp/domtest/node_modules/jsdom');

const UI = path.join(__dirname, '..', 'thenoise', 'ui');
const args = process.argv.slice(2);
const MEDIUM = args.find((one) => !one.startsWith('--')) || 'image';
const EMPTY = args.includes('--empty');
const SWITCH = args.includes('--switch') ? args[args.indexOf('--switch') + 1] : null;
const CLICK = args.includes('--click') ? args[args.indexOf('--click') + 1] : null;
const ATTACH = args.includes('--attach') ? args[args.indexOf('--attach') + 1] : null;
const LORA = args.includes('--lora') ? args[args.indexOf('--lora') + 1] : null;
const RUNS = args.includes('--runs') ? Number(args[args.indexOf('--runs') + 1])
           : args.includes('--run') ? 1 : 0;
/* A story the page is walked through, so a bug that needs a run, a pick and another run in
   that order can be reproduced at all: `--script run,run,pick,run`. */
const SCRIPT = args.includes('--script') ? args[args.indexOf('--script') + 1].split(',') : null;
const TYPE = args.includes('--type') ? args[args.indexOf('--type') + 1] : null;

/* One answer per medium, with the capabilities that make its options appear. */
const HEALTH = {
  image: {model_state: 'loaded', engine: 'an-image-engine', medium: 'image',
          recipe: 'builtin.image', pixel_channels: 3, models: [{name: 'image-a'}],
          samplers: ['euler', 'dpmpp_2m'], defaults: {steps: 28, width: 1024, height: 1024},
          capabilities: {image: {i2i: true}, kv_cache: true,
                         ref_methods: ['index', 'index_timestep_zero'],
                         attention_methods: ['auto', 'full', 'optimized']}},
  video: {model_state: 'loaded', engine: 'a-video-engine', medium: 'video',
          recipe: 'builtin.video', pixel_channels: 3, models: [{name: 'video-a'}],
          samplers: ['euler'],
          defaults: {steps: 50, width: 1280, height: 720, fps: 24, frames: 81, duration: 3.375},
          capabilities: {video: {i2v: true, flf2v: false, ref2v: true}, kv_cache: true,
                         ref_methods: ['index', 'index_timestep_zero'],
                         attention_methods: ['auto', 'full', 'optimized']}},
  other: {model_state: 'loaded', engine: 'another-image-engine', medium: 'image',
          recipe: 'builtin.image-other', pixel_channels: 3, models: [{name: 'image-b'}],
          samplers: ['euler'], defaults: {steps: 40},
          capabilities: {image: {}, attention_methods: ['auto']}},
  mesh: {model_state: 'loaded', engine: 'a-shape-engine', medium: 'mesh',
         recipe: 'builtin.mesh', pixel_channels: 3, models: [{name: 'mesh-a'}],
         defaults: {steps: 30, seed: 42},
         capabilities: {mesh: {i2d: true, mv2d: 1},
                        mesh_fields: {latents: {default: 4096, min: 256, max: 16384},
                                      octree_resolution: {default: 256, min: 64, max: 1024},
                                      bounds: {default: 1.0}, mc_level: {default: 0.5},
                                      smooth: {default: 1}}}},
};

const ROUTES = {
  '/lora': {loras: ['style', 'pose', '80s_fantasy_v11_wan_low_100'],
            roles: MEDIUM === 'video' ? ['dit', 'dit_low'] : ['dit']},
  '/upscalers': {upscalers: ['RealESRGAN'], scales: {RealESRGAN: 4}},
  '/postprocess': {options: [
    {name: 'saturation', label: 'Saturation', type: 'number', min: 0, max: 2, step: 0.05,
     default: 1},
    {name: 'enhance', label: 'Enhance', type: 'boolean', default: false}]},
  '/models': {models: [
    {name: 'image-a', full_name: 'builtin.image-a', medium: 'image', downloaded: true,
     loaded: true, components: {main: {present: true}}, defaults: {steps: 28}},
    {name: 'video-a', full_name: 'builtin.video-a', medium: 'video', downloaded: true,
     loaded: false, components: {main: {present: true}}, defaults: {steps: 50}},
    {name: 'mesh-a', full_name: 'builtin.mesh-a', medium: 'mesh', downloaded: true,
     loaded: false, components: {main: {present: true}}, defaults: {}}]},
  '/controlmaps': {controlmaps: {}, defaults: {}, detectors: {}, options: {}, missing: []},
};

const raw = fs.readFileSync(path.join(UI, 'index.html'), 'utf8');
const scripts = [...raw.matchAll(/<script src="static\/js\/([^"]+)"><\/script>/g)]
  .map((one) => one[1]);
const dom = new JSDOM(raw.replace(/<script src="[^"]*"><\/script>/g, ''),
  {url: 'http://localhost/', runScripts: 'dangerously', pretendToBeVisual: true});
const {window} = dom;
const doc = window.document;

let health = EMPTY ? Object.assign({}, HEALTH[MEDIUM], {model_state: 'empty', models: []})
                   : HEALTH[MEDIUM];
const requests = [];
/* The bodies behind the job submits: a setting that never reaches the wire is a setting the
   page only pretends to have. */
const sent = {};
/* One stub for every route the page asks. A job that finishes matters as much as the forms:
   without the submit, the poll and the bytes, the filmstrip and the buttons over the picture
   are never exercised. */
let jobMade = false;
const reply = (body) => Promise.resolve({
  ok: true, status: 200, json: async () => body, text: async () => '',
  blob: async () => new window.Blob(['bytes'], {type: 'image/png'}),
});
window.fetch = (url, init) => {
  const where = String(url);
  requests.push(where);
  if (init && init.body && /^\/jobs/.test(where)) {
    try { sent[where] = JSON.parse(init.body); } catch (e) { sent[where] = String(init.body); }
  }
  if (where === '/jobs/job-1') {
    return reply({status: 'completed', model: 'image-a',
                  resolved: {steps: 28, seed: 7412, width: 1024, height: 1024,
                             sampler: 'euler', guidance_scale: 4, output_format: 'png'}});
  }
  if (where === '/jobs/job-1/content') return reply(null);
  if (/^\/jobs(\/.*)?$/.test(where) && !where.endsWith('/cancel')) {
    jobMade = true;
    return reply({id: 'job-1'});
  }
  /* With nothing resident, /lora has no roles to answer with — the server's 503. */
  if (EMPTY && where === '/lora') {
    return Promise.resolve({
      ok: false, status: 503, json: async () => ({}), text: async () => 'no model is loaded',
      blob: async () => new window.Blob(['']),
    });
  }
  return reply(where === '/health' ? health : ROUTES[where] || {});
};
let objectUrls = 0;
const revoked = [];
window.URL.createObjectURL = () => `blob:stub-${++objectUrls}`;
window.URL.revokeObjectURL = (url) => { revoked.push(url); };
/* jsdom ships no image decoder, so a picture never finishes loading and every dropzone stays
   empty. A fake that reports a size stands in for the decoder; what the page then holds, names
   and sends is still its own code. */
window.Image = class {
  set src(value) {
    this._src = value;
    this.naturalWidth = 1024;
    this.naturalHeight = 1024;
    if (this.onload) this.onload();
  }
  get src() { return this._src; }
};
window.ResizeObserver = class { observe() {} };
window.HTMLCanvasElement.prototype.getContext = () => null;
window.HTMLElement.prototype.play = () => Promise.resolve();

const problems = [];
let listening = false;
/* Anything the page logs is a problem the test should see: a swallowed fetch failure, a caught
   exception, a stylesheet the DOM could not read. */
const realConsole = window.console;
['error', 'warn'].forEach((level) => {
  window.console[level] = (...rest) => {
    if (listening) problems.push(`${level}: ${rest.map(String).join(' ')}`);
    realConsole[level](...rest);
  };
});
const misses = new Set();
window.addEventListener('error', (event) => {
  if (listening) problems.push(String(event.message));
});
const jsdomNoise = [];
dom.virtualConsole.on('jsdomError', (error) => {
  (listening ? problems : jsdomNoise).push(`dom: ${error.message}`);
});

/* An input the page asks for that it never drew is the bug this harness exists for: the field
   silently disappears from the request. Only look while the page itself is running. */
const realGet = doc.getElementById.bind(doc);
doc.getElementById = (id) => {
  const el = realGet(id);
  if (!el && listening) {
    const from = (new Error().stack.split('\n')[3] || '');
    if (from.includes('eval at')) misses.add(id + '  ||  ' + from.replace(/^\s+at /, ''));
  }
  return el;
};
process.on('unhandledRejection', (reason) => {
  if (listening) problems.push('rejected: ' + (reason && reason.message || reason));
});

/* One eval: separate calls share no lexical scope, the page's scripts do. The tail hands over
   what a later eval could not see, so the app itself exports nothing. */
const HARNESS = '\nObject.assign(window, {FLOWS, FIELDS, PANES, applyModelState, showView, slotFiles});\n';
listening = true;
try {
  window.eval(scripts.map((one) => `\n/* ${one} */\n`
    + fs.readFileSync(path.join(UI, 'js', one), 'utf8')).join('\n') + HARNESS);
} catch (error) {
  problems.push('boot: ' + error.message);
}

const wait = (ms) => new Promise((done) => setTimeout(done, ms));
const $ = (id) => realGet(id);
const shown = (el) => !!el && !el.className.toString().split(' ').includes('hidden');

/* A field is *refused* when the loaded model or the flow took it away; a closed fold only
   hides it from the eye, so it stays asked, stays sent, and stays in the list below. The tab
   it sits on may itself be shut, which is not a refusal — hence the walk stopping there. */
const refused = (box, panel) => {
  if (box.classList.contains('hidden')) return true;
  for (let one = box.parentElement; one && one !== panel; one = one.parentElement) {
    if (one.classList.contains('hidden') && !one.classList.contains('fold-body')) return true;
  }
  return false;
};
const behindFold = (box) => {
  const body = box.closest('.fold-body');
  return !!body && body.classList.contains('hidden');
};

function tabsOf(label) {
  const prefix = window.FLOWS[label].prefix;
  return window.FLOWS[label].tabs.map((tab) => {
    const panel = $(`${prefix}panel_${tab.id}`);
    const boxes = panel ? [...panel.querySelectorAll('.field')] : [];
    const asked = (box) => !refused(box, panel)
      && !(box.querySelector('input, select, textarea') || {}).disabled;
    const nameOf = (box) => (box.id
      || (box.querySelector('[id]') || {id: ''}).id)
      .replace(/_field$/, '').replace(new RegExp('^' + prefix), '');
    const button = $(`${prefix}tab_${tab.id}`);
    return {
      id: tab.id,
      tab: shown(button),
      active: !!button && button.classList.contains('active'),
      aria_selected: button ? button.getAttribute('aria-selected') : null,
      panel: shown(panel),
      fields: boxes.filter(asked).map(nameOf).filter(Boolean),
      folded: boxes.filter((box) => asked(box) && behindFold(box)).map(nameOf).filter(Boolean),
      fold_words: boxes.filter(behindFold).map((box) => {
        const id = nameOf(box);
        const used = $(`${id}_fold_used`).textContent;
        return $(`${id}_fold_word`).textContent.trim() + (used ? ` \u00b7 ${used}` : '');
      }),
      label: (panel ? panel.querySelector('.field .label') : null)?.textContent.trim() || '',
      values: Object.fromEntries(boxes.filter(asked).map((box) => [nameOf(box),
        (box.querySelector('input, select, textarea') || {value: ''}).value])),
      knobs: panel ? panel.querySelectorAll('input, select').length
        - panel.querySelectorAll('.field input, .field select').length : 0,
    };
  });
}

function panesWithout(prefix) {
  return window.PANES[prefix].filter((name) => !realGet(prefix + name)
    && !realGet(prefix + name + '_input'));
}

function state() {
  return {
    flow_shown: Object.keys(window.FLOWS).filter((one) => shown($('flow-' + one))),
    run_word: $(window.FLOWS[MEDIUM].prefix + 'run').textContent.trim(),
    lora_words: $(window.FLOWS[MEDIUM].prefix + 'lora_roles').textContent.trim(),
    lora_ac: (() => {
      const box = $(window.FLOWS[MEDIUM].prefix + 'lora_ac');
      return {open: box.classList.contains('open'), items: box.querySelectorAll('.item').length};
    })(),
    status: $(window.FLOWS[MEDIUM].prefix + 'timer_text').textContent.trim(),
    requests: [...requests],
    /* What the stage is showing, and whether its bytes are still alive: a picture the page
       revoked the handle to is a blank stage and no error anywhere. */
    stage: Object.fromEntries(Object.keys(window.FLOWS).map((one) => {
      const media = $(window.FLOWS[one].prefix + 'media');
      const src = media ? media.getAttribute('src') : null;
      return [one, {src, gone: !src || src === '' ? null : revoked.includes(src)}];
    })),
    /* Every thumbnail the strip draws must still hold its bytes; a revoked one is a grey box
       to the user and no error anywhere. */
    strip_holds: Object.fromEntries(Object.keys(window.FLOWS).map((one) => [one,
      [...doc.querySelectorAll(`#${window.FLOWS[one].prefix}history_items .hist-item img`)]
        .map(img => ({src: img.getAttribute('src'), gone: revoked.includes(img.getAttribute('src'))}))])),
    revoked: [...revoked],
    sent: JSON.parse(JSON.stringify(sent)),
    /* A finished run must land in the stage's own filmstrip, or the result is unreachable. */
    strip: Object.fromEntries(Object.keys(window.FLOWS).map((one) => {
      const box = $(window.FLOWS[one].prefix + 'history');
      return [one, {shown: box ? !box.classList.contains('hidden') : null,
                    items: box ? box.querySelectorAll('.hist-item').length : 0}];
    })),
    stage_actions: Object.fromEntries(Object.keys(window.FLOWS).map((one) => {
      const prefix = window.FLOWS[one].prefix;
      return [one, [...doc.querySelectorAll(`#${prefix}stage .actions .ctrl`)]
        .filter(el => !el.classList.contains('hidden') && !el.disabled)
        .map(el => el.id.slice(prefix.length))];
    })),
    start_shown: shown($('start')),
    start_cards: [...doc.querySelectorAll('#start .start-card')].map((one) => one.textContent.trim()),
    tabs: Object.fromEntries(Object.keys(window.FLOWS).map((one) => [one, tabsOf(one)])),
    /* Every name a flow's pane list carries must have an input drawn for it: a field the page
       counts but never renders vanishes from the request without a sound. */
    panes_without_input: Object.fromEntries(Object.keys(window.PANES)
      .map((prefix) => [prefix || '(main)', panesWithout(prefix)])),
    looked_but_absent: [...misses],
    problems,
  };
}

(async () => {
  await wait(150);
  process.on('exit', () => {});
  const report = {asked: MEDIUM, first: state()};
  let report_after_attach = null;
  let report_after_run = null;
  let report_after_focus = null;
  let report_after_type = null;
  const FOCUS = args.includes('--focus');
  if (CLICK) {
    listening = true;
    const prefix = window.FLOWS[MEDIUM].prefix;
    $(`${prefix}tab_${CLICK}`).click();
    report.after_click = state();
    report.clicked = CLICK;
    listening = false;
  }
  const next = SWITCH === 'other' ? HEALTH.other : HEALTH[SWITCH];
  if (LORA !== null) $(window.FLOWS[MEDIUM].prefix + 'lora_specs').value = LORA;
  if (ATTACH) {
    const input = $(`${window.FLOWS[MEDIUM].prefix}${ATTACH}_input`);
    Object.defineProperty(input, 'files',
      {value: [new window.File(['pixels'], 'subject.png', {type: 'image/png'})], configurable: true});
    input.dispatchEvent(new window.Event('change', {bubbles: true}));
    await wait(60);
    report.attached_count = window.slotFiles(window.FLOWS[MEDIUM].prefix, ATTACH).length;
    report_after_attach = state();
  }
  if (TYPE) {
    const [what, ...rest] = TYPE.split('=');
    const box = $(window.FLOWS[MEDIUM].prefix + what);
    box.value = rest.join('=');
    box.dispatchEvent(new window.Event('input', {bubbles: true}));
    box.dispatchEvent(new window.Event('change', {bubbles: true}));
    await wait(40);
    report_after_type = state();
  }
  if (SCRIPT) {
    listening = true;
    const steps = [];
    for (const step of SCRIPT) {
      if (step === 'run') {
        $(window.FLOWS[MEDIUM].prefix + 'run').click();
      } else if (step === 'pick') {
        const items = doc.querySelectorAll(`#${window.FLOWS[MEDIUM].prefix}history_items .hist-item`
          + `,.${window.FLOWS[MEDIUM].prefix}hist-item`);
        const at = args.indexOf('--index');
        const wanted = at >= 0 ? Number(args[at + 1]) : 0;
        if (!items.length) throw new Error(`nothing in the filmstrip to pick at step ${step}`);
        items[Math.max(0, Math.min(items.length - 1, wanted))].click();
      } else {
        throw new Error(`unknown step ${step}`);
      }
      await wait(700);
      steps.push({step, ...state()});
    }
    listening = false;
    report.steps = steps;
    report_after_run = steps[steps.length - 1];
  }
  if (RUNS) {
    listening = true;
    for (let i = 0; i < RUNS; i += 1) {
      $(window.FLOWS[MEDIUM].prefix + 'run').click();
      /* Long enough for the submit, one poll and the result download to land. */
      await wait(700);
      report_after_run = state();
    }
    listening = false;
  }
  if (FOCUS) {
    const box = $(window.FLOWS[MEDIUM].prefix + 'lora_specs');
    box.focus();
    report_after_focus = state();
  }
  if (SWITCH) {
    $('prompt').value = 'a lighthouse at dusk';   /* what the user typed must survive a model */
    listening = false;
    misses.clear();
    problems.length = 0;
    health = next;
    listening = true;
    await window.applyModelState();
    await wait(80);
    report.after_switch = state();
    report.switched_to = SWITCH;
    report.switched_defaults = (health.defaults || {}).steps ?? null;
  }
  listening = false;
  if (report_after_attach) report.after_attach = report_after_attach;
  if (report_after_run) report.after_run = report_after_run;
  if (report_after_focus) report.after_focus = report_after_focus;
  if (report_after_type) report.after_type = report_after_type;
  if (jsdomNoise.length) report.jsdom_noise = jsdomNoise;
  console.log(JSON.stringify(report, null, 1));
  window.close();
  process.exit(0);   /* jsdom's animation frame loop would otherwise hold the process open. */
})().catch((error) => {
  console.log(JSON.stringify({fatal: String(error && error.stack || error), problems}));
  process.exit(1);
});
