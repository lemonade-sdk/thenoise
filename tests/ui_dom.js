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
const CHIPS = args.includes('--chips') ? args[args.indexOf('--chips') + 1] : null;
const RUNS = args.includes('--runs') ? Number(args[args.indexOf('--runs') + 1])
           : args.includes('--run') ? 1 : 0;
/* A story the page is walked through, so a bug that needs a run, a pick and another run in
   that order can be reproduced at all: `--script run,run,pick,run`. */
const SCRIPT = args.includes('--script') ? args[args.indexOf('--script') + 1].split(',') : null;
const TYPE = args.includes('--type') ? args[args.indexOf('--type') + 1] : null;
/* `--drag steps=27` moves a track; `--tap output_format=webp` presses a segment cell. Both
   are followed by the usual `--runs`/`--script`, so the request shows whether the widget
   wrote the setting or only moved its own pixels. */
const DRAG = args.includes('--drag') ? args[args.indexOf('--drag') + 1] : null;
const TAP = args.includes('--tap') ? args[args.indexOf('--tap') + 1] : null;
/* `--knob 40` drags the first knob track the loaded medium published to 40% of its rails and
   reports how the accent was painted: a thumb that moves without the paint is the bug. */
/* `--toggle refs` moves a slot's switch — off means the run is not an edit — and says what the
   slot still holds afterwards, which is the promise that makes switching off safe. */
/* `--refine steps=8,denoise=0.3` presses the Upscale action over a finished picture, fills the
   panel and runs it: the request that follows must be the picture's own settings plus the
   cleaning, which is the whole promise of the panel. */
const REFINE = args.includes('--refine') ? args[args.indexOf('--refine') + 1] : null;
const ASREF = args.includes('--asref');
const OPTIMIZE = args.includes('--optimize') ? args[args.indexOf('--optimize') + 1] : null;
/* Quick answers, in the order named: each is a press of a button, so a test may press several. */
const QUICKS = [];
args.forEach((one, at) => { if (one === '--quick') QUICKS.push(args[at + 1]); });
const DETACH = args.includes('--detach') ? args[args.indexOf('--detach') + 1] : null;
const PIXEL = args.includes('--pixel') ? args[args.indexOf('--pixel') + 1] : null;
const KNOB = args.includes('--knob') ? Number(args[args.indexOf('--knob') + 1]) : null;
/* Steps through the top bar: `--view upscale,generate` leaves for a tool and comes back. */
const VIEW = args.includes('--view') ? args[args.indexOf('--view') + 1].split(',') : null;

const {HEALTH, ROUTES, job} = require('./ui_stub')(MEDIUM);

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
let swapFrames = 0;
let jobFrames = 0;
const reply = (body) => Promise.resolve({
  ok: true, status: 200, json: async () => body, text: async () => '',
  blob: async () => new window.Blob(['bytes'], {type: 'image/png'}),
});
window.fetch = (url, init) => {
  const where = String(url);
  requests.push(where);
  /* Every request body is kept: a setting that never reaches the wire is a setting the page only
     pretends to have, and the pixel half answers on a route that is not a job. */
  if (init && init.body) {
    try { sent[where] = JSON.parse(init.body); } catch (e) { sent[where] = String(init.body); }
  }
  if (where === '/jobs/job-1') {
    /* A job that reports the steps it has done, so the pace the line works out is worked out
       from answers a real server would have given. */
    jobFrames += 1;
    if (jobFrames <= 2) {
      return reply({status: 'running', model: 'image-a', resolved: {}, progress: {
        stage: 'sampling', step: jobFrames * 4, of: 12}});
    }
    return reply(job);
  }
  if (where === '/jobs/job-1/content') return reply(null);
  /* A model swap: the queue stops if asked, the weights read do not. */
  if (where === '/models/load' || where === '/models/unload') return reply({id: 'swap-1'});
  if (where === '/jobs/swap-1') {
    swapFrames += 1;
    const stages = ['queued', 'downloading', 'loading'];
    if (swapFrames > stages.length) {
      return reply({id: 'swap-1', kind: 'model', status: 'completed',
        progress: {stage: 'completed'}, resolved: {action: 'load', name: 'user.image-b'}});
    }
    return reply({id: 'swap-1', kind: 'model', status: 'running',
      progress: {stage: stages[swapFrames - 1], step: 0, of: 0},
      resolved: {action: 'load', name: 'user.image-b'}});
  }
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
/* jsdom has no media backend, so a clip the page hands to a <video> cannot play or load there —
   that is the harness's limit, not the page's. Anything else the virtual console raises while the
   page is running stays a fault. */
const NO_MEDIA = /HTMLMediaElement|Could not load video/;
dom.virtualConsole.on('jsdomError', (error) => {
  (listening && !NO_MEDIA.test(error.message) ? problems : jsdomNoise)
    .push(`dom: ${error.message}`);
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
/* A tick a person would have pressed, events and all: the card decides what its button means when
   the tick changes, so writing `.checked` in silence is not the same as asking. */
function tickHalf(p, which) {
  const box = $(p + which);
  box.checked = true;
  box.dispatchEvent(new window.Event('change', {bubbles: true}));
}

const HARNESS = '\nObject.assign(window, {FLOWS, FIELDS, PANES, applyModelState, showView, slotFiles, slotClear, showClip, clipWords});';
listening = true;
try {
  window.eval(scripts.map((one) => `\n/* ${one} */\n`
    + fs.readFileSync(path.join(UI, 'js', one), 'utf8')).join('\n') + HARNESS);
} catch (error) {
  problems.push('boot: ' + error.message);
}

const wait = (ms) => new Promise((done) => setTimeout(done, ms));
/* A run is over when the page hands the button back, not after a guessed number of
   milliseconds: a job that reports steps takes more than one poll to answer with a picture.
   A run that never started — a form the page refused — leaves the button alone, so the
   answer is immediate. */
const settleRun = async () => {
  const btn = $(window.FLOWS[MEDIUM].prefix + 'run');
  await wait(50);
  for (let i = 0; i < 60 && btn.disabled; i += 1) await wait(100);
};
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
      heads: panel ? [...panel.querySelectorAll(':scope > .group > .group-title')]
        .map(one => one.textContent.trim()) : [],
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
    lora_placeholder: ($(window.FLOWS[MEDIUM].prefix + 'lora_add')
      || $(window.FLOWS[MEDIUM].prefix + 'lora_specs')).placeholder,
    /* The containers the mounted selector offers — what the page would send, read off the
       select rather than off the source that builds it. */
    formats: [...($(window.FLOWS[MEDIUM].prefix + 'output_format') || {options: []}).options]
      .map((one) => one.value),
    lora_specs: $(window.FLOWS[MEDIUM].prefix + 'lora_specs').value,
    optimizations: (() => {
      const p = window.FLOWS[MEDIUM].prefix;
      const field = $(p + 'optimizations_field');
      const box = $(p + 'optimizations');
      const panel = box ? box.closest('.opt-panel') : null;
      return {
        hidden: !field || field.classList.contains('hidden'),
        value: box ? box.value : null,
        toggles: panel ? [...panel.querySelectorAll('.opt-toggles input')]
          .map((one) => [one.dataset.value, one.checked]) : [],
        quick: panel ? [...panel.querySelectorAll('[data-opt]')]
          .map((one) => one.dataset.opt) : [],
      };
    })(),
    refs_held: doc.querySelectorAll(
      `#${window.FLOWS[MEDIUM].prefix}refs_thumbs img`).length,
    lora_chips: [...doc.querySelectorAll(
      `#${window.FLOWS[MEDIUM].prefix}lora_chips .lora-chip`)]
      .map((one) => one.textContent.replace(/\s+/g, ' ').replace(/ ×$/, '').trim()),
    status: $(window.FLOWS[MEDIUM].prefix + 'timer_text').textContent.trim(),
    /* The nets the upscale card offers: an installed pool the card does not show is a card
       that cannot do the one thing it is for. */
    refine_halves: (() => {
      const p = window.FLOWS[MEDIUM].prefix;
      /* A flow whose stage has no ask of this kind draws no card at all: say so rather than
         reading a control that was never built. */
      if (!$(p + 'refine')) return null;
      const range = $(p + 'refine_scale_range');
      return {latent_offered: doc.body.classList.contains('refines_latent'),
              nets: [...($(p + 'pixel_upscaler') || {options: []}).options].map(o => o.value),
              net_disabled: !!$(p + 'pixel_upscaler').disabled,
              ticks: {model: $(p + 'refine_on').checked, model_disabled: $(p + 'refine_on').disabled,
                      pixel: $(p + 'pixel_on').checked, pixel_disabled: $(p + 'pixel_on').disabled},
              ends: range ? [range.min, range.max] : null,
              factor: range ? range.value : null,
              rail_dead: !!range.disabled,
              fields: {steps: $(p + 'refine_steps').disabled,
                       steps_why: $(p + 'refine_steps').title,
                       net: $(p + 'pixel_upscaler').disabled},
              ask_disabled: $(p + 'refine_run').disabled};
    })(),
    refine_nets: [...($(window.FLOWS[MEDIUM].prefix + 'pixel_upscaler') || {options: []})
      .options].map((one) => one.value),
    /* The detect row of the control-map rail: every kind the server can extract for. */
    cm_kinds: [...doc.querySelectorAll('.cm-kinds .seg-cell')].map(one => one.textContent),
    /* The three things a slide is made of: the box that holds the setting, the knob that mirrors
       it and the accent painted from it. A pick that moves one and not the other is the bug. */
    /* The size popup's own knob: it is written rather than dragged when a picture is re-picked. */
    slot_pair: [...doc.querySelectorAll('.slot-pair > .field')].map(one => one.id),
    clip_note: (() => {
      const note = $(`${window.FLOWS[MEDIUM].prefix}media_note`);
      return note ? {shown: !note.classList.contains('hidden'), words: note.textContent} : null;
    })(),
    ref_method: (() => {
      const one = $('ref_method');
      return one ? {value: one.value, options: [...one.options].map(o => o.value),
                    hidden: (one.closest('.row') || one).classList.contains('hidden')} : null;
    })(),
    knob: (() => {
      const one = doc.querySelector(`#flow-${MEDIUM} .range input[type=range]`);
      return one ? {id: one.id, value: one.value, min: one.min, max: one.max,
                    accent: one.parentElement.style.getPropertyValue('--f')} : null;
    })(),
    slide: (() => {
      const box = $('steps');
      const track = $('steps_range');
      return box && track ? {box: box.value, handle: track.value,
                             accent: track.parentElement.style.getPropertyValue('--f'),
                           max: track.max} : null;
    })(),
    lora_after_seed: (() => {
      const seed = $('seed');
      const lora = $('lora_specs');
      return !!seed && !!lora
        && !!(seed.compareDocumentPosition(lora) & 4);   // DOCUMENT_POSITION_FOLLOWING
    })(),
    /* What the resident block says about the model underneath its name. */
    resident_sub: $('model_resident_sub').textContent.trim(),
    /* The last line the progress row was allowed to say before the job ended. */
    pace: (() => {
      const p = window.FLOWS[MEDIUM].prefix;
      return {shown: !$(p + 'progress').classList.contains('hidden'),
              label: $(p + 'progress_label').textContent.trim()};
    })(),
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
    /* A control drawn with a text character instead of the icon set reads as a different
       app, and a button that lost its glyph is an empty box the user cannot name. */
    /* A slider or a row of cells that never writes the input underneath it looks right and
       sends nothing: the box carrying the field's id is the one that must move. */
    widgets: Object.fromEntries(Object.keys(window.FLOWS).map((one) => {
      const prefix = window.FLOWS[one].prefix;
      const slide = (name) => {
        const box = $(prefix + name);
        const track = box ? $(`${prefix}${name}_range`) : null;
        return box ? {value: box.value, handle: track ? track.value : null,
                      max: track ? track.max : null,
                      inert: track ? track.parentElement.classList.contains('inert') : null}
          : null;
      };
      const seg = (name) => {
        const box = $(prefix + name);
        if (!box || !box.parentElement.classList.contains('seg')) return null;
        return {value: box.value, cells: [...box.parentElement.querySelectorAll('.seg-cell')]
          .map(cell => [cell.dataset.value, cell.classList.contains('on'),
                        cell.getAttribute('aria-checked'), cell.tabIndex])};
      };
      return [one, {steps: slide('steps'), guidance: slide('guidance_scale'),
                    format: seg('output_format')}];
    })),
    /* Only one view may be on screen, and coming back to it must bring its own parts back:
       a bar that names no view hides all of them and the page reads as unstyled. */
    view: {
      shown: [...doc.querySelectorAll('.view')]
        .filter(one => !one.classList.contains('hidden')).map(one => one.id),
      active_tab: [...doc.querySelectorAll('.bar-tabs .tab')]
        .filter(one => one.classList.contains('active')).map(one => one.dataset.tab),
      run: shown($(window.FLOWS[MEDIUM].prefix + 'run')),
      stage: shown($(window.FLOWS[MEDIUM].prefix + 'stage')),
    },
    icons: {
      tabs: [...doc.querySelectorAll('.bar-tabs .tab')]
        .map(one => [one.textContent.trim(), !!one.querySelector('svg')]),
      prefs: !!doc.querySelector('#menu_btn svg'),
      chip_caret: !!doc.querySelector('.model-caret svg'),
      sidebar: !!doc.querySelector('#sidebar_icon svg'),
      theme: !!doc.querySelector('#theme_icon svg'),
      swap: [...doc.querySelectorAll('[id$=swap] svg')].length,
      tools: ['udownload', 'uinfo_btn', 'cm_download', 'cm_info_btn']
        .map((id) => [id, !!doc.getElementById(id).querySelector('svg')]),
      weight: doc.querySelector('.ic') ? doc.querySelector('.ic').getAttribute('stroke-width')
        : null,
      stray: [...doc.querySelectorAll('button, .model-caret, .menu-icon')]
        .filter((one) => /[\u2190-\u2BFF\u2600-\u27BF]/.test(one.textContent))
        .map((one) => one.id || one.className),
    },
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
  let report_after_ref = null;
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
  if (LORA !== null) {
    const box = $(window.FLOWS[MEDIUM].prefix + 'lora_specs');
    if (box) box.value = LORA;
  }
  /* Typed chips, so a test walks the same path a person does: the input commits on Enter. */
  if (CHIPS !== null) {
    const add = $(window.FLOWS[MEDIUM].prefix + 'lora_add');
    for (const one of CHIPS.split(',')) {
      if (!add) break;
      add.value = one;
      add.dispatchEvent(new window.KeyboardEvent('keydown', {key: 'Enter', bubbles: true}));
    }
    report.after_chips = state();
  }
  if (ATTACH) {
    const input = $(`${window.FLOWS[MEDIUM].prefix}${ATTACH}_input`);
    Object.defineProperty(input, 'files',
      {value: [new window.File(['pixels'], 'subject.png', {type: 'image/png'})], configurable: true});
    input.dispatchEvent(new window.Event('change', {bubbles: true}));
    await wait(60);
    report.attached_count = window.slotFiles(window.FLOWS[MEDIUM].prefix, ATTACH).length;
    report_after_attach = state();
  }
  if (DETACH) {
    window.slotClear(window.FLOWS[MEDIUM].prefix, DETACH);
    await wait(40);
    report.detached = {
      slot: DETACH,
      held: window.slotFiles(window.FLOWS[MEDIUM].prefix, DETACH).length,
      run_word: $(window.FLOWS[MEDIUM].prefix + 'run').textContent.trim(),
    };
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
  if (DRAG) {
    const [what, to] = DRAG.split('=');
    const track = $(`${window.FLOWS[MEDIUM].prefix}${what}_range`);
    track.value = to;
    track.dispatchEvent(new window.Event('input', {bubbles: true}));
    await wait(40);
    report.dragged = [what, to];
    report.after_drag = state();
  }
  if (KNOB !== null) {
    const track = window.document.querySelector(`#flow-${MEDIUM} .range input[type=range]`);
    const min = Number(track.min);
    const max = Number(track.max);
    const before = track.style.getPropertyValue('--fill');
    track.value = String(min + Math.round((max - min) * KNOB / 100));
    track.dispatchEvent(new window.Event('input', {bubbles: true}));
    await wait(40);
    report.knob = {
      percent: KNOB,
      before_paint: before,
      after_paint: track.parentElement.style.getPropertyValue('--f'),
      readout: $(track.id + '_val').value,
    };
  }
  if (TAP) {
    const [what, to] = TAP.split('=');
    const box = $(window.FLOWS[MEDIUM].prefix + what);
    const cell = box.parentElement.querySelector(`.seg-cell[data-value="${to}"]`);
    if (!cell) throw new Error(`${what} offers no choice ${to}`);
    cell.click();
    await wait(40);
    report.tapped = [what, to];
    report.after_tap = state();
  }
  if (VIEW) {
    const views = [];
    for (const one of VIEW) {
      const btn = doc.querySelector(`.bar-tabs [data-tab="${one}"]`)
        || doc.getElementById(`${one}_tab`);
      if (!btn) throw new Error(`the bar has no ${one} tab to click`);
      btn.click();
      await wait(60);
      views.push({tab: one, ...state()});
    }
    report.views = views;
  }
  if (SCRIPT) {
    listening = true;
    const steps = [];
    for (const step of SCRIPT) {
      if (step === 'run') {
        $(window.FLOWS[MEDIUM].prefix + 'run').click();
      } else if (step.startsWith('set=')) {
        /* `set=ref_method=index` in the middle of a story, once the page is up: a select rebuilt
           from the loaded model's capabilities forgets anything written to it before then. */
        const [, what, to] = step.split('=');
        const el = $(`${window.FLOWS[MEDIUM].prefix}${what}`);
        if (!el) throw new Error(`no field ${what}`);
        el.value = to;
        el.dispatchEvent(new doc.defaultView.Event('change', {bubbles: true}));
        el.dispatchEvent(new doc.defaultView.Event('input', {bubbles: true}));
        await wait(30);
      } else if (step.startsWith('drag=')) {
        /* `drag=steps=12` in the middle of a story, so two runs can carry two settings. */
        const [, what, to] = step.split('=');
        const track = $(`${window.FLOWS[MEDIUM].prefix}${what}_range`);
        if (!track) throw new Error(`no track for ${what}`);
        track.value = to;
        track.dispatchEvent(new doc.defaultView.Event('input', {bubbles: true}));
        await wait(30);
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
      await settleRun();
      steps.push({step, ...state()});
    }
    listening = false;
    report.steps = steps;
    report_after_run = steps[steps.length - 1];
  }
  /* The optimization switches, flipped in the order named, as a person taps them: each flip
     works against whatever the field already asks, which starts at the model's own answer. */
  if (OPTIMIZE !== null) {
    const p = window.FLOWS[MEDIUM].prefix;
    for (const one of OPTIMIZE.split(',')) {
      const flip = [...doc.querySelectorAll(`#${p}optimizations_toggles input`)]
        .find((many) => many.dataset.value === one);
      if (!flip) throw new Error(`${one} is not offered`);
      flip.click();
      await wait(40);
    }
    report.after_optimize = state();
  }
  for (const name of QUICKS) {
    const p = window.FLOWS[MEDIUM].prefix;
    const button = $(p + 'optimizations').closest('.opt-panel')
      .querySelector(`[data-opt="${name}"]`);
    if (!button) throw new Error(`${name} is not a quick answer`);
    button.click();
    await wait(40);
    report.after_quick = state();
  }
  if (RUNS) {
    listening = true;
    for (let i = 0; i < RUNS; i += 1) {
      $(window.FLOWS[MEDIUM].prefix + 'run').click();
      await settleRun();
      report_after_run = state();
      /* Between two runs, the way a person would: the picture on the stage is sent back as the
         reference of the run that follows it. */
      if (ASREF && (i + 1 < RUNS || RUNS === 1)) {
        const btn = $(window.FLOWS[MEDIUM].prefix + 'ref');
        if (btn && !btn.disabled) btn.click();
        await wait(400);
        report_after_ref = state();
      }
    }
    listening = false;
  }
  /* The two ways a setting comes back from elsewhere: a pick restoring a picture's numbers, and
     a person emptying one to leave it to the model. Both have to move the widgets, not just the
     boxes. */
  if (args.includes('--apply')) {
    for (const pair of args[args.indexOf('--apply') + 1].split(',')) {
      const [what, to] = pair.split('=');
      window.applySettings('', {[what]: Number.isNaN(Number(to)) ? to : Number(to)});
    }
    report.applied = state();
  }
  if (args.includes('--clip')) {
    /* What the stage says about a container the browser will not open. */
    const asked = args[args.indexOf('--clip') + 1];
    /* Only the refused container goes on stage: a playable one would start the media element,
       which jsdom does not implement and which says nothing about these words. */
    if (window.clipWords({output_format: asked})) {
      window.showClip(window.FLOWS[MEDIUM].prefix, 'about:blank', {output_format: asked});
    }
    report.clip = {...state(),
                   worded: Object.fromEntries(['mp4', 'webm', 'mkv']
                     .map(one => [one, window.clipWords({output_format: one})]))};
  }
  if (args.includes('--clear')) {
    for (const what of args[args.indexOf('--clear') + 1].split(',')) {
      const el = $(what);
      el.value = '';
      el.dispatchEvent(new doc.defaultView.Event('input', {bubbles: true}));
    }
    report.cleared = state();
  }
  if (args.includes('--slide')) {
    const track = $('steps_range');
    const before = track.parentElement.style.getPropertyValue('--f');
    track.value = args[args.indexOf('--slide') + 1];
    track.dispatchEvent(new doc.defaultView.Event('input', {bubbles: true}));
    report.slide = {before, after: track.parentElement.style.getPropertyValue('--f'),
                    box: $('steps').value, max: track.max};
  }
  if (args.includes('--detect')) {
    const wanted = args[args.indexOf('--detect') + 1];
    const row = $('cm_type').parentElement;
    const cell = [...row.querySelectorAll('.seg-cell')]
      .find(one => one.textContent.toLowerCase().includes(wanted.toLowerCase()));
    if (!cell) throw new Error(`nothing in the detect row matches ${wanted}: ${row.textContent}`);
    cell.click();
    report.detected = {
      value: $('cm_type').value,
      on: [...row.querySelectorAll('.seg-cell')].filter(one => one.classList.contains('on'))
        .map(one => one.textContent),
      methods: [...($('cm_model').options || [])].map(one => one.value),
      method_shown: !$('cm_model_field').classList.contains('hidden'),
    };
  }
  if (args.includes('--swap')) {
    const asked = () => ({
      label: $('model_progress_label').textContent.trim(),
      cancel_disabled: $('model_cancel').disabled,
      cancel_display: window.getComputedStyle($('model_cancel')).display,
      reason: $('model_timer_text').textContent.trim(),
    });
    report.swap = {};
    $('model_chip').click();
    await wait(300);
    [...$('model_list').children].find(one => !one.classList.contains('resident')).click();
    const line = (word) => `#${'model_progress_label'}`;
    const seen = async (word) => {
      for (let i = 0; i < 60; i += 1) {
        if ($('model_progress_label').textContent.includes(word)) return asked();
        await wait(100);
      }
      throw new Error(`the swap never said ${word}: ${$(line()).textContent}`);
    };
    report.swap.queued = asked();
    report.swap.fetching = await seen('fetching');
    report.swap.reading = await seen('reading');
  }
  if (args.includes('--models')) {
    /* The chooser reads its list over the wire, so the panel is opened and given the answer. */
    $('model_chip').click();
    await wait(400);
    report.models = state();
  }
  if (REFINE) {
    const p = window.FLOWS[MEDIUM].prefix;
    const box = $(`${p}refine`);
    $(`${p}upscale`).click();
    report.refine_opened = !box.classList.contains('hidden');
    for (const part of REFINE.split(',')) {
      const [key, value] = part.split('=');
      /* `model=` and the two refine knobs belong to the panel; anything else is written to the
         form the picture is answered from, which is what makes the seed travel with it. Naming a
         net or sizing the cleaning ticks the half it belongs to, as a person would. */
      const box = key === 'model' ? $(p + 'pixel_upscaler')
        : key === 'seed' ? $(p + 'seed') : $(p + `refine_${key}`);
      box.value = value;
      if (key === 'model') tickHalf(p, 'pixel_on');
      if (key === 'steps' || key === 'denoise') tickHalf(p, 'refine_on');
    }
    $(`${p}refine_run`).click();
    await wait(1200);
    report.refine_closed = box.classList.contains('hidden');
    report.refine_state = state();
  }
  if (PIXEL !== null) {
    const p = window.FLOWS[MEDIUM].prefix;
    const box = $(`${p}refine`);
    $(`${p}upscale`).click();
    report.pixel_opened = !box.classList.contains('hidden');
    /* `--pixel ""` opens the card and ticks nothing, which is the state the ask must refuse. */
    if (PIXEL) tickHalf(p, 'pixel_on');
    for (const part of PIXEL.split(',').filter(one => one !== '')) {
      const [key, value] = part.split('=');
      const target = key === 'model' ? $(p + 'pixel_upscaler') : $(p + 'refine_scale_range');
      target.value = value;
      target.dispatchEvent(new doc.defaultView.Event(
        key === 'model' ? 'change' : 'input', {bubbles: true}));
    }
    report.pixel_halves = state().refine_halves;
    $(`${p}refine_run`).click();
    /* Read before the answer lands: the ask over the picture must be put away for the duration,
       or a second press pays for the same minutes again. */
    report.while_running = $(p + 'upscale').disabled;
    await wait(600);
    report.pixel_closed = box.classList.contains('hidden');
    report.pixel_state = state();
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
  if (report_after_ref) report.after_ref = report_after_ref;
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
