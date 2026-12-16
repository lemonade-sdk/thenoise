const WHOLE = {whole: true, min: 1, must: 'be a positive whole number'};
const COUNT = {whole: true, min: 0, must: 'be a whole number of 0 or more'};
const REAL = {min: 0, must: 'be a number of 0 or more'};
const TAU = {min: 0, max: 1, must: 'be between 0 and 1'};
const ABOVE = {min: 0, above: true, must: 'be positive'};
const GRID = {grid: true, must: 'be numbers separated by commas, 1 down to 0'};

const DEFAULT_HINT = 'leave empty for the model default';

const FIELDS = {
  prompt: {label: 'Prompt', group: 'prompt', tab: {mesh: null, default: 'main'},
           kind: 'text', cls: 'prompt',
           placeholder: {image: 'Describe the image…', video: 'Describe the video…'}},
  negative_prompt: {label: 'Negative prompt', group: 'prompt',
                    tab: {mesh: null, default: 'main'}, kind: 'text', cls: 'prompt',
                    fold: 'Add a negative prompt'},
  lora_specs: {label: 'LoRA', group: 'prompt', tab: {default: 'main'}, kind: 'lora',
               cls: 'prompt', placeholder: 'type to add one',
               refuse: (value) => loraRefusals(value, loraRoles),
               info: (v) => formatLora(v)},
  seed: {label: 'Seed', group: 'prompt', tab: {default: 'main'}, kind: 'int', check: COUNT,
         placeholder: 'random', hint: 'leave empty for random'},

  duration: {label: 'Duration', group: 'length', tab: {image: null, mesh: null, default: 'main'},
             kind: 'real', check: ABOVE, step: 0.5, pair: true, note: 'seconds',
             info: (v) => Number(v).toFixed(2) + ' s'},

  width: {label: 'Width', group: 'canvas', tab: {mesh: null, default: 'main'}, kind: 'int',
          check: WHOLE, swap: true, readout: 'final_res'},
  height: {label: 'Height', group: 'canvas', tab: {mesh: null, default: 'main'}, kind: 'int',
           check: WHOLE},

  output_format: {label: 'Output', group: 'output', tab: {default: 'main'}, kind: 'select',
                  options: {image: ['png', 'webp', 'avif'], video: ['webm', 'mp4'],
                            mesh: ['glb', 'obj', 'stl']}},
  scale: {label: 'Export scale', group: 'output', tab: {mesh: 'main'}, kind: 'real',
          step: 0.1, placeholder: '1'},

  latents: {label: 'Detail level', group: 'shape', tab: {mesh: 'main'}, kind: 'int',
            check: WHOLE, modelOnly: true, control: 'select',
            menu: [['lean', 0.5], ['standard', 1], ['detailed', 2]]},

  steps: {label: 'Steps', group: 'sampling', tab: {default: 'sampling'}, kind: 'int',
          check: WHOLE, pair: true},
  guidance_scale: {label: 'Guidance', group: 'sampling', tab: {default: 'sampling'},
                   kind: 'real', check: REAL, step: 0.1},
  sampler: {label: 'Sampler', group: 'sampling', tab: {default: 'sampling'}, kind: 'select',
            pair: true},
  attention: {label: 'Attention', group: 'attention', tab: {default: 'sampling'},
              kind: 'select'},
  flow_shift: {label: 'Flow shift', group: 'sampling', tab: {default: 'sampling'},
               kind: 'real', check: ABOVE, step: 'any', resolved: true},
  sigmas: {label: 'Sigmas', group: 'sampling', tab: {default: 'sampling'}, kind: 'grid',
           check: GRID, wide: true, hint: 'leave empty for the model ladder',
           rivals: ['flow_shift'], quarrel: 'what ladder to walk', resolved: true},
  frames: {label: 'Frames', group: 'sampling',
              tab: {image: null, mesh: null, default: 'sampling'}, kind: 'int',
           check: WHOLE, metaKey: 'frame_count', resolved: true},
  fps: {label: 'FPS', group: 'sampling',
              tab: {image: null, mesh: null, default: 'sampling'}, kind: 'int',
        check: WHOLE, resolved: true},

  ref_method: {label: 'Reference method', group: 'reference',
              tab: {mesh: null, default: 'sampling'},
               kind: 'select', pair: true},
  kv_cache: {label: 'KV cache', group: 'reference', tab: {mesh: null, default: 'sampling'},
              kind: 'tri'},

  octree_resolution: {label: 'Voxel resolution', group: 'surface', tab: {mesh: 'cutting'},
                      kind: 'int', check: WHOLE, modelOnly: true, control: 'select',
                      pair: true,
                      menu: [['draft', 0.25], ['coarse', 0.5], ['standard', 1],
                             ['ultra', 2]]},
  bounds: {label: 'Bounding volume', group: 'surface', tab: {mesh: 'cutting'}, kind: 'real',
           modelOnly: true, control: 'select',
           menu: [['tight', 0.9], ['standard', 1], ['roomy', 1.2], ['wide', 1.5]]},
  mc_level: {label: 'Surface offset', group: 'surface', tab: {mesh: 'cutting'}, kind: 'real',
             modelOnly: true, control: 'select',
             info: (v) => v > 0 && v < 1 && Number.isInteger(1 / v) ? `1/${1 / v}` : v,
             menu: [['sharp', 0.5], ['standard', 1], ['fatten', 2], ['extra fatten', 4]]},

  /* The post-decode chain: out of the rails, because it is asked of a finished picture. */
  upscale: {group: 'upscale', tab: null, kind: 'tri', restore: fillUpscale,
            info: (v) => formatUpscale(v)},
  refine_steps: {group: 'upscale', tab: null, kind: 'int', check: COUNT, step: 1,
                 resolved: true},
  refine_denoise: {group: 'upscale', tab: null, kind: 'real', check: TAU, step: 0.05,
                   resolved: true},
  refine_sigmas: {group: 'upscale', tab: null, kind: 'grid', check: GRID, resolved: true},
  pixel_upscaler: {group: 'upscale', tab: null, kind: 'select', restore: fillPixelUpscaler},
};

const CONTROL = {text: 'textarea', int: 'number', real: 'number', grid: 'text',
                 select: 'select', tri: 'tri', lora: 'lora'};
const FULL_WIDTH = ['textarea', 'tri', 'lora'];

const RECORD_LABELS = {mode: 'Mode', frame_count: 'Frames', references: 'References',
                       picture: 'Reference image'};

const PANES = {};

/* Only fields: a dropzone is filled from its file and a knob set from the server, so their
   names do not belong where the field readers look for inputs. */
function buildPanes() {
  for (const flow of Object.values(FLOWS)) {
    PANES[flow.prefix] = Object.keys(FIELDS).filter((name) => tabOf(name, flow.prefix) !== null
      && !flow.slots.includes(name) && !flow.knobs.includes(name));
  }
}

function fieldLabel(name) {
  return (FIELDS[name] || {}).label || RECORD_LABELS[name] || name;
}

const pad = (html, at) => html.split('\n').map(line => (line ? at + line : line)).join('\n');

/* A field's answer per medium; null is the medium not asking at all. */
function forMedium(spec, medium) {
  if (spec === undefined || spec === null || typeof spec !== 'object'
      || Array.isArray(spec)) return spec;
  return medium in spec ? spec[medium] : spec.default ?? null;
}

const forField = (spec, prefix) => forMedium(spec, mediumOf(prefix));

const tabOf = (name, prefix) => forField(FIELDS[name].tab, prefix);

function controlOf(field) {
  return field.control || CONTROL[field.kind];
}

function inputHtml(prefix, name) {
  const field = FIELDS[name];
  const id = prefix + name;
  const control = controlOf(field);
  const asked = forField(field.placeholder, prefix)
    ?? (control === 'select' || control === 'tri' ? null : 'auto');
  const attrs = ` id="${id}"` + (asked ? ` placeholder="${asked}"` : '')
    + (field.fold ? ` aria-labelledby="${id}_fold_word"` : '');
  const menu = (choices) => `<select${attrs}>
  ${choices.map(([one, shown]) => `<option value="${one}">${shown}</option>`).join('\n  ')}
</select>`;
  if (control === 'tri') return menu([['', 'auto'], ['true', 'enabled'], ['false', 'disabled']]);
  if (control === 'select') {
    return menu([['', field.blank || 'auto']]
      .concat((forField(field.options, prefix) || []).map(one => [one, one])));
  }
  if (control === 'text') return `<input type="text"${attrs} autocomplete="off">`;
  if (control === 'textarea' || control === 'lora') {
    return `<textarea${attrs}${field.rows ? ` rows="${field.rows}"` : ''}></textarea>`;
  }
  const bound = field.check || {};
  return `<input type="number"${attrs}`
    + (bound.min === undefined ? '' : ` min="${bound.min}"`)
    + (bound.max === undefined ? '' : ` max="${bound.max}"`)
    + (field.step === undefined ? '' : ` step="${field.step}"`) + '>';
}

/* ---------- behind a bar ----------
   A fold keeps the part of a request most runs leave alone off the form. Closed, its bar
   prints what is inside, so nothing the page holds goes unnoticed. A folded field is still
   asked and still sent; the bar hides room, not intent. */
const FOLDS = {};

function foldHtml(id, words, body) {
  FOLDS[id] = words;
  return `<div class="fold" id="${id}_fold">
  <button class="fold-bar" id="${id}_fold_bar" aria-expanded="false"
    aria-controls="${id}_fold_body"><span id="${id}_fold_word">${words.closed}</span>
    <span class="fold-used" id="${id}_fold_used"></span>${icon('plus')}</button>
  <div class="fold-body hidden" id="${id}_fold_body">
${pad(body, '  ')}
  </div>
</div>`;
}

const folded = (id) => !$(`${id}_fold_body`) || $(`${id}_fold_body`).classList.contains('hidden');

function setFold(id, open) {
  if (!FOLDS[id]) return;
  $(`${id}_fold_body`).classList.toggle('hidden', !open);
  $(`${id}_fold_bar`).setAttribute('aria-expanded', String(open));
  $(`${id}_fold`).classList.toggle('open', open);
  $(`${id}_fold_word`).textContent = open ? FOLDS[id].open : FOLDS[id].closed;
  foldNote(id);
}

const openFold = (id) => { if (folded(id)) setFold(id, true); };

function foldNote(id) {
  const note = $(`${id}_fold_used`);
  if (note) note.textContent = folded(id) && FOLDS[id].used ? FOLDS[id].used() : '';
}

const ellipsis = (words) => (words.length > 28 ? `${words.slice(0, 28).trimEnd()}\u2026` : words);

function fieldHtml(prefix, name) {
  const field = FIELDS[name];
  const id = prefix + name;
  const note = forField(field.note, prefix);
  const box = `<div class="field${field.kind === 'lora' ? ' lora-field' : ''}" id="${id}_field">
  <label class="label" for="${id}">${field.label}${
    note ? ` <span class="hint">${note}</span>` : ''}</label>
  ${inputHtml(prefix, name)}${field.kind === 'lora'
    ? `\n  <div class="lora-roles" id="${prefix}lora_roles"></div>
  <div class="lora-ac" id="${prefix}lora_ac"></div>` : ''}
</div>`;
  return field.fold
    ? foldHtml(id, {closed: field.fold, open: field.label,
                    used: () => ellipsis(($(id) ? $(id).value : '').trim())}, box)
    : box;
}

function rowHtml(blocks) {
  return blocks.length > 1 ? `<div class="row">
${pad(blocks.join('\n'), '  ')}
</div>` : blocks[0];
}

const ASPECTS = ['1:1', '4:3', '3:2', '16:10', '16:9', '21:9'];

const SIZES = {
  image: {kind: 'area', label: 'Megapixels', unit: '', aspect: '1:1', start: 1,
          stops: [0.75, 1, 2, 4, 8, 16, 20]},
  video: {kind: 'side', label: 'Short side', unit: 'p', aspect: '16:9', start: 480,
          stops: [240, 360, 480, 720, 768, 1080, 1440]},
};

const chip = (attribute, label) =>
  `      <button class="res-chip ctrl" ${attribute}>${label}</button>`;

function calcHtml(prefix, first, second) {
  const sizes = forMedium(SIZES, mediumOf(prefix));
  return `<div class="res-calc" data-sizes="${prefix}${first},${prefix}${second}"
  data-kind="${sizes.kind}" data-aspect="${sizes.aspect}" data-start="${sizes.start}">
  <div class="res-set">
    <span class="label">Aspect</span>
    <div class="res-chips">
${ASPECTS.map(one => chip(`data-ratio="${one}"`, one)).join('\n')}
    </div>
  </div>
  <div class="res-set">
    <span class="label">${sizes.label}</span>
    <div class="res-chips">
${sizes.stops.map(one => chip(`data-stop="${one}"`, one + sizes.unit)).join('\n')}
    </div>
  </div>
  <div class="res-out"></div>
</div>`;
}

function swapHtml(prefix, first, second) {
  return `<div class="swap-row">
  ${pad(fieldHtml(prefix, first), '  ')}
  <div class="field swap-field">
    <span class="label" aria-hidden="true">&nbsp;</span>
    <button class="swap ctrl" id="${prefix}swap" title="Swap width and height"
      aria-label="Swap width and height">&#8646;</button>
  </div>
  ${pad(fieldHtml(prefix, second), '  ')}
  ${pad(calcHtml(prefix, first, second), '  ')}
</div>`;
}

/* Two fields to a row where one asks for it, a readout row when one owns it. */
function fieldsHtml(prefix, names, belongs) {
  const members = names.filter(belongs);
  const blocks = [];
  let pair = [];
  const flush = () => {
    if (pair.length) blocks.push(rowHtml(pair));
    pair = [];
  };
  for (let i = 0; i < members.length; i += 1) {
    const field = FIELDS[members[i]];
    if (field.swap && members[i + 1]) {
      flush();
      blocks.push(swapHtml(prefix, members[i], members[i + 1]));
      i += 1;
      continue;
    }
    if (field.wide || FULL_WIDTH.includes(controlOf(field)) || !field.pair) {
      flush();
      blocks.push(fieldHtml(prefix, members[i]));
      continue;
    }
    pair.push(fieldHtml(prefix, members[i]));
    if (pair.length === 2) flush();
  }
  flush();
  const readout = members.map(name => FIELDS[name].readout).find(one => one);
  if (readout) {
    blocks.push(`<div class="range">
  <span class="final-res" id="${prefix}${readout}"></span>
</div>`);
  }
  return blocks.join('\n');
}

/* ---------- reading it back ---------- */

/* A control asks nothing when the loaded model took it away, or has no use for it at all. */
function asking(prefix, name) {
  const el = $(prefix + name);
  return !el.disabled
    && !($(prefix + name + '_field') || el).classList.contains('hidden');
}

function fieldValues(prefix, names) {
  const body = {};
  for (const name of names) {
    const field = FIELDS[name];
    if (!asking(prefix, name)) continue;
    const el = $(prefix + name);
    const value = el.value;
    if (field.kind === 'text') { if (value) body[name] = value; }
    else if (field.kind === 'int' && value !== '') body[name] = parseInt(value, 10);
    else if (field.kind === 'real' && value !== '') body[name] = parseFloat(value);
    else if (field.kind === 'tri') {
      const asked = parseTriState(value);
      if (asked !== null) body[name] = asked;
    } else if (field.kind === 'select') {
      if (value) body[name] = value;
    } else if (field.kind === 'grid') {
      const grid = parseGrid(value);
      if (grid) body[name] = grid;
    } else if (field.kind === 'lora') {
      const specs = parseLora(value, loraRoles);
      if (specs) body[name] = specs;
    }
  }
  return body;
}

function parseGrid(value) {
  const parts = value.split(',').map(part => part.trim()).filter(part => part !== '');
  return parts.length ? parts.map(Number) : null;
}

const MODEL_EDGES = {};

function declareModelField(prefix, name, served) {
  MODEL_EDGES[name] = served || null;
  const input = $(prefix + name);
  if (!input) return;
  const field = FIELDS[name];
  if (field.menu) fillMenu(input, field, served || {});
  else for (const key of ['min', 'max', 'step']) {
    if (!served || served[key] === undefined) input.removeAttribute(key);
    else input[key] = served[key];
  }
}

function fillMenu(input, field, served, chosen = input.value) {
  const steps = [[field.blank || 'auto', '']];
  const base = served.default;
  const offered = [];
  if (typeof base === 'number') {
    for (const [word, ratio] of field.menu) {
      const scaled = base * ratio;
      const value = field.kind === 'int' ? Math.round(scaled)
                                         : Number(scaled.toPrecision(10));
      if (offside(served, value) || offered.includes(value)) continue;
      offered.push(value);
      steps.push([word, String(value)]);
    }
  }
  keepOption(steps, chosen);
  input.length = 0;
  for (const [shown, value] of steps) input.add(new Option(shown, value));
  input.value = chosen;
}

function keepOption(steps, value) {
  if (value === '' || value == null) return steps;
  const wanted = String(value);
  if (!steps.some(one => one[1] === wanted)) steps.push([wanted, wanted]);
  return steps;
}

function checkFields(prefix, names, fail) {
  for (const name of names) {
    const field = FIELDS[name];
    const el = $(prefix + name);
    if (!asking(prefix, name) || el.value === '') continue;
    const edges = MODEL_EDGES[name];
    if (field.refuse) {
      const refused = field.refuse(el.value);
      if (refused.length) return fail(refused[0]);
    }
    if (field.check && offside(field.check, el.value)) {
      return fail(fieldLabel(name).toLowerCase() + ' must ' + field.check.must
                  + ' (' + (field.hint || DEFAULT_HINT) + ')');
    }
    if (edges && offside(edges, el.value)) {
      return fail(fieldLabel(name).toLowerCase() + ' must ' + between(edges)
                  + ' (' + (field.hint || DEFAULT_HINT) + ')');
    }
  }
  return true;
}

const between = (edges) => edges.min !== undefined && edges.max !== undefined
  ? `be between ${edges.min} and ${edges.max}`
  : edges.max !== undefined ? `be at most ${edges.max}` : `be at least ${edges.min}`;

function offside(bound, value) {
  if (bound.grid) {
    return value.split(',').some(part => part.trim() !== '' && !Number.isFinite(Number(part)));
  }
  const number = Number(value);
  return !Number.isFinite(number) || (bound.whole && !Number.isInteger(number))
    || (bound.min !== undefined && number < bound.min)
    || (bound.above && number <= bound.min)
    || (bound.max !== undefined && number > bound.max);
}

function checkRivals(prefix, names, fail) {
  for (const name of names) {
    if (!asking(prefix, name) || $(prefix + name).value === '') continue;
    const rival = (FIELDS[name].rivals || [])
      .find(other => names.includes(other) && $(prefix + other).value !== '');
    if (rival) {
      return fail(fieldLabel(name).toLowerCase() + ' and '
                  + fieldLabel(rival).toLowerCase() + ' are two answers to '
                  + FIELDS[name].quarrel + ': send one of them');
    }
  }
  return true;
}

function checkPane(prefix, names, fail) {
  return checkFields(prefix, names, fail) && checkRivals(prefix, names, fail);
}

function paneFail(timerId, textId) {
  return (message) => {
    setTimer(timerId, textId, 'error', 'error: ' + message);
    return false;
  };
}

function fieldRows(meta, names) {
  const rows = [];
  for (const name of names) {
    const field = FIELDS[name];
    const value = meta[field.metaKey || name];
    if (value == null || value === '') continue;
    rows.push([fieldLabel(name), field.info ? field.info(value) : value, field.cls || '']);
  }
  return rows;
}

/* Hiding is the `.hidden` class, never the `hidden` attribute: the stylesheet sets `.row` and
   `.tab-panel` to flex, which outranks the attribute's browser rule. */
const SHOWN = '.field, .range, .check, .swap-row, .res-calc';

function shown(box) {
  const controls = Array.from(box.querySelectorAll(SHOWN));
  return controls.length > 0 && controls.some(one => !one.classList.contains('hidden'));
}

function tuck(box, away) {
  box.classList.toggle('hidden', away);
}

/* A capability applies by name, to every flow that asks that field. */
function eachField(name, fn) {
  for (const [prefix, names] of Object.entries(PANES)) {
    if (names.includes(name)) fn($(prefix + name));
  }
}

function refreshForm() {
  for (const id of Object.keys(FOLDS)) foldNote(id);
  for (const prefix of Object.keys(PANES)) {
    for (const pair of document.querySelectorAll(`[data-pane="${prefix}"] .row`)) {
      tuck(pair, !shown(pair));
    }
    refreshTabs(prefix);   /* panel visibility belongs to the strip */
  }
}

function fillFields(prefix, names, meta, from = 'run') {
  for (const name of names) {
    const field = FIELDS[name];
    if (field.resolved && from !== 'recipe') continue;
    const el = $(prefix + name);
    const value = meta[field.metaKey || name];
    if (value == null && from === 'recipe') continue;
    if (field.restore) field.restore(el, meta);
    else if (field.kind === 'text') el.value = value ?? '';
    else if (value != null) {
      if (field.menu) fillMenu(el, field, MODEL_EDGES[name] || {}, value);
      el.value = field.kind === 'lora' ? formatLoraInput(value, loraRoles)
               : field.kind === 'tri' ? (value ? 'true' : 'false')
               : value;
    }
  }
  refreshForm();
}

function fillUpscale(el, meta) {
  const upscale = meta.upscale;
  if (upscale == null) return;
  const passes = upscale.passes || [];
  el.value = (upscale === true || passes.some(pass => pass.domain === 'latent'))
    ? 'true' : 'false';
}

function fillPixelUpscaler(el, meta) {
  const pixel = ((meta.upscale || {}).passes || []).find(pass => pass.domain === 'pixel');
  if (pixel) el.value = pixel.name;
}

document.addEventListener('input', refreshForm);
