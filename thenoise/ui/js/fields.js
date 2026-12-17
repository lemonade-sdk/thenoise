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
  /* A seed belongs with the words it replays, not with the size of the picture: the pair is
     what makes a run repeatable. */
  seed: {label: 'Seed', group: 'prompt', tab: {default: 'main'}, kind: 'int', check: COUNT,
         placeholder: 'random', hint: 'empty runs a fresh one each time'},
  lora_specs: {label: 'LoRA', group: 'lora', tab: {default: 'main'}, kind: 'lora',
               /* A result that ran with no LoRAs has none to show: without this the field keeps
                  whatever was in it, because a fill that finds no value writes nothing at all —
                  which is right for a knob and wrong for the row of chips, where the absence is
                  the answer. */
               restore: (el, meta) => {
                 const specs = meta.lora_specs;
                 el.value = specs == null ? '' : formatLoraInput(specs, loraRoles);
               },
               cls: 'prompt', placeholder: 'name — e.g. style 0.8, Enter to add',
               refuse: (value) => loraRefusals(value, loraRoles),
               info: (v) => formatLora(v)},

  duration: {label: 'Duration', group: 'length', tab: {image: null, mesh: null, default: 'main'},
             kind: 'real', check: ABOVE, step: 0.5, note: 'seconds',
             info: (v) => Number(v).toFixed(2) + ' s'},

  width: {label: 'Width', group: 'canvas', tab: {mesh: null, default: 'main'}, kind: 'int',
          check: WHOLE, swap: true},
  height: {label: 'Height', group: 'canvas', tab: {mesh: null, default: 'main'}, kind: 'int',
           check: WHOLE},

  output_format: {label: 'Format', group: 'output', tab: {default: 'main'}, kind: 'select',
                  seg: true, blank: false,
                  options: {image: ['png', 'webp', 'avif'], video: ['mp4', 'webm', 'mkv'],
                            mesh: ['glb', 'obj', 'stl']}},
  scale: {label: 'Export scale', group: 'output', tab: {mesh: 'main'}, kind: 'real',
          step: 0.1, placeholder: '1'},

  latents: {label: 'Detail level', group: 'shape', tab: {mesh: 'main'}, kind: 'int',
            check: WHOLE, modelOnly: true, control: 'select',
            menu: [['lean', 0.5], ['standard', 1], ['detailed', 2]]},

  /* A slide is drawn to a ceiling, not to what the widest net can swallow. The number box stays
     free and the server judges the ask; a value over the ceiling parks the knob at the end.
     Mesh is the case that trusts it -- its knobs arrive from `capabilities.mesh_fields` and those
     bounds win, so this is only ever the guess printed when a server says nothing. */
  steps: {label: 'Steps', group: 'render', tab: {default: 'sampling'}, kind: 'int',
          check: WHOLE, slide: {max: 80}},
  guidance_scale: {label: 'Guidance', group: 'render', tab: {default: 'sampling'},
                   kind: 'real', check: REAL, step: 0.1, slide: {max: 20}},
  sampler: {label: 'Sampler', group: 'sampler', tab: {default: 'sampling'}, kind: 'select'},
  flow_shift: {label: 'Flow shift', group: 'sampler', tab: {default: 'sampling'},
               kind: 'real', check: ABOVE, step: 'any', resolved: true},
  sigmas: {label: 'Sigmas', group: 'sampler', tab: {default: 'sampling'}, kind: 'grid',
           check: GRID, wide: true, hint: 'leave empty for the model ladder',
           rivals: ['flow_shift'], quarrel: 'what ladder to walk', resolved: true},
  frames: {label: 'Frames', group: 'frames',
              tab: {image: null, mesh: null, default: 'sampling'}, kind: 'int',
           check: WHOLE, metaKey: 'frame_count', resolved: true},
  fps: {label: 'FPS', group: 'frames',
              tab: {image: null, mesh: null, default: 'sampling'}, kind: 'int',
        check: WHOLE, resolved: true},

  ref_method: {label: 'Reference method', group: 'reference',
              tab: {mesh: null, default: 'sampling'},
               kind: 'select'},
  kv_cache: {label: 'KV cache', group: 'reference', tab: {mesh: null, default: 'sampling'},
              kind: 'tri', seg: true},
  optimizations: {label: 'Optimizations', group: 'reference', tab: {default: 'sampling'},
                 kind: 'words', seg: true,
                 hint: 'leave on the model unless you know a name pays here'},

  octree_resolution: {label: 'Voxel resolution', group: 'surface', tab: {mesh: 'cutting'},
                      kind: 'int', check: WHOLE, modelOnly: true, control: 'select',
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

/* What a field of each kind is asked with. A field's `kind` is how its value is read, which
   is not always the control: a shape's menus hold numbers the loaded model filled. */
const CONTROL = {text: 'textarea', int: 'number', real: 'number', grid: 'text',
                 words: 'words', select: 'select', tri: 'tri', lora: 'lora'};
const FULL_WIDTH = ['textarea', 'tri', 'lora'];

/* What `scrollHeight` leaves out of a textarea's own box: its two borders. */
const TEXTAREA_EDGES = 2;

/* A control that is half a decision — a name, a number, a menu — so two of them make a row.
   Sliders, tracks of cells, a swap pair and anything folded want the column to themselves. */
const HALF = ['text', 'number', 'select'];

function halfWidth(field) {
  return HALF.includes(controlOf(field)) && !field.slide && !field.seg && !field.swap
    && !field.fold && !field.wide;
}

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
  if (control === 'tri') {
    const choices = [['', 'auto'], ['true', 'on'], ['false', 'off']];
    return field.seg ? segHtml(attrs, `${id}_label`, choices) : menu(choices);
  }
  if (control === 'select') {
    const lead = field.blank === false ? [] : [['', field.blank || 'auto']];
    const choices = lead.concat((forField(field.options, prefix) || []).map(one => [one, one]));
    return field.seg ? segHtml(attrs, `${id}_label`, choices) : menu(choices);
  }
  if (control === 'text') return `<input type="text"${attrs} autocomplete="off">`;
  if (control === 'words') {
    /* The names arrive with the model, so the frame is drawn empty and `fillOptimizations`
       fills the middle. The text box is the setting of record and the cells only mirror it, so
       collecting, filling and refusing this setting follows the same path as every other. */
    return `<span class="seg seg-words" id="${id}_seg" role="group" aria-labelledby="${id}_label">
  <input type="text"${attrs} class="hidden" tabindex="-1" aria-hidden="true" autocomplete="off">
  ${wordCell('', 'default')}
  ${wordCell('none', 'none')}
</span>`;
  }
  if (control === 'textarea' || control === 'lora') {
    return `<textarea${attrs}${field.rows ? ` rows="${field.rows}"` : ''}></textarea>`;
  }
  const bound = field.check || {};
  const number = `<input type="number"${field.slide ? ' class="slide-box"' : ''}${attrs}`
    + (bound.min === undefined ? '' : ` min="${bound.min}"`)
    + (bound.max === undefined ? '' : ` max="${bound.max}"`)
    + (field.step === undefined ? '' : ` step="${field.step}"`) + '>';
  if (!field.slide) return number;
  /* A drag for the amount most people set by feel. The number keeps the field's id, so
     everything that reads, fills or refuses a setting still reads one input. The declared
     ends are only what the track shows before a model answers; `syncSlide` replaces them
     with the range the loaded model publishes. */
  const ends = slideEdges(name);
  return `<div class="slide">
  <span class="slide-track">
    <input type="range" class="slide-range" id="${id}_range" data-field="${name}"
      min="${ends.min}" max="${ends.max}"${ends.step === undefined ? '' : ` step="${ends.step}"`}
      value="${ends.min}" aria-hidden="true" tabindex="-1">
    <span class="slide-marks"><span>${ends.min}</span><span>${ends.max}</span></span>
  </span>
  ${number}
</div>`;
}

/* What the track spans: the loaded model's accepted range where it publishes one, the
   declaration's ends where it does not. */
function slideEdges(name) {
  const field = FIELDS[name];
  const served = MODEL_EDGES[name] || {};
  const shown = (value) => (value === undefined ? '' : String(value));
  return {min: served.min ?? field.slide.min ?? 0, max: served.max ?? field.slide.max,
          step: served.step ?? field.step};
}

/* One cell of the multi-choice strip. The value it carries is what the text box holds, and the
   word shown is that value with its underscores read out — `int8_attention` asks as
   `int8 attention` but is sent as the engine spells it. */
function wordCell(value, shown, built) {
  return `<button${built ? ' data-built' : ''} class="seg-cell ctrl" type="button"
    role="checkbox" tabindex="-1" aria-checked="false" data-value="${value}">${shown}</button>`;
}

/* The names this model was built with, between the two standing answers: `default` first and
   `none` last, wherever the loaded model's list stops. */
function renderWordCells(id, names) {
  const seg = $(`${id}_seg`);
  if (!seg) return;
  seg.querySelectorAll('[data-built]').forEach(one => one.remove());
  seg.lastElementChild.insertAdjacentHTML('beforebegin',
    (names || []).map(one => wordCell(one, one.replace(/_/g, ' '), true)).join('\n  '));
}

/* What the cells ask for, as the field holds it. `none` names an empty list so it stands alone;
   a name adds or takes back one permission, taking back `none` with it; nothing left asked is
   the model's own list again, which is the empty box. */
function wordsPick(value, chosen) {
  if (chosen === 'none') return 'none';
  if (chosen === '') return '';
  const asked = value === 'none' ? [] : (parseWords(value) || []);
  const at = asked.indexOf(chosen);
  if (at < 0) asked.push(chosen);
  else asked.splice(at, 1);
  return asked.join(',');
}

/* A choice of two or three has no room to be a menu you open in order to compare it. The
   select stays the setting of record and the cells only ever write to it, so collecting,
   filling and refusing a value never learns that this one has buttons. */
function segHtml(attrs, labelled, choices) {
  return `<span class="seg" role="radiogroup" aria-labelledby="${labelled}">
  <select${attrs} class="hidden" tabindex="-1" aria-hidden="true">
    ${choices.map(([one, shown]) => `<option value="${one}">${shown}</option>`).join('\n    ')}
  </select>
  ${choices.map(([one, shown]) => `<button class="seg-cell ctrl" type="button" role="radio"
    tabindex="-1" aria-checked="false" data-value="${one}">${shown}</button>`).join('\n  ')}
</span>`;
}

/* ---------- behind a bar ----------
   A fold keeps the part of a request most runs leave alone off the form. Closed, its bar
   prints what is inside, so nothing the page holds goes unnoticed. A folded field is still
   asked and still sent; the bar hides room, not intent. */
const FOLDS = {};

function foldHtml(id, words, body) {
  FOLDS[id] = words;
  /* A bar that renames itself on opening takes the field's label over; one that keeps its
     word is a heading, and the field underneath still says what it wants. */
  const renames = words.open && words.open !== words.closed;
  const named = `<span class="fold-word" id="${id}_fold_word">${words.closed}</span>
    <span class="fold-used" id="${id}_fold_used"></span>`;
  const bar = `  <button class="fold-bar" id="${id}_fold_bar" aria-expanded="false"
    aria-controls="${id}_fold_body">${named}${icon('plus')}</button>`;
  return `<div class="fold${renames ? ' renames' : ''}" id="${id}_fold">
${bar}
  <div class="fold-body hidden" id="${id}_fold_body">
${pad(body, '  ')}
  </div>
</div>`;
}

const folded = (id) => !$(`${id}_fold_body`) || $(`${id}_fold_body`).classList.contains('hidden');

function setFold(id, open) {
  if (!FOLDS[id]) return;
  $(`${id}_fold_body`).classList.toggle('hidden', !open);
  $(`${id}_fold`).classList.toggle('open', open);
  $(`${id}_fold_bar`).setAttribute('aria-expanded', String(open));
  $(`${id}_fold_word`).textContent = (open && FOLDS[id].open) || FOLDS[id].closed;
  foldNote(id);
  if (FOLDS[id].changed) FOLDS[id].changed();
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
  <label class="label" id="${id}_label" for="${id}">${field.label}${
    note ? ` <span class="hint">${note}</span>` : ''}</label>
  ${inputHtml(prefix, name)}${field.kind === 'lora'
    ? `\n  <div class="lora-chips" id="${prefix}lora_chips"></div>
  <input type="text" class="lora-add ctrl" id="${prefix}lora_add" placeholder=""
    autocomplete="off" role="combobox" aria-expanded="false" aria-autocomplete="list">
  <div class="lora-suggest" id="${prefix}lora_suggest" role="listbox"></div>
` : ''}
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

/* The size chips are the bar of cells the Format field uses; only what they set differs. */
const chip = (attribute, label) =>
  `      <button class="res-chip" ${attribute}>${label}</button>`;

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
      aria-label="Swap width and height">${icon('arrow-left-right')}</button>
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
    if (!halfWidth(field)) {
      flush();
      blocks.push(fieldHtml(prefix, members[i]));
      continue;
    }
    pair.push(fieldHtml(prefix, members[i]));
    if (pair.length === 2) flush();
  }
  flush();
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
    } else if (field.kind === 'words') {
      const words = parseWords(value);
      if (words) body[name] = words;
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

/* Names as text. An empty box asks for nothing, which leaves the model's defaults
   in charge -- not the same as the lone word `none`, which asks for the empty list,
   exact-everything. */
function parseWords(value) {
  const parts = value.split(',').map(part => part.trim()).filter(part => part !== '');
  if (!parts.length) return null;
  if (parts.length === 1 && parts[0] === 'none') return [];
  return parts;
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
  if (field.slide) syncSlide(input);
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
  /* The chips are a view over lora_specs, so whoever wrote that field — a recipe's defaults, a
     run's metadata, a selected result — has the row redrawn by the same call that repaints the
     rest of the form. */
  for (const prefix of Object.keys(PANES)) {
    if (typeof renderLoraChips === 'function' && $(prefix + 'lora_chips')) renderLoraChips(prefix);
  }
  for (const box of document.querySelectorAll('.slide-box')) syncSlide(box);
  /* A written prompt is read as one thing rather than scrolled inside its first lines, so each
     box is sized to its text up to the height CSS allows. Measuring needs the height released
     first, which costs a reflow, so a box whose text has not moved is left alone. */
  for (const box of document.querySelectorAll('textarea')) {
    if (box.dataset.grown === box.value) continue;
    box.dataset.grown = box.value;
    box.style.height = 'auto';
    box.style.height = `${box.scrollHeight + TEXTAREA_EDGES}px`;
  }
  paintRanges();
  syncSegs();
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
    else if (field.kind === 'words') {
      el.value = value == null ? ''
           : Array.isArray(value) ? (value.length ? value.join(', ') : 'none') : value;
    }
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

/* ------------------------------------------------------------------ the two mirrors
   A slide's track and a segment's cells copy from the input that holds the setting, never
   the other way round, so there is still one value to collect and one to refuse. */

function bindSliders() {
  document.addEventListener('input', (e) => {
    const hit = e.target;
    if (!hit.classList) return;
    if (!hit.classList.contains('slide-range')) {
      if (hit.classList.contains('slide-box')) syncSlide(hit);
      return;
    }
    const box = $(hit.id.slice(0, -'_range'.length));
    if (box && box.value !== hit.value) {
      box.value = hit.value;
      /* The event a typed digit fires, so the size readouts and the refusal notice cannot
         tell a dragged knob from a written one. */
      box.dispatchEvent(new Event('input', {bubbles: true}));
    }
  });
  document.addEventListener('click', (e) => {
    const cell = e.target.closest?.('.seg-cell');
    if (cell) pickSeg(cell);
  });
  document.addEventListener('keydown', (e) => {
    const cell = e.target.closest?.('.seg-cell');
    if (!cell || (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight')) return;
    const cells = [...cell.parentElement.querySelectorAll('.seg-cell')];
    const next = cells[(cells.indexOf(cell) + (e.key === 'ArrowRight' ? 1 : cells.length - 1))
      % cells.length];
    e.preventDefault();
    next.focus();
    /* A radio strip moves by choosing, which is what an arrow means between two answers. The
       multi strip only moves: entering a cell must not take a permission away. Enter and Space
       still press the button, as they do on any button. */
    if (!cell.parentElement.classList.contains('seg-words')) pickSeg(next);
  });
}

/* The track is redrawn from the model's accepted range on every refresh, marks included.
   A number outside it parks the handle at the nearest end and stays in the box, which is
   where the run is refused for it. */
function syncSlide(box) {
  const track = $(`${box.id}_range`);
  if (!track) return;
  const ends = slideEdges(track.dataset.field);
  if (Number(track.min) !== Number(ends.min)) track.min = ends.min;
  if (Number(track.max) !== Number(ends.max)) track.max = ends.max;
  const marks = track.parentElement.querySelector('.slide-marks');
  if (marks) {
    const words = [String(ends.min), String(ends.max)];
    if (marks.firstElementChild.textContent !== words[0]) marks.firstElementChild.textContent = words[0];
    if (marks.lastElementChild.textContent !== words[1]) marks.lastElementChild.textContent = words[1];
  }
  const value = Number(box.value);
  const asked = box.value !== '' && Number.isFinite(value);
  track.parentElement.classList.toggle('inert', !asked);
  /* Nothing asked of the model has no position of its own, so the knob comes back to the near
     end of the rail instead of staying on the number that was erased. */
  track.value = asked ? String(value) : track.min;
  paintRange(track);
}

/* How far along the knob sits, as a fraction: the wrapper draws the accent from it, so every
   range gets told, including the ones outside the rails. */
function paintRange(track) {
  const min = Number(track.min || 0);
  const max = Number(track.max || 100);
  const part = max > min ? (Number(track.value) - min) / (max - min) : 0;
  track.parentElement.style.setProperty('--f', String(Math.min(1, Math.max(0, part))));
}

function paintRanges() {
  for (const track of document.querySelectorAll('input[type=range]')) paintRange(track);
}

function pickSeg(cell) {
  const seg = cell.parentElement;
  const box = seg.querySelector('select, input');
  if (!box || box.disabled) return;
  const next = seg.classList.contains('seg-words')
    ? wordsPick(box.value, cell.dataset.value) : cell.dataset.value;
  if (box.value !== next) {
    box.value = next;
    box.dispatchEvent(new Event('change', {bubbles: true}));
  }
  syncSegs();
}

function syncSegs() {
  for (const seg of document.querySelectorAll('.seg')) {
    const box = seg.querySelector('select, input');
    /* The multi strip reads a list out of one box; the radio strip compares against it. */
    const asked = seg.classList.contains('seg-words')
      ? box.value.split(',').map(one => one.trim()).filter(one => one !== '') : null;
    for (const cell of seg.querySelectorAll('.seg-cell')) {
      const on = asked === null ? cell.dataset.value === box.value
        : cell.dataset.value === '' ? asked.length === 0 : asked.includes(cell.dataset.value);
      cell.classList.toggle('on', on);
      cell.setAttribute('aria-checked', String(on));
      cell.tabIndex = on ? 0 : -1;
      cell.disabled = box.disabled;
    }
  }
}

/* The track is skipped here on purpose: the form copies every box onto its track, and a
   drag that had not yet reached the box would be undone by that copy before its own handler
   ran. The event the handler raises on the box refreshes the form a moment later. */
document.addEventListener('input', (e) => {
  if (!e.target.classList || !e.target.classList.contains('slide-range')) refreshForm();
});
bindSliders();
