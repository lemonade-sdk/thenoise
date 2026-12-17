/* One description per request field: how its input is built, what a value must satisfy, what
   a finished run calls it, and where the pane puts it (`group`, and `tier: 'fine'` for the
   tail of that group). A pane names its fields in `PANES`; the page holds one mount per
   category, and this file fills it — so a knob is written down once, in one place, and the
   form collects, checks, echoes and restores exactly what its pane names.

   A `note` (the prose under a label), a `placeholder` or an `options` list that is an object
   answers per pane, keyed by the pane's prefix with `default` as the fallback. `blank` is
   what a menu's first choice says when choosing nothing has a name of its own, `info` how
   a value is written in a finished run's record, and `onlyWith` what a model must be able
   to do for the field to mean anything. A `menu` pairs a word with a ratio: the choices are
   the loaded model's own value scaled by each ratio, so the words are this file's and the
   numbers are `/health`'s.
*/

/* The sentences a value can fail. A field's `hint` is the other answer: what it will do if
   nobody types anything. */
const WHOLE = {whole: true, min: 1, must: 'be a positive whole number'};
const COUNT = {whole: true, min: 0, must: 'be a whole number of 0 or more'};
const REAL = {min: 0, must: 'be a number of 0 or more'};
const TAU = {min: 0, max: 1, must: 'be between 0 and 1'};
const ABOVE = {min: 0, above: true, must: 'be positive'};
const GRID = {grid: true, must: 'be numbers separated by commas, 1 down to 0'};

const DEFAULT_HINT = 'leave empty for the model default';

const FIELDS = {
  prompt: {label: 'Prompt', group: 'prompt', kind: 'text', cls: 'prompt',
           placeholder: {'': 'Describe the image…', edit_: 'Describe the edit…',
                         video_: 'Describe the video…'}},
  negative_prompt: {label: 'Negative prompt', group: 'prompt', tier: 'fine',
                    kind: 'text', cls: 'prompt', placeholder: ''},
  lora_specs: {label: 'LoRA specs', group: 'prompt', kind: 'lora', cls: 'prompt',
               note: 'type to autocomplete', rows: 2,
               placeholder: 'e.g. style:0.8, one per line',
               info: (v) => formatLora(v)},
  seed: {label: 'Seed', group: 'prompt', tier: 'fine', kind: 'int', check: COUNT,
         placeholder: 'random', hint: 'leave empty for random'},

  width: {label: 'Width', group: 'canvas', kind: 'int', check: WHOLE, swap: true,
          readout: 'final_res'},
  height: {label: 'Height', group: 'canvas', kind: 'int', check: WHOLE},

  duration: {label: 'Duration', group: 'length', kind: 'real', check: ABOVE, step: 0.5,
             note: 'seconds', info: (v) => Number(v).toFixed(2) + ' s'},
  frames: {label: 'Frames', group: 'length', tier: 'fine', kind: 'int', check: WHOLE,
           metaKey: 'frame_count', resolved: true},
  fps: {label: 'FPS', group: 'length', tier: 'fine', kind: 'int', check: WHOLE,
        resolved: true},

  steps: {label: 'Steps', group: 'sampling', kind: 'int', check: WHOLE},
  guidance_scale: {label: 'Guidance', group: 'sampling', kind: 'real', check: REAL,
                   step: 0.1},
  sampler: {label: 'Sampler', group: 'sampling', tier: 'fine', kind: 'select'},
  optimizations: {label: 'Optimizations', group: 'sampling', tier: 'fine',
                  kind: 'words', hint: 'leave empty for the model defaults'},
  flow_shift: {label: 'Flow shift', group: 'sampling', tier: 'fine', kind: 'real',
               check: ABOVE, step: 'any', resolved: true},
  sigmas: {label: 'Sigmas', group: 'sampling', tier: 'fine', kind: 'grid', check: GRID,
           hint: 'leave empty for the model ladder',
           rivals: ['flow_shift'], quarrel: 'what ladder to walk', resolved: true},

  upscale: {label: 'Upscale', group: 'upscale', kind: 'tri', restore: fillUpscale,
            info: (v) => formatUpscale(v)},
  refine_steps: {label: 'Refine steps', group: 'upscale', tier: 'fine', kind: 'int',
                 check: COUNT, step: 1, hint: 'leave empty for the model recipe',
                 onlyWith: 'latent pass', resolved: true},
  refine_denoise: {label: 'Refine strength', group: 'upscale', tier: 'fine', kind: 'real',
                   check: TAU, step: 0.05, hint: 'leave empty for the model recipe',
                   onlyWith: 'latent pass', resolved: true},
  refine_sigmas: {label: 'Refine ladder', group: 'upscale', tier: 'fine', kind: 'grid',
                  check: GRID, hint: 'leave empty for the model recipe', wide: true,
                  onlyWith: 'latent pass', rivals: ['refine_steps', 'refine_denoise'],
                  quarrel: 'how the cleaning runs', resolved: true},
  pixel_upscaler: {label: 'Pixel upscaler', group: 'upscale', kind: 'select', wide: true,
                   blank: 'none', restore: fillPixelUpscaler},

  ref_method: {label: 'Reference method', group: 'reference', tier: 'fine', kind: 'select'},
  kv_cache: {label: 'KV cache', group: 'reference', tier: 'fine', kind: 'tri', wide: true},

  latents: {label: 'Detail level', group: 'shape', kind: 'int', check: WHOLE,
            modelOnly: true, control: 'select',
            menu: [['lean', 0.5], ['standard', 1], ['detailed', 2]]},
  octree_resolution: {label: 'Voxel resolution', group: 'surface', kind: 'int',
                      check: WHOLE, modelOnly: true, control: 'select',
                      menu: [['draft', 0.25], ['coarse', 0.5], ['standard', 1],
                             ['ultra', 2]]},
  bounds: {label: 'Bounding volume', group: 'surface', tier: 'fine', kind: 'real',
           modelOnly: true, control: 'select',
           menu: [['tight', 0.9], ['standard', 1], ['roomy', 1.2], ['wide', 1.5]]},
  mc_level: {label: 'Surface offset', group: 'surface', tier: 'fine', kind: 'real',
             modelOnly: true, control: 'select',
             info: (v) => v > 0 && v < 1 && Number.isInteger(1 / v) ? `1/${1 / v}` : v,
             menu: [['sharp', 0.5], ['standard', 1], ['fatten', 2],
                    ['extra fatten', 4]]},

  output_format: {label: 'Output', group: 'output', kind: 'select',
                  options: {video_: ['mp4', 'webm', 'mkv'], mesh_: ['glb', 'obj', 'stl'],
                            default: ['png', 'webp', 'avif']}},
  scale: {label: 'Export scale', group: 'output', tier: 'fine', kind: 'real'},
};

/* What each form asks, in the order its sidebar asks it: one category's fields together,
   so a category is laid out as one block. */
const PANES = {
  '': ['prompt', 'negative_prompt', 'lora_specs', 'seed', 'width', 'height', 'steps',
       'guidance_scale', 'sampler', 'optimizations', 'flow_shift', 'sigmas', 'upscale',
       'refine_steps', 'refine_denoise', 'refine_sigmas', 'pixel_upscaler',
       'output_format'],
  'edit_': ['ref_method', 'kv_cache', 'prompt', 'negative_prompt', 'lora_specs', 'seed',
            'width', 'height', 'steps', 'guidance_scale', 'sampler', 'optimizations',
            'flow_shift', 'sigmas', 'upscale', 'refine_steps', 'refine_denoise',
            'refine_sigmas', 'pixel_upscaler', 'output_format'],
  'video_': ['prompt', 'negative_prompt', 'lora_specs', 'seed', 'width', 'height',
             'duration', 'frames', 'fps', 'steps', 'guidance_scale', 'sampler',
             'optimizations', 'flow_shift', 'sigmas', 'upscale', 'refine_steps',
             'refine_denoise', 'refine_sigmas', 'output_format'],
  'mesh_': ['lora_specs', 'seed', 'latents', 'steps', 'guidance_scale', 'sampler',
            'flow_shift', 'sigmas', 'octree_resolution', 'bounds', 'mc_level',
            'output_format', 'scale'],
};

/* What a field of each kind is asked with. A field's `kind` is how its value is read, which
   is not always the control: a shape's menus hold numbers the loaded model filled. */
const CONTROL = {text: 'textarea', int: 'number', real: 'number', grid: 'text',
                 words: 'text', select: 'select', tri: 'tri', lora: 'lora'};
const FULL_WIDTH = ['textarea', 'tri', 'lora'];

/* Labels for the names only a finished run uses: what the server resolved is not always
   what the request called it. */
const RECORD_LABELS = {mode: 'Mode', frame_count: 'Frames', references: 'References',
                       picture: 'Reference image'};

function fieldLabel(name) {
  return (FIELDS[name] || {}).label || RECORD_LABELS[name] || name;
}

/* ---------- building the form ---------- */

/* Every builder returns markup flush to the left and indented within itself; a mount point
   puts it where the page asked for the category. */
const pad = (html, at) => html.split('\n').map(line => (line ? at + line : line)).join('\n');

function forPane(spec, prefix) {
  if (spec === undefined || spec === null) return spec;
  if (typeof spec !== 'object' || Array.isArray(spec)) return spec;
  return prefix in spec ? spec[prefix] : spec.default;
}

function controlOf(field) {
  return field.control || CONTROL[field.kind];
}

function inputHtml(prefix, name) {
  const field = FIELDS[name];
  const id = prefix + name;
  const control = controlOf(field);
  const asked = forPane(field.placeholder, prefix)
    ?? (control === 'select' || control === 'tri' ? null : 'auto');
  const attrs = ` id="${id}"` + (asked ? ` placeholder="${asked}"` : '');
  const menu = (choices) => `<select${attrs}>
  ${choices.map(([one, shown]) => `<option value="${one}">${shown}</option>`).join('\n  ')}
</select>`;
  if (control === 'tri') {
    return menu([['', 'auto'], ['true', 'enabled'], ['false', 'disabled']]);
  }
  if (control === 'select') {
    return menu([['', field.blank || 'auto']]
      .concat((forPane(field.options, prefix) || []).map(one => [one, one])));
  }
  if (control === 'text') return `<input type="text"${attrs} autocomplete="off">`;
  if (control === 'textarea' || control === 'lora') {
    return `<textarea${attrs}${field.rows ? ` rows="${field.rows}"` : ''}></textarea>`;
  }
  const bound = field.check || {};
  return `<input type="number"${attrs}`
    + (bound.min === undefined ? '' : ` min="${bound.min}"`)
    + (bound.max === undefined ? '' : ` max="${bound.max}"`)
    + (field.step === undefined ? '' : ` step="${field.step}"`)
    + '>';
}

function fieldHtml(prefix, name) {
  const field = FIELDS[name];
  const id = prefix + name;
  const note = forPane(field.note, prefix);
  return `<div class="field${field.kind === 'lora' ? ' lora-field' : ''}" id="${id}_field">
  <label class="label" for="${id}">${field.label}${
    note ? ` <span class="hint">${note}</span>` : ''}</label>
  ${inputHtml(prefix, name)}${field.kind === 'lora'
    ? `\n  <div class="lora-ac" id="${prefix}lora_ac"></div>` : ''}
</div>`;
}

function rowHtml(blocks) {
  return blocks.length > 1 ? `<div class="row">
${pad(blocks.join('\n'), '  ')}
</div>` : blocks[0];
}

const ASPECTS = ['1:1', '4:3', '3:2', '16:10', '16:9', '21:9'];

const SIZES = {
  default: {kind: 'area', label: 'Megapixels', unit: '', aspect: '1:1', start: 1,
            stops: [0.75, 1, 2, 4, 8, 16, 20]},
  video_: {kind: 'side', label: 'Short side', unit: 'p', aspect: '16:9', start: 480,
           stops: [240, 360, 480, 720, 768, 1080, 1440]},
};

/* The calculator of a size pair: it writes the two fields it names, and nothing else. */
const chip = (attribute, label) =>
  `      <button class="res-chip ctrl" ${attribute}>${label}</button>`;

function calcHtml(prefix, first, second) {
  const sizes = forPane(SIZES, prefix);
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

/* Two knobs to a line where both fit on one; the ones that need the width of the sidebar
   take it, as does the arrow that trades the two sizes. */
function fieldsHtml(prefix, names, group, tier = 'core') {
  const members = names.filter(name => FIELDS[name].group === group
    && (FIELDS[name].tier === 'fine') === (tier === 'fine'));
  const blocks = [];
  let pair = [];
  const flush = () => {
    if (pair.length) blocks.push(rowHtml(pair));
    pair = [];
  };
  for (let i = 0; i < members.length; i += 1) {
    const name = members[i];
    const field = FIELDS[name];
    if (field.swap && members[i + 1]) {
      flush();
      blocks.push(swapHtml(prefix, name, members[i + 1]));
      i += 1;
      continue;
    }
    if (field.wide || FULL_WIDTH.includes(controlOf(field))) {
      flush();
      blocks.push(fieldHtml(prefix, name));
      continue;
    }
    pair.push(fieldHtml(prefix, name));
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

/* A category's tail: the knobs that are not the obvious ask, folded under a summary that
   names them, sharing its open state with the same category on every other pane. */
function tailHtml(prefix, names, group) {
  const fine = fieldsHtml(prefix, names, group, 'fine');
  if (!fine) return '';
  const held = names.filter(name => FIELDS[name].group === group
    && FIELDS[name].tier === 'fine').map(name => FIELDS[name].label.toLowerCase());
  return `<details class="collapse" data-pref="thenoise-fine-${group}">
  <summary class="label">Advanced <span class="hint">${held.join(' \u00b7 ')}</span>
    <span class="collapse-note" id="${prefix}${group}_note"></span></summary>
  <div class="group">
${pad(fine, '    ')}
  </div>
</details>`;
}

/* The page says where each category goes; the fields arrive here. An id the rest of the
   code looks up — `#upscale_field`, `#video_final_res` — is a field's, so this runs before
   anything reads one. */
function mountFields() {
  for (const box of document.querySelectorAll('[data-fields], [data-tail]')) {
    const prefix = box.closest('[data-pane]').dataset.pane;
    const names = PANES[prefix];
    if (!names) throw new Error(`the table names no pane ${prefix || 'the still'}`);
    const html = (box.dataset.fields
      ? fieldsHtml(prefix, names, box.dataset.fields) : '')
      + (box.dataset.tail ? tailHtml(prefix, names, box.dataset.tail) : '');
    box.innerHTML = html ? `\n${html}\n` : '';
  }
}

mountFields();

/* ---------- reading it back ---------- */

/* The values a pane's fields hold, keyed as the wire names them. An empty field is absent
   rather than null: the model answers what nobody asked about. A control asks nothing when
   the loaded model took it away (disabled) or has no use for it at all (its field hidden). */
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
      const specs = parseLora(value);
      if (specs) body[name] = specs;
    }
  }
  return body;
}

/* A ladder typed out; an empty box is no ladder asked. The server decides what a legal one
   looks like — this only splits the words. */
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
  if (field.menu) {
    fillMenu(input, field, served || {});
    return;
  }
  for (const key of ['min', 'max', 'step']) {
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

/* Every field's own sentence, in the pane's order, through the pane's own channel for
   saying it. */
function checkFields(prefix, names, fail) {
  for (const name of names) {
    const field = FIELDS[name];
    const el = $(prefix + name);
    if (!asking(prefix, name) || el.value === '') continue;
    const edges = MODEL_EDGES[name];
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

/* A pair that answers one question twice, as the form left them. The server refuses these
   too; saying it here saves a job. */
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

/* How a pane refuses: its own timer, not a dialog that stops the page. Returns false so a
   submit handler can hand the answer straight back. */
function paneFail(timerId, textId) {
  return (message) => {
    setTimer(timerId, textId, 'error', 'error: ' + message);
    return false;
  };
}

/* The rows a finished run's record offers, in the order the form would have asked them. */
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

/* What a pane shows of itself once the loaded model has had its say: a tail admits in its
   summary what it holds when folded, and anything with nothing left in it goes — a fold whose
   knobs the model all took away, a pair whose two knobs both went, and a whole category whose
   rule and fields would otherwise stand over an empty box.

   Hiding is the `.hidden` class, never the `hidden` attribute: the stylesheet displays
   `.group`, `.collapse` and `.row` as flex, which beats the attribute's browser rule. */
const SHOWN = '.field, .range, .check';

function shown(box) {
  const controls = Array.from(box.querySelectorAll(SHOWN));
  return controls.length > 0 && controls.some(one => !one.classList.contains('hidden'));
}

function tuck(box, away) {
  box.classList.toggle('hidden', away);
  const rule = box.previousElementSibling;
  if (rule?.classList.contains('divider')) rule.classList.toggle('hidden', away);
}

function refreshForm() {
  for (const [prefix, names] of Object.entries(PANES)) {
    for (const group of new Set(names.map(name => FIELDS[name].group))) {
      const note = $(prefix + group + '_note');
      if (!note) continue;
      note.textContent = names.filter(name => FIELDS[name].group === group
          && FIELDS[name].tier === 'fine'
          && asking(prefix, name) && $(prefix + name).value !== '')
        .map(name => fieldLabel(name).toLowerCase()).join(' · ');
    }
  }
  for (const pair of document.querySelectorAll('[data-pane] .row')) {
    pair.classList.toggle('hidden', !shown(pair));
  }
  for (const fold of document.querySelectorAll('[data-pane] details.collapse')) {
    tuck(fold, !shown(fold));
  }
  for (const box of document.querySelectorAll('[data-fields], [data-tail]')) {
    tuck(box, !shown(box));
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
      el.value = field.kind === 'lora' ? formatLoraInput(value)
               : field.kind === 'tri' ? (value ? 'true' : 'false')
               : value;
    }
  }
  refreshForm();
}

function formatLoraInput(specs) {
  if (Array.isArray(specs)) return specs.join('\n');
  /* By-role specs: one per line, each naming its component. */
  return Object.entries(specs || {}).flatMap(
    ([role, named]) => named.map(one => role + ': ' + one)).join('\n');
}

/* The upscale select answers for a pass list: a run that carried a latent pass is `true`.
   A bare boolean is a PNG from before the list, where true could only have meant that one. */
function fillUpscale(el, meta) {
  const upscale = meta.upscale;
  if (upscale == null) return;
  const passes = upscale.passes || [];
  el.value = (upscale === true || passes.some(pass => pass.domain === 'latent'))
    ? 'true' : 'false';
}

/* A pixel pass names the model that delivered it. */
function fillPixelUpscaler(el, meta) {
  const pixel = ((meta.upscale || {}).passes || []).find(pass => pass.domain === 'pixel');
  if (pixel) el.value = pixel.name;
}

/* A tail's summary follows what its fields hold, however they changed hands. */
document.addEventListener('input', refreshForm);
