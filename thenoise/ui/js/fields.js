/* One description per request field: how its input is read, what a value must satisfy, what
   a finished run calls it, and where the pane puts it (`group`, and `tier: 'fine'` for the
   tail of that group). A pane names its fields in `PANES`, and the form collects, checks,
   echoes and restores exactly what its pane names. */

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
  prompt: {label: 'Prompt', group: 'prompt', kind: 'text', cls: 'prompt'},
  negative_prompt: {label: 'Negative prompt', group: 'prompt', tier: 'fine',
                    kind: 'text', cls: 'prompt'},
  lora_specs: {label: 'LoRA', group: 'prompt', kind: 'lora', cls: 'prompt',
               info: (v) => formatLora(v)},

  width: {label: 'Width', group: 'canvas', kind: 'int', check: WHOLE},
  height: {label: 'Height', group: 'canvas', kind: 'int', check: WHOLE},

  duration: {label: 'Duration', group: 'length', kind: 'real', check: ABOVE,
             info: (v) => Number(v).toFixed(2) + ' s'},
  frames: {label: 'Frames', group: 'length', tier: 'fine', kind: 'int', check: WHOLE,
           metaKey: 'frame_count', resolved: true},
  fps: {label: 'FPS', group: 'length', tier: 'fine', kind: 'int', check: WHOLE,
        resolved: true},

  steps: {label: 'Steps', group: 'sampling', kind: 'int', check: WHOLE},
  guidance_scale: {label: 'Guidance', group: 'sampling', kind: 'real', check: REAL},
  sampler: {label: 'Sampler', group: 'sampling', tier: 'fine', kind: 'select'},
  attention: {label: 'Attention', group: 'sampling', tier: 'fine', kind: 'select'},
  flow_shift: {label: 'Flow shift', group: 'sampling', tier: 'fine', kind: 'real',
               check: ABOVE, resolved: true},
  sigmas: {label: 'Sigmas', group: 'sampling', tier: 'fine', kind: 'grid', check: GRID,
           hint: 'leave empty for the model ladder', rivals: ['flow_shift'],
           quarrel: 'what ladder to walk', resolved: true},

  upscale: {label: 'Upscale', group: 'upscale', kind: 'tri', restore: fillUpscale,
            info: (v) => formatUpscale(v)},
  refine_steps: {label: 'Refine steps', group: 'upscale', tier: 'fine', kind: 'int',
                 check: COUNT, hint: 'leave empty for the model recipe', resolved: true},
  refine_denoise: {label: 'Refine strength', group: 'upscale', tier: 'fine', kind: 'real',
                   check: TAU, hint: 'leave empty for the model recipe', resolved: true},
  refine_sigmas: {label: 'Refine ladder', group: 'upscale', tier: 'fine', kind: 'grid',
                  check: GRID, hint: 'leave empty for the model recipe',
                  rivals: ['refine_steps', 'refine_denoise'],
                  quarrel: 'how the cleaning runs', resolved: true},
  pixel_upscaler: {label: 'Pixel upscaler', group: 'upscale', tier: 'fine', kind: 'select',
                   restore: fillPixelUpscaler},

  ref_method: {label: 'Reference method', group: 'reference', tier: 'fine', kind: 'select'},
  kv_cache: {label: 'KV cache', group: 'reference', tier: 'fine', kind: 'tri'},

  latents: {label: 'Detail level', group: 'shape', kind: 'int', check: WHOLE},
  octree_resolution: {label: 'Voxel resolution', group: 'surface', kind: 'int',
                      check: WHOLE},
  bounds: {label: 'Bounding volume', group: 'surface', tier: 'fine', kind: 'real'},
  mc_level: {label: 'Surface offset', group: 'surface', tier: 'fine', kind: 'real',
             info: (v) => knobLabel('mc_level', v)},

  output_format: {label: 'Output', group: 'output', kind: 'select'},
  scale: {label: 'Export scale', group: 'output', tier: 'fine', kind: 'real'},

  seed: {label: 'Seed', group: 'seed', kind: 'int', check: COUNT,
         hint: 'leave empty for random'},
};

/* What each form asks, in the order its sidebar asks it: one category's fields together,
   so a category can be laid out as one block. */
const PANES = {
  '': ['prompt', 'negative_prompt', 'lora_specs', 'width', 'height', 'steps',
       'guidance_scale', 'sampler', 'attention', 'flow_shift', 'sigmas', 'upscale',
       'refine_steps', 'refine_denoise', 'refine_sigmas', 'pixel_upscaler', 'seed'],
  'edit_': ['ref_method', 'kv_cache', 'prompt', 'negative_prompt', 'lora_specs',
            'width', 'height', 'steps', 'guidance_scale', 'sampler', 'attention',
            'flow_shift', 'sigmas', 'upscale', 'refine_steps', 'refine_denoise',
            'refine_sigmas', 'pixel_upscaler', 'seed'],
  'video_': ['prompt', 'negative_prompt', 'lora_specs', 'width', 'height', 'duration',
             'frames', 'fps', 'steps', 'guidance_scale', 'sampler', 'attention',
             'flow_shift', 'sigmas', 'upscale', 'refine_steps', 'refine_denoise',
             'refine_sigmas', 'output_format', 'seed'],
  'mesh_': ['lora_specs', 'latents', 'steps', 'guidance_scale', 'sampler', 'flow_shift',
            'sigmas', 'octree_resolution', 'bounds', 'mc_level', 'output_format', 'scale',
            'seed'],
};

/* Labels for the names only a finished run uses: what the server resolved is not always
   what the request called it. */
const RECORD_LABELS = {mode: 'Mode', frame_count: 'Frames', references: 'References',
                       picture: 'Reference image'};

function fieldLabel(name) {
  return (FIELDS[name] || {}).label || RECORD_LABELS[name] || name;
}

/* The values a pane's fields hold, keyed as the wire names them. An empty field is absent
   rather than null: the model answers what nobody asked about. A disabled control has been
   taken away by the loaded model, so it asks nothing however the form was left. */
function fieldValues(prefix, names) {
  const body = {};
  for (const name of names) {
    const field = FIELDS[name];
    const el = $(prefix + name);
    if (el.disabled) continue;
    const value = el.value;
    if (field.kind === 'text') body[name] = value;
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

/* Every field's own sentence, in the pane's order, through the pane's own channel for
   saying it. */
function checkFields(prefix, names, fail) {
  for (const name of names) {
    const field = FIELDS[name];
    const el = $(prefix + name);
    if (!field.check || el.disabled || el.value === '') continue;
    const bound = field.check;
    if (offside(bound, el.value)) {
      return fail(fieldLabel(name).toLowerCase() + ' must ' + bound.must
                  + ' (' + (field.hint || DEFAULT_HINT) + ')');
    }
  }
  return true;
}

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
    if ($(prefix + name).value === '') continue;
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

/* A tail folded over something says so on its own summary, so nothing hides a value the
   request will carry. A tail whose fields the loaded model all took away has nothing left to
   fold, and goes. */
function refreshTails() {
  for (const [prefix, names] of Object.entries(PANES)) {
    for (const group of new Set(names.map(name => FIELDS[name].group))) {
      const note = $(prefix + group + '_note');
      if (!note) continue;
      note.textContent = names.filter(name => FIELDS[name].group === group
          && FIELDS[name].tier === 'fine'
          && !$(prefix + name).disabled && $(prefix + name).value !== '')
        .map(name => fieldLabel(name).toLowerCase()).join(' \u00b7 ');
    }
  }
  for (const tail of document.querySelectorAll('details.collapse[data-pref]')) {
    const boxes = Array.from(tail.querySelectorAll('.field'));
    if (boxes.length) {
      tail.hidden = !boxes.some(box => !box.classList.contains('hidden'));
    }
  }
}

/* A run's record back into the form, so a history entry is a starting point. A `resolved`
   field is left alone outright: the record holds what the release made of it, and putting
   that back would be an explicit ask for what the caller left to the model. */
function fillFields(prefix, names, meta) {
  for (const name of names) {
    const field = FIELDS[name];
    if (field.resolved) continue;
    const el = $(prefix + name);
    const value = meta[field.metaKey || name];
    if (field.restore) field.restore(el, meta);
    else if (field.kind === 'text') el.value = value ?? '';
    else if (value != null) {
      el.value = field.kind === 'lora' ? formatLoraInput(value)
               : field.kind === 'tri' ? (value ? 'true' : 'false')
               : value;
    }
  }
  refreshTails();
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
document.addEventListener('input', refreshTails);
