buildPanes();
mountFlows();

const STAGES = {};

function stageOf(prefix) {
  /* `owned` says whether the url in hand is one this stage made: the filmstrip hands out its
     own, and releasing someone else's blanks their picture. */
  return (STAGES[prefix] = STAGES[prefix]
    || {job: {id: null}, url: null, owned: false, meta: null});
}

const MEDIUM_RUN = {};

/* The wire's `mode` names the shape of what arrived, not the thing it is. */
const MODE_WORDS = {};

let MODEL_CAPS = {};   /* the loaded model's `/health` capabilities */

const runOf = (prefix) => MEDIUM_RUN[mediumOf(prefix)];


function infoRows(prefix, meta) {
  const record = meta || {};
  const rows = [];
  if (record.model) rows.push(['Model', record.model, '']);
  if (record.mode) {
    const words = MODE_WORDS[mediumOf(prefix)] || {};
    rows.push([RECORD_LABELS.mode, words[record.mode] || record.mode, '']);
  }
  rows.push(...fieldRows(record, PANES[prefix]));
  if (Array.isArray(record.references) && record.references.length) {
    rows.push([RECORD_LABELS.references, record.references.join(', '), '']);
  }
  if (record.picture) rows.push([RECORD_LABELS.picture, record.picture, '']);
  for (const set of flowOfPrefix(prefix).knobs) {
    rows.push(...knobInfoRows(set, record[set] || record));
  }
  return rows.length ? rows : null;
}

function showInfoRows(prefix, meta) {
  const rows = infoRows(prefix, meta);
  renderInfoRows(rows || [['', 'No settings came back with this one.', 'none']]);
}

function registerRun(medium, run) {
  const prefix = flowOf(medium).prefix;
  const defaults = {
    body: () => Object.assign(collectSettings(prefix), slotBody(prefix, flowOf(medium))),
    keyword: () => 'generation_data',
    meta: async (_prefix, blob, status) => {
      const fromFile = await decodeMeta(blob, MEDIUM_RUN[medium].keyword(_prefix));
      return Object.assign({model: status.model}, fromFile || {},
        {output_format: (fromFile || {}).output_format || blobExt(blob)});
    },
    name: (own, meta) => `thenoise_${medium}_${seedName(meta, 'x')}.${(meta || {}).output_format}`,
    title: medium[0].toUpperCase() + medium.slice(1) + ' info',
    info: (own, meta) => showInfoRows(own, meta),
    show: (own, url) => showResult(own + 'media', own + 'placeholder', url),
    hide: (own) => hideResult(own + 'media', own + 'placeholder'),
    select: (own, item) => {
      showResult(own + 'media', own + 'placeholder', item.url);
      applySettings(own, item.meta);
    },
  };
  MEDIUM_RUN[medium] = Object.assign(defaults, run);
}

function progressOf(prefix) {
  return {root: prefix + 'progress', label: prefix + 'progress_label',
          bar: prefix + 'progress_bar', labels: flowOfPrefix(prefix).progressLabels};
}

function startRun(prefix) {
  const run = runOf(prefix);
  const fail = paneFail(prefix + 'timer', prefix + 'timer_text');
  if (!checkPane(prefix, PANES[prefix], fail)) return;
  if (run.check && !run.check(prefix, fail)) return;
  const st = stageOf(prefix);
  const body = run.body(prefix);
  runQueuedJob({
    job: st.job,
    submit: run.submit(prefix, body),
    body,
    btn: $(prefix + 'run'),
    cancelBtn: $(prefix + 'cancel'),
    timerEl: prefix + 'timer',
    timerTextEl: prefix + 'timer_text',
    progress: progressOf(prefix),
    onArtifact: async (blob, status) =>
      showArtifact(prefix, blob, await run.meta(prefix, blob, status, body)),
  });
}

async function showArtifact(prefix, blob, meta) {
  const st = stageOf(prefix);
  if (st.owned && st.url) URL.revokeObjectURL(st.url);
  st.url = URL.createObjectURL(blob);
  st.owned = true;
  st.meta = meta;
  const thumb = await runOf(prefix).show(prefix, st.url, blob, meta);
  /* The strip's own handle on the bytes: this stage url is revoked the moment the next answer
     lands, and handing the same one to the filmstrip blanks every older entry. */
  st.hist.add(URL.createObjectURL(blob), meta, thumb);
  setStageActions($(prefix + 'download'), $(prefix + 'info'), true);
}

function bindFlow(prefix) {
  const flow = flowOfPrefix(prefix);
  const st = stageOf(prefix);
  st.hist = makeHistory({
    containerId: prefix + 'history_items', rootId: prefix + 'history',
    alt: flow.medium, video: !!flow.thumbVideo,
    onSelect: (item) => {
      /* Borrowed, so never revoked here: the strip keeps this handle and releases it when it
         evicts. The stage's own is the one to let go, since nothing shows it any more. */
      if (st.owned && st.url) URL.revokeObjectURL(st.url);
      st.url = item.url;
      st.owned = false;
      st.meta = item.meta;
      runOf(prefix).select(prefix, item);
      setStageActions($(prefix + 'download'), $(prefix + 'info'), true);
    },
  });
  $(prefix + 'run').addEventListener('click', () => startRun(prefix));
  $(prefix + 'cancel').addEventListener('click', () => cancelJob(st.job, $(prefix + 'cancel')));
  $(prefix + 'download').addEventListener('click', () =>
    download(st.url, runOf(prefix).name(prefix, st.meta)));
  $(prefix + 'info').addEventListener('click', () =>
    openInfo(runOf(prefix).title, () => runOf(prefix).info(prefix, st.meta)));
  onSlotChange(prefix, () => resetResult(prefix));
  for (const one of ['width', 'height'].filter((name) => PANES[prefix].includes(name))) {
    $(prefix + one).addEventListener('input', () => updateFinalRes(prefix));
  }
}

function resetResult(prefix) {
  stageOf(prefix).meta = null;
  setStageActions($(prefix + 'download'), $(prefix + 'info'), false);
  runOf(prefix).hide(prefix);
}

function updateFinalRes(prefix) {
  if (!PANES[prefix].includes('width')) return;
  const out = $(prefix + 'final_res');
  const w = parseInt($(prefix + 'width').value, 10);
  const h = parseInt($(prefix + 'height').value, 10);
  out.textContent = w && h ? ` ${w} \u00d7 ${h} px` : '';
}

/* ------------------------------------------------------------------ the image flow */

registerRun('image', {
  /* What arrived decides the route, as it does on the server: a picture makes it an edit. */
  submit: (prefix) => slotFilled(prefix, 'refs') ? '/jobs/edit' : '/jobs/text2image',
  keyword: (prefix) => slotFilled(prefix, 'refs') ? 'edit_data' : 'generation_data',
  title: 'Image info',
});

function applySettings(prefix, meta) {
  if (!meta) return;
  fillFields(prefix, PANES[prefix], meta);
  for (const set of flowOfPrefix(prefix).knobs) {
    restoreKnobs(set, prefix, meta[set] || meta);
  }
  updateFinalRes(prefix);
}

/* --------------------------------------------------------- what the loaded model says */

let modelHealth = null;
let defaultsApplied = null;
let defaultsWritten = {};

/* A recipe's defaults are ours to withdraw: a field the next recipe is silent about goes empty
   rather than carrying the previous model's number. Anything else was typed, and stays. */
function applyRecipeDefaults() {
  const recipe = (modelHealth && modelHealth.recipe) || null;
  const defaults = (modelHealth || {}).defaults || {};
  if (recipe !== defaultsApplied) {
    for (const [prefix, names] of Object.entries(PANES)) {
      withdrawDefaults(prefix, names);
      if (recipe) fillFields(prefix, names, defaults, 'recipe');
    }
  }
  defaultsApplied = recipe;
  defaultsWritten = Object.fromEntries(
    Object.entries(recipe ? defaults : {}).map(([one, value]) => [one, String(value)]));
}

function withdrawDefaults(prefix, names) {
  for (const name of names) {
    const written = defaultsWritten[name];
    const el = $(prefix + name);
    if (el && written !== undefined && el.value === written) el.value = '';
  }
}

/* A menu the model answers, in every flow that asks it. One option is a fact, not a choice,
   so the field goes with it. */
function fillModelMenus(words, name) {
  for (const flow of Object.values(FLOWS)) {
    const sel = $(flow.prefix + name);
    if (!sel) continue;
    const keep = sel.value;
    fillSelect(sel, words);
    sel.value = words.includes(keep) || keep === '' ? keep : '';
    $(flow.prefix + name + '_field').classList.toggle('hidden', words.length < 2);
  }
}

async function applyModelState() {
  let models = null;
  let caps = {};
  let samplers = null;
  try {
    const res = await fetchOrGone('/health', undefined, PATIENCE);
    if (res.ok) {
      const data = await res.json();
      modelHealth = data;
      models = data.models || [];
      caps = data.capabilities || {};
      samplers = data.samplers || null;
    } else {
      modelHealth = null;
    }
  } catch (e) {
    modelHealth = null;
  }
  const hasModel = models !== null && models.length > 0;
  MODEL_CAPS = caps;
  const video = caps.video || null;
  const mesh = caps.mesh || null;
  document.body.classList.toggle('rgba_out', (modelHealth?.pixel_channels || 3) > 3);
  $('start').classList.toggle('hidden', hasModel);
  showFlow(hasModel ? (video ? 'video' : mesh ? 'mesh' : 'image') : 'image');

  showSlot('', 'refs', models === null || !!caps.image?.i2i);
  eachField('kv_cache', (kv) => {
    kv.disabled = !caps.kv_cache;
    if (kv.disabled) kv.value = '';
    kv.title = kv.disabled ? 'the loaded model has no reference-latent KV cache' : '';
  });
  const methods = caps.ref_methods || [];
  eachField('ref_method', (method) => {
    const picked = method.value;
    method.replaceChildren(new Option('auto', ''),
      ...methods.map((m) => new Option(m, m)));
    method.value = methods.includes(picked) ? picked : '';
    method.disabled = methods.length < 2;
    method.title = method.disabled ? 'the loaded model has only one way with a reference' : '';
  });

  showSlot('video_', 'first', !!video?.i2v);
  showSlot('video_', 'last', !!video?.flf2v);
  showSlot('video_', 'guides', !!video?.ref2v);

  const views = (mesh && mesh.mv2d) || 1;
  showSlot('mesh_', 'views', models === null || !!mesh?.i2d || views > 1,
    {many: views > 1});

  const shapeFields = caps.mesh_fields || {};
  for (const [prefix, names] of Object.entries(PANES)) {
    for (const name of names) {
      const box = $(prefix + name + '_field');
      if (box && FIELDS[name].modelOnly) {
        const asked = shapeFields[name] || null;
        box.classList.toggle('hidden', !asked);
        declareModelField(prefix, name, asked);
      }
    }
  }
  if (samplers) fillModelMenus(samplers, 'sampler');
  fillModelMenus((caps.attention_methods || []).filter((m) => m !== 'auto'), 'attention');
  applyRecipeDefaults();
  refreshForm();
  for (const flow of Object.values(FLOWS)) updateFinalRes(flow.prefix);
}

/* --------------------------------------------------------------------- the Upscale view */

let upscalerScales = {};
let uInputB64 = null;
let uInputDims = null;
let uOutUrl = null;
let uOutMeta = null;

async function loadUpscalers() {
  const data = await fetchJSON('/upscalers');
  const names = data ? (data.upscalers || []).sort() : [];
  upscalerScales = (data && data.scales) || {};
  if (data) paintFill('upscalers', data);
  fillSelect($('upscaler_model'), names);
  applyUpscalerDefaults();
  $('no_upscaler').classList.toggle('hidden', names.length > 0);
}

function updateUpscaleFactor() {
  $('u_factor_val').textContent = (parseFloat($('u_factor').value) || 1).toFixed(2);
  renderRes($('u_final_res'), uInputDims && uInputDims.w, uInputDims && uInputDims.h,
    parseFloat($('u_factor').value) || 1);
}

function applyUpscalerDefaults() {
  const scale = upscalerScales[$('upscaler_model').value];
  if (scale) $('u_factor').value = scale;
  clampSlider($('u_factor'), ($('upscaler_model').value ? upscalerScales[$('upscaler_model').value] : 0) || 2);
  updateUpscaleFactor();
}

function renderUpscaleInfo() {
  const rows = [['Input resolution',
    uInputDims ? uInputDims.w + ' × ' + uInputDims.h : '—', '']];
  const out = $('u_img');
  if (out.naturalWidth) {
    rows.push(['Output resolution', out.naturalWidth + ' × ' + out.naturalHeight, '']);
  }
  if (uOutMeta) {
    rows.push(['Upscaler model', uOutMeta.upscaler_model, '']);
    rows.push(['Upscale factor', uOutMeta.upscale_factor, '']);
  }
  renderInfoRows(rows);
}

async function loadUpscaleFile(file) {
  const image = await readImageFile(file);
  if (!image) return;
  uInputB64 = image.b64;
  uInputDims = image.dims;
  if (uOutUrl) URL.revokeObjectURL(uOutUrl);
  uOutUrl = null;
  uOutMeta = null;
  setStageActions($('udownload'), $('uinfo_btn'), false);
  showInputPreview(image.dataUrl, file, {
    singleImg: 'usingle_img', single: 'usingle', result: 'uresult',
    placeholder: 'uplaceholder', dzName: 'dz_name', dzHint: 'dz_hint',
  });
  $('upscale_run').disabled = false;
  applyUpscalerDefaults();
}

bindDropzone('dropzone', 'file', files => loadUpscaleFile(files[0]));
$('u_factor').addEventListener('input', updateUpscaleFactor);
$('upscaler_model').addEventListener('change', applyUpscalerDefaults);

$('upscale_run').addEventListener('click', () => {
  const model = $('upscaler_model').value;
  const factor = Math.max(1, parseFloat($('u_factor').value) || 1);
  if (!model || !uInputB64) {
    setTimer('utimer', 'utimer_text', 'error',
      !model ? 'error: select an upscaler model' : 'error: load an input image');
    return;
  }
  runWithBusy({
    btn: $('upscale_run'),
    overlay: $('uoverlay'),
    timerEl: 'utimer',
    timerTextEl: 'utimer_text',
    request: () => postJSON('/upscale', {
      image_b64: uInputB64, upscale_factor: factor, pixel_upscaler: model,
    }),
    onSuccess: async (blob) => {
      if (uOutUrl) URL.revokeObjectURL(uOutUrl);
      uOutUrl = URL.createObjectURL(blob);
      showOutputPreview('usingle', 'uresult', 'uplaceholder', 'u_img', uOutUrl);
      setStageActions($('udownload'), $('uinfo_btn'), true);
      uOutMeta = await decodeMeta(blob, 'upscale_data');
      renderUpscaleInfo();
    },
  });
});

$('udownload').addEventListener('click', () => download(uOutUrl, 'upscaled.png'));
$('uinfo_btn').addEventListener('click', () => openInfo('Upscale info', renderUpscaleInfo));

/* ------------------------------------------------------------------------- the top bar */

let shownView = 'generate';

function showView(view) {
  /* A tab that names no view is asked to hide all of them, which reads as a page with no
     layout at all rather than a bar that did not wire up. */
  if (!$(`view-${view}`)) return;
  shownView = view;
  document.querySelectorAll('.view')
    .forEach(v => v.classList.toggle('hidden', v.id !== `view-${view}`));
  document.querySelectorAll('.bar-tabs .tab')
    .forEach(x => x.classList.toggle('active', x.dataset.tab === view));
}

document.querySelectorAll('.bar-tabs .tab').forEach(t =>
  t.addEventListener('click', () => showView(t.dataset.tab)));

function initMenu() {
  const pop = $('menu_pop');
  const shown = () => !pop.classList.contains('hidden');
  const set = (on) => {
    pop.classList.toggle('hidden', !on);
    $('menu_btn').setAttribute('aria-expanded', on ? 'true' : 'false');
  };
  $('menu_btn').addEventListener('click', (e) => {
    e.stopPropagation();
    set(!shown());
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('#menu_pop')) set(false);
  });
}

const START_CARDS = [
  {intent: 'image', icon: 'image', label: 'Image'},
  {intent: 'video', icon: 'video', label: 'Video'},
  {intent: 'mesh', icon: 'shapes', label: 'Shape'},
  {view: 'upscale', icon: 'image-up', label: 'Upscale', title: 'Make a picture you already have bigger'},
  {view: 'controlmap', icon: 'layers', label: 'Map', title: 'Edges, depth or pose, out of a picture'},
];

function initIntents() {
  $('start').innerHTML = `<div class="start-ask">What do you want to make?</div>
    <div class="start-cards">${START_CARDS.map((one) => `<button class="start-card ctrl"${
      one.intent ? ` data-intent="${one.intent}"` : ` data-view="${one.view}"`} ${
      one.title ? `title="${one.title}"` : ''}>
      ${icon(one.icon)}<span>${one.label}</span>
    </button>`).join('')}</div>
    <div class="start-hint">Nothing is loaded — or start the server with
      <span class="kbd">--recipe NAME</span></div>`;
  for (const btn of $('start').querySelectorAll('[data-intent]')) {
    btn.addEventListener('click', () => chooseModel(btn.dataset.intent));
  }
  for (const btn of $('start').querySelectorAll('[data-view]')) {
    btn.addEventListener('click', () => showView(btn.dataset.view));
  }
}

/* A glyph the markup names instead of draws, so index.html never repeats a path: `LUCIDE`
   is the one place any icon is written. */
function hydrateIcons() {
  for (const one of document.querySelectorAll('[data-icon]')) {
    one.insertAdjacentHTML('afterbegin', icon(one.dataset.icon));
    one.removeAttribute('data-icon');
  }
}

/* --------------------------------------------------------------------------- boot */

hydrateIcons();
for (const flow of Object.values(FLOWS)) bindFlow(flow.prefix);
initMenu();
initIntents();
$('info_modal_close').addEventListener('click', closeInfo);
$('info_backdrop').addEventListener('click', closeInfo);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeInfo(); });

loadUpscalers();
registerKnobs('postprocess', '/postprocess');
loadKnobs('postprocess', ['']);
applyModelState();
