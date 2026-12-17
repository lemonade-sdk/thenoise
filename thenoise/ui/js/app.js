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
    /* The ask over the picture acts on the same stage and the same job, so it waits with the
       rest: a second job while one is running has nothing to answer from but the first one's id. */
    also: [$(prefix + 'upscale')],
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

function showRefine(prefix, open) {
  const box = $(prefix + 'refine');
  const shown = open === undefined ? box.classList.contains('hidden') : open;
  box.classList.toggle('hidden', !shown);
  $(prefix + 'upscale').setAttribute('aria-expanded', String(shown));
  /* Poured on the way in: the card is rebuilt whenever the flows are, and a pool fetched once
     at boot would leave a card with no nets to choose from. */
  if (shown) {
    fillNets($(prefix + 'pixel_upscaler'), upscalerPool);
    sayRefineSize(prefix);
    paintRefineAsk(prefix);
  }
}

/* Which half of the card a flow may show. The stylesheet hides the same two things, and these are
   the rules it copies: a pixel net works on any picture, so only the picture flow asks for one,
   and the latent pass is a model's to run or not. */
const pixelOffered = (prefix) => mediumOf(prefix) === 'image';
const latentOffered = () => !!MODEL_CAPS.upscale;

const refineOn = (prefix) => latentOffered() && $(prefix + 'refine_on').checked;
const pixelWanted = (prefix) => pixelOffered(prefix) && $(prefix + 'pixel_on').checked;

function fillNets(box, names) {
  /* A pixel pass needs a net named: `/upscale` refuses an empty one, and the job route reads an
     empty one as no pixel pass at all. So the menu lists the installed nets and starts on the first
     of them — there is no answer either route would give to "whatever you like". */
  const chosen = box.value;
  const short = names.map(one => one.replace(/\.safetensors$/, ''));
  box.innerHTML = names.map((one, i) => `<option value="${short[i]}">${one}</option>`).join('');
  box.value = short.includes(chosen) ? chosen : (short[0] || '');
  box.disabled = !names.length;
}

/* One button, and what it does is what is ticked. Neither ticked asks nothing, so it cannot be
   pressed; both ticked is one job whose pass list ends in the net at its native scale, which is why
   the factor rail goes dead there rather than moving a number no route will read. */
function paintRefineAsk(prefix) {
  $(prefix + 'refine_on').disabled = !latentOffered();
  $(prefix + 'pixel_on').disabled = !pixelOffered(prefix);
  $(prefix + 'refine_run').disabled = !(refineOn(prefix) || pixelWanted(prefix));
  $(prefix + 'refine_scale_range').disabled = refineOn(prefix) || !pixelWanted(prefix);
  /* A half that is not ticked keeps its fields out of the way: they answer nothing, and a live box
     there promises the number inside it will be read. */
  for (const part of ['refine_steps', 'refine_denoise']) {
    $(prefix + part).disabled = !refineOn(prefix);
    $(prefix + part).title = refineOn(prefix) ? '' : 'tick Refine the picture first';
  }
  const net = $(prefix + 'pixel_upscaler');
  net.disabled = !pixelWanted(prefix) || !upscalerPool.length;
  net.title = pixelWanted(prefix) ? '' : 'tick Upscale the picture first';
  sayRefineSize(prefix);
}

function sayRefineSize(prefix) {
  const media = $(prefix + 'media');
  const range = $(prefix + 'refine_scale_range');
  const native = upscalerScales[$(prefix + 'pixel_upscaler').value];
  range.max = native || range.max;
  if (Number(range.value) > Number(range.max)) range.value = range.max;
  const factor = refineOn(prefix) ? native : (Number(range.value) || 1);
  $(prefix + 'refine_scale_min').textContent = range.min;
  $(prefix + 'refine_scale_max').textContent = range.max;
  paintRange(range);
  $(prefix + 'refine_res').textContent = factor && media.naturalWidth
    ? `${media.naturalWidth} × ${media.naturalHeight} → `
      + `${Math.round(media.naturalWidth * factor)} × ${Math.round(media.naturalHeight * factor)}`
    : '';
  $(prefix + 'refine_pool').classList.toggle('hidden', upscalerPool.length > 0);
}

function refineBody(prefix) {
  /* The picture you are looking at, as the form now holds it: picking an older result puts its
     own settings in the form, so the cleaning is asked of that one and not of whatever ran
     last. A seed left to chance would answer a different picture every press, so the seed that
     made this result stands in when the form does not carry one. */
  const body = runOf(prefix).body(prefix);
  const made = (stageOf(prefix).meta || {}).seed;
  if (made !== undefined && made !== null) body.seed = made;
  body.upscale = true;
  for (const part of ['refine_steps', 'refine_denoise']) {
    const asked = $(prefix + part).value;
    if (asked !== '') body[part] = Number(asked);
  }
  if (pixelWanted(prefix)) body.pixel_upscaler = $(prefix + 'pixel_upscaler').value;
  return body;
}

/* The pixel half alone asks nothing of the loaded model: it takes the bytes being shown, as they
   are, to the route that only runs a net over them, and that is the one route where a factor
   between 1 and the net's scale is honoured. Re-encoding them here would make the card answer a
   slightly different picture from the one on the stage. */
async function startRefinePixel(prefix) {
  const st = stageOf(prefix);
  const net = $(prefix + 'pixel_upscaler').value;
  if (!st.url) return;
  if (!net) {
    setTimer(prefix + 'timer', prefix + 'timer_text', 'error', 'error: no net in the pool');
    return;
  }
  const media = await readMediaFile(await (await fetch(st.url)).blob());
  if (!media) {
    setTimer(prefix + 'timer', prefix + 'timer_text', 'error', 'error: nothing to upscale');
    return;
  }
  const body = {image_b64: media.b64, upscale_factor: Number($(prefix + 'refine_scale_range').value),
                pixel_upscaler: net};
  showRefine(prefix, false);
  await runWithBusy({
    btn: $(prefix + 'refine_run'),
    also: [$(prefix + 'upscale')],
    settle: () => paintRefineAsk(prefix),
    timerEl: prefix + 'timer',
    timerTextEl: prefix + 'timer_text',
    request: () => postJSON('/upscale', body),
    onSuccess: async (blob) =>
      showArtifact(prefix, blob, await decodeMeta(blob, 'upscale_data')),
  });
}

/* The ask, on the route what is ticked belongs to. */
function startRefine(prefix) {
  if (refineOn(prefix)) {
    const body = refineBody(prefix);
    showRefine(prefix, false);
    runQueuedJob({
      job: stageOf(prefix).job,
      submit: runOf(prefix).submit(prefix, body),
      body,
      btn: $(prefix + 'refine_run'),
      also: [$(prefix + 'upscale')],
      settle: () => paintRefineAsk(prefix),
      cancelBtn: $(prefix + 'cancel'),
      timerEl: prefix + 'timer',
      timerTextEl: prefix + 'timer_text',
      progress: progressOf(prefix),
      onArtifact: async (blob, status) =>
        showArtifact(prefix, blob, await runOf(prefix).meta(prefix, blob, status, body)),
    });
    return;
  }
  if (pixelWanted(prefix)) startRefinePixel(prefix);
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
  initLoraChips(prefix);
  renderLoraChips(prefix);
  $(prefix + 'run').addEventListener('click', () => startRun(prefix));
  $(prefix + 'history_reset').addEventListener('click', () => freshForm(prefix));
  if (hasStageAction(prefix, 'upscale')) {
    $(prefix + 'upscale').addEventListener('click', () => showRefine(prefix));
    $(prefix + 'refine_hide').addEventListener('click', () => showRefine(prefix, false));
    for (const tick of ['refine_on', 'pixel_on']) {
      $(prefix + tick).addEventListener('change', () => paintRefineAsk(prefix));
    }
    $(prefix + 'pixel_upscaler').addEventListener('change', () => sayRefineSize(prefix));
    $(prefix + 'refine_scale_range').addEventListener('input', () => sayRefineSize(prefix));
    $(prefix + 'refine_run').addEventListener('click', () => startRefine(prefix));
  }
  $(prefix + 'cancel').addEventListener('click', () => cancelJob(st.job, $(prefix + 'cancel')));
  $(prefix + 'download').addEventListener('click', () =>
    download(st.url, runOf(prefix).name(prefix, st.meta)));
  $(prefix + 'info').addEventListener('click', () =>
    openInfo(runOf(prefix).title, () => runOf(prefix).info(prefix, st.meta)));
  /* Only where the flow offers the action: a shape is turned, not zoomed, so `mesh_full` was
     never drawn and there is nothing to bind. */
  if (hasStageAction(prefix, 'full')) {
    $(prefix + 'full').addEventListener('click', () => showActualSize(st.url));
  }
  if (hasStageAction(prefix, 'ref')) {
    /* The picture you just made becomes the reference of the next run: the slot holds it, and the
       slot alone decides that the run is an edit rather than a text2image. The pane opens on the
       tab that shows the reference, because a filled slot nobody can see is a run the person did
       not agree to. */
    $(prefix + 'ref').addEventListener('click', async () => {
      const blob = await fetch(st.url).then(res => res.ok ? res.blob() : null);
      if (!blob) return;
      await slotAdopt(prefix, 'refs', [new File([blob], 'from this run.png',
        {type: blob.type || 'image/png'})]);
    });
  }
  onSlotChange(prefix, () => resetResult(prefix));
}

function resetResult(prefix) {
  stageOf(prefix).meta = null;
  setStageActions($(prefix + 'download'), $(prefix + 'info'), false);
  runOf(prefix).hide(prefix);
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
  showSize(prefix);
}

/* The `+` at the head of the strip: a fresh form for this flow. Every field goes back to what it
   declares, the slots let go of their files, the knob sets empty, and the resident recipe's
   numbers are poured on top — the state a model swap leaves, without the swap. Clearing everything
   is the point: selecting a result fills the form from that run's metadata, which the recipe pass
   alone has no claim on, because it only touches the fields the model names. `resolved` fields are
   left alone; they mirror what a run answered rather than what anyone typed. */
function freshForm(prefix) {
  const flow = flowOfPrefix(prefix);

  for (const name of PANES[prefix]) {
    const field = FIELDS[name];
    if (field.resolved) continue;
    const el = $(prefix + name);
    if (el) el.value = field.default ?? '';
  }
  /* `SLOTS` is what a slot holds, so it is what says which slots this flow has files in. */
  for (const id of Object.keys(SLOTS[prefix] || {})) slotClear(prefix, id);
  for (const set of flow.knobs) restoreKnobs(set, prefix, {});
  refreshForm();
  defaultsApplied = null;
  applyRecipeDefaults();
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

/* Names the model was built with, offered as text rather than a menu: several can be asked at
   once, and the empty box is the model's own choice while the word `none` is an explicit list of
   nothing. What is typed and no longer supported is dropped, since it would be refused. */
/* What the loaded model was built with, as cells you can take away. A model that answers no names
   gets no field: there is nothing here to permit. A name typed or remembered that this model does
   not answer is cleared rather than sent to be refused. */
function fillOptimizations(supported) {
  const offered = supported || [];
  for (const flow of Object.values(FLOWS)) {
    const box = $(flow.prefix + 'optimizations');
    if (!box) continue;
    renderWordCells(flow.prefix + 'optimizations', offered);
    const keep = box.value.trim();
    if (keep && keep !== 'none'
        && !keep.split(',').every((one) => offered.includes(one.trim()))) box.value = '';
    $(flow.prefix + 'optimizations_field').classList.toggle('hidden', offered.length === 0);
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
  /* Whether the model half of the Upscale card exists at all. A model reports `upscale` as the
     latent pass it can run now, or False for one it would have to fetch first. */
  document.body.classList.toggle('refines_latent', !!caps.upscale);
  const video = caps.video || null;
  const mesh = caps.mesh || null;
  document.body.classList.toggle('rgba_out', (modelHealth?.pixel_channels || 3) > 3);
  $('start').classList.toggle('hidden', hasModel);
  markRailSoon();
  showFlow(hasModel ? (video ? 'video' : mesh ? 'mesh' : 'image') : 'image');

  showSlot('', 'refs', models === null || !!caps.image?.i2i);
  /* A model that reads no reference has no use for the stage's copy-as-reference button. */
  document.body.classList.toggle('takes_refs', models === null || !!caps.image?.i2i);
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
  fillOptimizations(caps.optimizations_supported);
  applyRecipeDefaults();
  refreshForm();
  for (const flow of Object.values(FLOWS)) showSize(flow.prefix);
}

/* --------------------------------------------------------------------- the Upscale view */

let upscalerScales = {};
let upscalerPool = [];
let uInputB64 = null;
let uInputDims = null;
let uOutUrl = null;
let uOutMeta = null;

async function loadUpscalers() {
  const data = await fetchJSON('/upscalers');
  const names = data ? (data.upscalers || []).sort() : [];
  upscalerScales = (data && data.scales) || {};
  upscalerPool = names;
  if (data) paintFill('upscalers', data);
  fillSelect($('upscaler_model'), names);
  /* A generation names the net without its extension, and an empty choice leaves the server to
     pick — the card does not choose a net the person did not. */
  for (const box of document.querySelectorAll('[id$=pixel_upscaler]')) fillNets(box, names);
  applyUpscalerDefaults();
  $('no_upscaler').classList.toggle('hidden', names.length > 0);
}

function updateUpscaleFactor() {
  const factor = $('u_factor');
  $('u_factor_val').textContent = (parseFloat(factor.value) || 1).toFixed(2);
  renderRes($('u_final_res'), uInputDims && uInputDims.w, uInputDims && uInputDims.h,
    parseFloat(factor.value) || 1);
  /* This is the one function every change comes through — a drag, the net's own native scale,
     the clamp that stops the slider there — so the ends of the rail and the accent are written
     here rather than declared in the markup, where they would go stale against the clamp. */
  $('u_factor_min').textContent = factor.min;
  $('u_factor_max').textContent = factor.max;
  paintRange(factor);
}

function applyUpscalerDefaults() {
  const scale = upscalerScales[$('upscaler_model').value];
  if (scale) $('u_factor').value = scale;
  clampSlider($('u_factor'), ($('upscaler_model').value ? upscalerScales[$('upscaler_model').value] : 0) || 2);
  updateUpscaleFactor();
  paintUpscaleReady();
}

/* Until a picture is on this view there is nothing to enlarge, so the net and its rail wait for it
   rather than offering a drag that answers nothing. The reason rides in the title, because a dead
   control with no word on it reads as a page that has stopped. */
function paintUpscaleReady() {
  const asked = !!uInputB64;
  for (const id of ['u_factor', 'upscaler_model']) {
    $(id).disabled = !asked;
    $(id).title = asked ? '' : 'drop a picture to enlarge first';
  }
  $('u_factor').closest('.slide-track').classList.toggle('inert', !asked);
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
    placeholder: 'uplaceholder', tiles: 'dz_tiles',
  });
  $('upscale_run').disabled = false;
  applyUpscalerDefaults();
}

bindDropzone('dropzone', 'file', files => loadUpscaleFile(files[0]), 'an image to enlarge');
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
  markRailSoon();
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

/* The welcome row under the asks: recipes of this app's own catalogue, chosen by hand, because
   nothing on the server counts usage and the client guessing from its own history would be the
   page inventing what is popular. `/models` lists recipes, so a family is the recipe directory
   it came from (`family` = the directory name) — `h3image` and `h3video` are one house, hence
   the same mark. */
const START_SHELF = [
  {family: 'moss-image', icon: 'moss'},
  {family: 'qwen-image2.1', icon: 'qwen'},
  {family: 'h3image', icon: 'minimax'},
  {family: 'ideogram', icon: 'ideogram'},
  {family: 'h3video', icon: 'minimax'},
  {family: 'ltx2.5', icon: 'ltx'},
  {family: 'krea2', icon: 'krea'},
  {family: 'hunyuan3d2.1', icon: 'hunyuan'},
];

function shelfPick(models, family) {
  /* INT8-ConvRot first — its own recipe, the smaller download and the faster run
     (docs/lemonade.md) — then the Turbo recipe where the family has one, then the shortest
     name, which is the base rather than an edit, ref2v or upscale spin of it. A family with no
     INT8 sibling is offered plain rather than left out. */
  const rank = (one) => (/-int8$/i.test(one.name) ? 0 : 2) + (/turbo/i.test(one.name) ? 0 : 1);
  return models.filter(one => one.family === family)
    .sort((a, b) => rank(a) - rank(b) || a.name.length - b.name.length)[0] || null;
}

function shelfTitle(entry) {
  return entry.loaded ? `${entry.name} is the resident model`
    : entry.downloaded ? `make ${entry.name} the resident model`
      : `fetch ${entry.size_gb ? entry.size_gb + ' GB' : 'it'} and load ${entry.name}`;
}

/* The words a recipe's name carries that are not the model's name: how it is quantized, how it
   is scheduled, how big it is. The row is where you recognise a model, so those go; the full
   recipe name rides in the tile's title and in the chooser. */
const SHELF_NOISE = /^(int8|convrot|turbo|sft|base|distilled|\d+steps?|\d+b)$/i;

function shelfName(name) {
  return name.split(/[-_ ]+/).filter(word => !SHELF_NOISE.test(word)).join('-');
}

function shelfFacts(index) {
  /* What this server can actually do, in its own numbers, before anyone asks. The count of
     recipes and of what is already in store come from the same answer the shelf is built from;
     the media are the ones a job can run. Nothing here is a claim the page cannot check. */
  const models = ((index || {}).models) || [];
  if (!models.length) return '';
  const store = models.filter(one => one.downloaded).length;
  const media = [...new Set(models.map(one => one.medium))];
  return [`<span>${models.length} recipes</span>`,
          `<span>${store} in store</span>`,
          `<span>${media.join(' \u00b7 ')}</span>`].join('');
}

async function renderShelf() {
  const index = await fetchJSON('/models');
  const facts = $('start_facts');
  if (facts) {
    facts.innerHTML = shelfFacts(index);
    facts.classList.toggle('hidden', !facts.innerHTML);
  }
  const picks = [];
  for (const one of START_SHELF) {
    const entry = shelfPick(((index || {}).models) || [], one.family);
    if (entry) picks.push({entry, icon: one.icon});
  }
  const box = $('start_models');
  if (!box) return;
  $('start_shelf').classList.toggle('hidden', !picks.length);
  /* What is already in store leads, so the first click loads rather than downloads. */
  picks.sort((a, b) => Number(!!b.entry.downloaded) - Number(!!a.entry.downloaded));
  box.innerHTML = picks.map(({entry, icon: key}) => `<button class="start-model" data-name="${
    entry.name}" title="${entry.name} — ${shelfTitle(entry)}">
    <span class="start-mark" style="-webkit-mask-image:url(static/img/models/${key}.svg);
      mask-image:url(static/img/models/${key}.svg)"></span>
    <span class="start-model-name">${shelfName(entry.name)}</span>
  </button>`).join('');
  for (const btn of box.querySelectorAll('.start-model')) {
    const found = picks.find(one => one.entry.name === btn.dataset.name);
    /* The swap's progress block lives in the chooser, so the chooser opens: one mechanism for
       fetching and loading a model, entered from two places. */
    btn.addEventListener('click', () => { openPanel(); loadModel(found.entry); });
  }
}

function initIntents() {
  $('start').innerHTML = `<img class="start-logo" src="static/logo.png"
    alt="TheNoise" title="TheNoise">
    <div class="start-ask">What do you want to make?</div>
    <div class="start-facts hidden" id="start_facts"></div>
    <div class="start-cards">${START_CARDS.map((one) => `<button class="start-card ctrl ask-${
      one.intent || one.view}"${one.intent ? ` data-intent="${one.intent}"` : ` data-view="${one.view}"`} ${
      one.title ? `title="${one.title}"` : ''}>
      ${icon(one.icon)}<span>${one.label}</span>
    </button>`).join('')}</div>
    <div class="start-shelf hidden" id="start_shelf">
      <div class="start-models" id="start_models"></div>
    </div>`;
  for (const btn of $('start').querySelectorAll('[data-intent]')) {
    btn.addEventListener('click', () => chooseModel(btn.dataset.intent));
  }
  for (const btn of $('start').querySelectorAll('[data-view]')) {
    btn.addEventListener('click', () => showView(btn.dataset.view));
  }
  renderShelf();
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
