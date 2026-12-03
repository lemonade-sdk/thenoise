
let currentUrl = null;
let currentMeta = null;

/* The latent pass /health says the loaded model ships. The preview is the server's own
   arithmetic on the server's own numbers. */
let latentPass = null;

/* The latent pass's own gain as a form asks for it: an unset select takes the loaded
   model's answer, which for a release whose recipe is the pass means that it runs. */
function latentFactor(prefix) {
  const asked = parseTriState($(prefix + 'upscale').value);
  return latentPass && (asked === true || (asked === null && latentPass.default))
    ? latentPass.scale : 1;
}

function upscaleFactor(prefix) {
  let factor = latentFactor(prefix);
  const name = $(prefix + 'pixel_upscaler').value;
  if (name) factor *= upscalerScales[name] || 1;
  return factor;
}

function updateFinalRes(prefix) {
  if (prefix === 'edit_') { updateEditFinalRes(); return; }
  const w = parseInt($('width').value, 10);
  const h = parseInt($('height').value, 10);
  renderRes($('final_res'), w, h, upscaleFactor(''));
}

function updateEditFinalRes() {
  const d = editTargetDims();
  renderRes($('edit_final_res'), d && d.w, d && d.h, upscaleFactor('edit_'));
}

['', 'edit_'].forEach(p => {
  $(p + 'upscale').addEventListener('change', () => updateFinalRes(p));
  $(p + 'pixel_upscaler').addEventListener('change', () => updateFinalRes(p));
});

/* Panes outside app.js register their size preview here: the loaded model's pass is what
   scales it, and that answer can arrive after the pane first drew. */
const RES_PREVIEW = [];
$('width').addEventListener('input', () => updateFinalRes(''));
$('height').addEventListener('input', () => updateFinalRes(''));

let editRefs = [];

function editTargetDims() {
  const ew = parseInt($('edit_width').value, 10);
  const eh = parseInt($('edit_height').value, 10);
  return ew && eh ? { w: ew, h: eh } : null;
}

$('edit_width').addEventListener('input', updateEditFinalRes);
$('edit_height').addEventListener('input', updateEditFinalRes);

const genHist = makeHistory({
  containerId: 'history_items', rootId: 'history', alt: 'generation',
  onSelect: (item) => {
    currentUrl = item.url;
    currentMeta = item.meta;
    showResult('image', 'placeholder', item.url);
    renderInfo(item.meta);
    applySettings('', item.meta);
    setStageActions($('download'), $('info_btn'), true);
  },
});

function applySettings(prefix, meta) {
  if (!meta) return;
  const p = prefix ? prefix + '_' : '';
  $(p + 'prompt').value = meta.prompt ?? '';
  $(p + 'negative_prompt').value = meta.negative_prompt ?? '';
  if (meta.width != null) $(p + 'width').value = meta.width;
  if (meta.height != null) $(p + 'height').value = meta.height;
  if (meta.steps != null) $(p + 'steps').value = meta.steps;
  if (meta.guidance_scale != null) $(p + 'guidance_scale').value = meta.guidance_scale;
  if (meta.seed != null) $(p + 'seed').value = meta.seed;
  if (meta.sampler) $(p + 'sampler').value = meta.sampler;
  if (meta.attention) $(p + 'attention').value = meta.attention;
  if (meta.upscale) {
    /* Ask again for the passes the file says it made; the refine knobs are left alone,
       being what they resolved to rather than what the caller typed. A bare boolean is a
       PNG from before the pass list, where true could only have meant the latent pass. */
    const passes = meta.upscale.passes || [];
    const latent = meta.upscale === true || passes.some((x) => x.domain === 'latent');
    $(p + 'upscale').value = latent ? 'true' : 'false';
    const pixel = passes.find((x) => x.domain === 'pixel');
    if (pixel) $(p + 'pixel_upscaler').value = pixel.name;
  }
  restoreKnobs('postprocess', p, meta);
  if (Array.isArray(meta.lora_specs)) {
    $(p + 'lora_specs').value = meta.lora_specs.join('\n');
  }
  updateFinalRes(p);
}

bindSwap('swap', 'width', 'height');
bindSwap('eswap', 'edit_width', 'edit_height', updateEditFinalRes);

$('download').addEventListener('click', () =>
  download(currentUrl, `thenoise_${seedName(currentMeta, 'x')}.png`));

let upscalerScales = {};

async function loadUpscalers() {
  let names = [];
  const data = await fetchJSON('/upscalers');
  if (data) {
    names = (data.upscalers || []).sort();
    upscalerScales = data.scales || {};
  }
  for (const p of ['', 'edit_']) {
    const sel = $(p + 'pixel_upscaler');
    const none = sel.firstElementChild;
    sel.innerHTML = '';
    sel.appendChild(none);
    fillSelect(sel, names);
  }
  fillSelect($('upscaler_model'), names);
  applyUpscalerDefaults();
  const noUpscalers = names.length === 0;
  $('no_upscaler').classList.toggle('hidden', !noUpscalers);
  for (const p of ['', 'edit_']) {
    $(p + 'pixel_upscaler_field').classList.toggle('hidden', noUpscalers);
    updateFinalRes(p);
  }
}

initLora('');
initLora('edit_');

document.addEventListener('click', e => {
  if (!e.target.closest('.lora-field')) {
    document.querySelectorAll('.lora-ac.open').forEach(a => a.classList.remove('open'));
  }
});

loadUpscalers();
registerKnobs('postprocess', '/postprocess');
loadKnobs('postprocess', ['', 'edit_']);

const MODEL_VIEWS = ['generate', 'video', 'mesh', 'edit'];

let mediumView = 'generate';
let shownView = 'generate';
function showView(view) {
  shownView = view;
  document.querySelectorAll('.view')
    .forEach(v => v.classList.toggle('hidden', v.id !== 'view-' + view));
  document.querySelectorAll('.tab[data-tab]')
    .forEach(x => x.classList.toggle('active', x.dataset.tab === view));
  $('generate_tab').classList.toggle('active', view === mediumView);
}
$('generate_tab').addEventListener('click', () => showView(mediumView));
document.querySelectorAll('.tab[data-tab]').forEach(t =>
  t.addEventListener('click', () => showView(t.dataset.tab)));
function fillSamplers(names) {
  if (!names || !names.length) return;
  for (const id of ['sampler', 'edit_sampler', 'video_sampler', 'mesh_sampler']) {
    const sel = $(id);
    const keep = sel.value;
    fillSelect(sel, ['', ...names], name => name || 'auto');
    sel.value = keep === '' || names.includes(keep) ? keep : '';
  }
}

function fillAttention(methods) {
  const words = (methods || []).filter((m) => m !== 'auto');
  const choice = words.length >= 2;
  for (const id of ['attention', 'edit_attention', 'video_attention', 'mesh_attention']) {
    const sel = $(id);
    if (!sel) continue;
    const keep = sel.value;
    fillSelect(sel, ['', ...words], (m) => m || 'auto');
    sel.value = choice && words.includes(keep) ? keep : '';
    $(id + '_field').classList.toggle('hidden', !choice);
  }
}

function knobLabel(knob, value) {
  if (knob === 'mc_level' && value > 0) {
    const over = 1 / value;
    if (over > 1 && Math.abs(over - Math.round(over)) < 1e-6) return '1/' + Math.round(over);
  }
  return String(value);
}
function fillKnobs(knobs) {
  if (!knobs) return;
  for (const [knob, steps] of Object.entries(knobs)) {
    const sel = $('mesh_' + knob);
    if (!sel || !Array.isArray(steps)) continue;
    const words = new Map(steps.map(step => [String(step.value), step.name]));
    const offered = [...words.keys()];
    const keep = sel.value;
    fillSelect(sel, ['', ...offered], value => words.get(value) || 'auto');
    sel.value = offered.includes(keep) ? keep : '';
  }
}
async function applyModelState() {
  let models = null;
  let caps = {};
  let samplers = null;
  let knobs = null;
  let rgba = false;
  try {
    const res = await fetchOrGone('/health', undefined, PATIENCE);
    if (res.ok) {
      const data = await res.json();
      models = data.models || [];
      caps = data.capabilities || {};
      samplers = data.samplers || null;
      knobs = data.knobs || null;
      rgba = (data.pixel_channels || 3) > 3;
    }
  } catch (e) { }
  const hasModel = models !== null && models.length > 0;
  const noModel = models !== null && !hasModel;
  const capable = (name) => models === null || !!caps[name];
  const video = caps.video || null;
  const mesh = caps.mesh || null;
  const takesImage = models === null || !!caps.image?.i2i;
  document.body.classList.toggle('rgba_out', rgba);
  mediumView = hasModel ? (video ? 'video' : mesh ? 'mesh' : 'generate') : 'generate';
  if (MODEL_VIEWS.includes(shownView)) showView(mediumView);
  $('edit_tab').classList.toggle('hidden', mediumView !== 'generate');
  $('no_model').classList.toggle('hidden', !noModel);
  $('edit_no_model').classList.toggle('hidden', !noModel);
  $('edit_no_support').classList.toggle('hidden', !hasModel || takesImage);
  const kv = $('edit_kv_cache');
  const hasKvCache = capable('kv_cache');
  kv.disabled = !hasKvCache;
  if (!hasKvCache) kv.value = '';
  kv.title = hasKvCache ? '' : 'the loaded model has no reference-latent KV cache';
  const method = $('edit_ref_method');
  const methods = caps.ref_methods || [];
  const picked = method.value;
  method.replaceChildren(new Option('auto', ''), ...methods.map((m) => new Option(m, m)));
  method.value = methods.includes(picked) ? picked : '';
  method.disabled = methods.length < 2;
  method.title = method.disabled
    ? 'the loaded model has only one way with a reference' : '';
  $('video_i2v_field').classList.toggle('hidden', !video?.i2v);
  $('video_flf2v_field').classList.toggle('hidden', !video?.flf2v);
  $('video_ref2v_field').classList.toggle('hidden', !video?.ref2v);
  const views = (mesh && mesh.mv2d) || 1;
  $('mesh_file').multiple = views > 1;
  $('mesh_views_hint').classList.toggle('hidden', views < 2);
  const up = caps.upscale || null;
  latentPass = up && up.passes && up.passes.length
    ? { scale: up.passes[0].scale, default: !!up.default } : null;
  for (const p of ['', 'edit_', 'video_']) {
    $(p + 'upscale_field').classList.toggle('hidden', !latentPass);
    $(p + 'refine_field').classList.toggle('hidden', !latentPass);
    if (!latentPass) {
      // A knob left filled would ask this model for the pass it does not have.
      $(p + 'upscale').value = '';
      $(p + 'refine_steps').value = '';
      $(p + 'refine_denoise').value = '';
    }
  }
  fillSamplers(samplers);
  fillAttention(caps.attention_methods);
  fillKnobs(knobs);
  updateFinalRes('');
  updateEditFinalRes();
  RES_PREVIEW.forEach((refresh) => refresh());
}
applyModelState();
const genJob = { id: null };
const GEN_PROGRESS = { root: 'genprogress', label: 'genprogress_label', bar: 'genbar',
  labels: { conditioning: 'reading the prompt', sampling: 'drawing',
            decoding: 'finishing the image' } };
$('generate').addEventListener('click', () => {
  if (!validateDims('')) return;
  runQueuedJob({
    job: genJob,
    submit: '/jobs/text2image',
    body: collectSettings(''),
    btn: $('generate'),
    cancelBtn: $('gencancel'),
    overlay: $('overlay'),
    timerEl: 'timer',
    timerTextEl: 'timer_text',
    progress: GEN_PROGRESS,
    onArtifact: async (blob) => {
      currentUrl = URL.createObjectURL(blob);
      setStageActions($('download'), $('info_btn'), true);
      showResult('image', 'placeholder', currentUrl);
      const meta = await decodeMeta(blob, 'generation_data');
      currentMeta = meta;
      renderInfo(meta);
      genHist.add(currentUrl, meta);
    },
  });
});
$('gencancel').addEventListener('click', () => cancelJob(genJob, $('gencancel')));
let uInputB64 = null;
let uInputDims = null;
let uOutUrl = null;
let uOutMeta = null;
async function loadUpscaleFile(file) {
  const image = await readImageFile(file);
  if (!image) return;
  uInputB64 = image.b64;
  uInputDims = image.dims;
  updateUpscaleTabFactor();
  if (uOutUrl) { URL.revokeObjectURL(uOutUrl); uOutUrl = null; }
  uOutMeta = null;
  setStageActions($('udownload'), $('uinfo_btn'), false);
  showInputPreview(image.dataUrl, file, {
    singleImg: 'usingle_img', single: 'usingle', result: 'uresult',
    placeholder: 'uplaceholder', dzName: 'dz_name', dzHint: 'dz_hint',
  });
  $('upscale').disabled = false;
  applyUpscalerDefaults();
}
bindDropzone('dropzone', 'file', files => loadUpscaleFile(files[0]));
function updateUpscaleTabFactor() {
  const factor = parseFloat($('u_factor').value) || 1;
  $('u_factor_val').textContent = factor.toFixed(2);
  renderRes($('u_final_res'),
    uInputDims && uInputDims.w, uInputDims && uInputDims.h, factor);
}
function updateUpscaleTabMax() {
  const model = $('upscaler_model').value;
  const max = model ? (upscalerScales[model] || 2) : 1;
  clampSlider($('u_factor'), max);
  updateUpscaleTabFactor();
}
function applyUpscalerDefaults() {
  const model = $('upscaler_model').value;
  const scale = upscalerScales[model];
  if (scale) $('u_factor').value = scale;
  updateUpscaleTabMax();
}
$('u_factor').addEventListener('input', updateUpscaleTabFactor);
$('upscaler_model').addEventListener('change', applyUpscalerDefaults);
function renderUpscaleInfo(meta) {
  const rows = [['Input resolution', uInputDims ? uInputDims.w + ' × ' + uInputDims.h : '—', '']];
  const up = $('u_img');
  if (up.naturalWidth) rows.push(['Output resolution', up.naturalWidth + ' × ' + up.naturalHeight, '']);
  if (meta) {
    rows.push(['Upscaler model', meta.upscaler_model, '']);
    rows.push(['Upscale factor', meta.upscale_factor, '']);
  }
  renderInfoRows(rows);
}
$('upscale').addEventListener('click', () => {
  const model = $('upscaler_model').value;
  const factor = Math.max(1, parseFloat($('u_factor').value) || 1);
  if (!model || !uInputB64) {
    setTimer('utimer', 'utimer_text', 'error',
      !model ? 'error: select an upscaler model' : 'error: load an input image');
    return;
  }
  runWithBusy({
    btn: $('upscale'),
    overlay: $('uoverlay'),
    timerEl: 'utimer',
    timerTextEl: 'utimer_text',
    request: async () => {
      return await postJSON('/upscale', {
        image_b64: uInputB64,
        upscale_factor: factor,
        pixel_upscaler: model,
      });
    },
    onSuccess: async (blob) => {
      if (uOutUrl) URL.revokeObjectURL(uOutUrl);
      uOutUrl = URL.createObjectURL(blob);
      showOutputPreview('usingle', 'uresult', 'uplaceholder', 'u_img', uOutUrl);
      setStageActions($('udownload'), $('uinfo_btn'), true);
      uOutMeta = await decodeMeta(blob, 'upscale_data');
      renderUpscaleInfo(uOutMeta);
    },
  });
});
$('udownload').addEventListener('click', () => {
  download(uOutUrl, 'upscaled.png');
});
let eOutUrl = null;
let eOutMeta = null;
function addEditRefs(files) {
  [...files].forEach(async file => {
    const image = await readImageFile(file);
    if (!image) return;
    editRefs.push({ ...image, name: file.name });
    renderEditRefs();
    resetEditResult();
    updateEditFinalRes();
  });
}
function renderEditRefs() {
  const box = $('edit_refs');
  box.innerHTML = '';
  editRefs.forEach((r, i) => {
    const div = addThumb(box, {
      src: r.dataUrl, alt: 'reference ' + (i + 1), cls: i === 0 ? 'first' : '',
      title: r.name + (i === 0 ? ' (sets output size)' : ''),
      onRemove: () => {
        editRefs.splice(i, 1);
        renderEditRefs();
        resetEditResult();
        updateEditFinalRes();
      },
    });
    if (i === 0) {
      const badge = document.createElement('span');
      badge.className = 'first-badge';
      badge.textContent = '1st';
      div.appendChild(badge);
    }
  });
}
function resetEditResult() {
  eOutUrl = null;
  eOutMeta = null;
  setStageActions($('edownload'), $('einfo_btn'), false);
  hideResult('e_img', 'eplaceholder');
  $('edit_btn').disabled = editRefs.length === 0;
}
bindDropzone('edit_dropzone', 'edit_file', addEditRefs);
document.addEventListener('paste', e => {
  if ($('view-edit').classList.contains('hidden')) return;
  const images = [...(e.clipboardData?.items || [])]
    .filter(item => item.kind === 'file' && item.type.startsWith('image/'))
    .map(item => item.getAsFile())
    .filter(Boolean);
  if (!images.length) return;
  e.preventDefault();
  addEditRefs(images);
});
const editHist = makeHistory({
  containerId: 'ehistory_items', rootId: 'ehistory', alt: 'edit',
  onSelect: (item) => {
    eOutUrl = item.url;
    eOutMeta = item.meta;
    showResult('e_img', 'eplaceholder', item.url);
    renderInfo(item.meta);
    applySettings('edit', item.meta);
    setStageActions($('edownload'), $('einfo_btn'), true);
  },
});
function editExtras() {
  const extra = {
    image: editRefs.length === 1 ? editRefs[0].b64 : editRefs.map(r => r.b64),
  };
  const kvSelect = $('edit_kv_cache');
  const kv = kvSelect.disabled ? null : parseTriState(kvSelect.value);
  if (kv !== null) extra.kv_cache = kv;
  const method = $('edit_ref_method').value;
  if (method) extra.ref_method = method;
  return extra;
}
const editJob = { id: null };
const EDIT_PROGRESS = { root: 'editprogress', label: 'editprogress_label', bar: 'editbar',
  labels: { conditioning: 'reading the image', sampling: 'redrawing',
            decoding: 'finishing the image' } };
$('edit_btn').addEventListener('click', () => {
  if (editRefs.length === 0) return;
  if (!validateDims('edit_')) return;
  runQueuedJob({
    job: editJob,
    submit: '/jobs/edit',
    body: collectSettings('edit_', editExtras()),
    btn: $('edit_btn'),
    cancelBtn: $('editcancel'),
    overlay: $('eoverlay'),
    timerEl: 'etimer',
    timerTextEl: 'etimer_text',
    progress: EDIT_PROGRESS,
    onArtifact: async (blob) => {
      eOutUrl = URL.createObjectURL(blob);
      showResult('e_img', 'eplaceholder', eOutUrl);
      setStageActions($('edownload'), $('einfo_btn'), true);
      eOutMeta = await decodeMeta(blob, 'edit_data');
      renderInfo(eOutMeta);
      editHist.add(eOutUrl, eOutMeta);
    },
  });
});
$('editcancel').addEventListener('click', () => cancelJob(editJob, $('editcancel')));
$('edownload').addEventListener('click', () =>
  download(eOutUrl, `thenoise_edit_${seedName(eOutMeta, 'x')}.png`));
$('info_btn').addEventListener('click', () => openInfo('Image info', () => renderInfo(currentMeta)));
$('uinfo_btn').addEventListener('click', () => openInfo('Upscale info', () => renderUpscaleInfo(uOutMeta)));
$('einfo_btn').addEventListener('click', () => openInfo('Edit info', () => renderInfo(eOutMeta)));
$('info_modal_close').addEventListener('click', closeInfo);
$('info_backdrop').addEventListener('click', closeInfo);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeInfo(); });
