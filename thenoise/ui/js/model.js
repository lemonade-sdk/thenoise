/* The model chip: which model is resident, and the swap that changes it.

 A swap is a job and not a request — a load that has to fetch runs for minutes, and it waits
 for whatever the server is doing — so this pane follows a job rather than a response, and it
 adopts a swap it did not start: another tab, a curl, or one already running when the page
 loaded. `GET /jobs` is what makes that possible, which is why nothing is added to `/health`.
*/

const MODEL_STAGES = {
  queued: 'in line', downloading: 'fetching the checkpoints',
  loading: 'reading the weights', unloading: 'putting the model down',
  completed: 'done', canceled: 'canceled', failed: 'failed',
};

/* Weights already moving have no half-state to leave, so a cancel here would be a lie: the
   button says so instead of dimming without a reason. */
const UNCANCELLABLE = ['loading', 'unloading'];

/* The three ways the server can be on its way somewhere else. */
const BUSY_STATES = ['downloading', 'loading', 'unloading'];

/* The run buttons a swap refuses. The pixel upscaler and the control maps are server
   configuration, not the resident model, and stay clickable. */
const RUN_BUTTONS = ['generate', 'edit_btn', 'video_generate', 'mesh_generate'];

const MODEL_CHIP_WORDS = { downloading: 'fetching', loading: 'loading',
  unloading: 'unloading' };

const SWAP_POLL_MS = 3000;   /* how long a swap started elsewhere takes to show up */

let modelsSeen = null;    /* the last GET /models */
let swappingJob = null;   /* the swap this page believes it is watching */
let watchedJob = null;    /* …and the one a poller is actually following */
let swappingTo = null;    /* the recipe a swap is heading for, for the chip to say so */
let cancelSent = false;   /* one ask per swap; the stage does not change the moment it lands */
let lastState = null;
let modelQuery = '';   /* what the panel's filter box holds, in words */

function fmtBytes(n) {
  if (!(n > 0)) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const step = Math.min(Math.floor(Math.log(n) / Math.log(1024)), units.length - 1);
  const value = n / Math.pow(1024, step);
  return `${value >= 10 || step === 0 ? Math.round(value) : value.toFixed(1)} ${units[step]}`;
}

const MODEL_PROGRESS = { root: 'model_progress', label: 'model_progress_label',
  bar: 'model_bar', labels: MODEL_STAGES, fmt: fmtBytes };

const shortRecipe = (name) => (name || '').replace(/^(user|builtin|extra)\./, '');

function paintChip(state, recipe) {
  const busy = BUSY_STATES.includes(state);
  const chip = $('model_chip');
  chip.classList.toggle('state-empty', !recipe);
  chip.classList.toggle('state-busy', busy);
  $('model_chip_name').textContent = shortRecipe(recipe) || 'no model';
  $('model_chip_state').textContent = swappingTo
    ? `switching to ${shortRecipe(swappingTo)}` : (MODEL_CHIP_WORDS[state] || '');
}

async function readHealth() {
  const health = await fetchJSON('/health');
  if (health) paintChip(health.model_state || 'empty', health.recipe);
  return health;
}

/* ------------------------------------------------------------------ the panel */

function recipeWords(entry) {
  /* The medium, plus the one label that changes what a client offers: `edit` is a mode of
     the image medium rather than another medium. */
  const extra = (entry.labels || []).filter(one => one === 'edit');
  return [entry.medium, ...extra].join(' · ');
}

function defaultsHint(entry) {
  const d = entry.defaults || {};
  const bits = [];
  if (d.steps) bits.push(`${d.steps} steps`);
  if (d.width && d.height) bits.push(`${d.width}×${d.height}`);
  if (d.frames) bits.push(`${d.frames} frames`);
  if (d.guidance_scale != null) bits.push(`cfg ${d.guidance_scale}`);
  return bits.join(' · ');
}

function presence(entry) {
  const parts = Object.values(entry.components);
  const here = parts.filter(one => one.present).length;
  return here === parts.length ? { word: 'here', complete: true }
    : { word: `${here} of ${parts.length} in store`, complete: false };
}

function modelWords(entry) {
  /* What one row says about itself, in the words a filter has to match: the names it
     answers to and the kinds it is, which is everything the row prints but the numbers. */
  return [entry.name, entry.full_name, entry.family, entry.registry, entry.medium,
          ...(entry.labels || [])].join(' ').toLowerCase();
}

function modelRows(index) {
  /* Every recipe the server can load that the filter leaves, the ones it already holds
     first: a click that starts a 40 GB fetch should be the deliberate one, not the first
     row in the list. Every word counts, so "video turbo" narrows rather than widens. */
  const words = modelQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const here = index.models.filter(one => !words.length
    || words.every(word => modelWords(one).includes(word)));
  return here.sort((a, b) => Number(b.downloaded) - Number(a.downloaded)
    || a.name.localeCompare(b.name));
}

function modelRow(entry) {
  const row = document.createElement('button');
  row.type = 'button';
  row.className = 'model-row' + (entry.loaded ? ' resident' : '');
  row.disabled = !!swappingJob;
  const main = document.createElement('span');
  main.className = 'model-row-main';
  const name = document.createElement('span');
  name.className = 'model-row-name';
  name.textContent = entry.name;
  const sub = document.createElement('span');
  sub.className = 'model-row-sub';
  sub.textContent = [recipeWords(entry), defaultsHint(entry)].filter(Boolean).join(' · ');
  main.append(name, sub);
  const side = document.createElement('span');
  side.className = 'model-row-side';
  const size = document.createElement('span');
  size.className = 'model-row-size';
  /* The recipe's own figure: what the whole model weighs, not what is missing of it — a
     recipe carries one number and the registry is not asked for anything here. */
  size.textContent = entry.size_gb ? `${entry.size_gb} GB` : '';
  const here = document.createElement('span');
  const state = presence(entry);
  here.className = 'model-row-state' + (state.complete ? ' complete' : '');
  here.textContent = entry.loaded ? 'resident' : state.word;
  side.append(size, here);
  row.append(main, side);
  row.title = entry.loaded ? 'reload it from its checkpoints'
    : state.complete ? 'make it the resident model'
      : 'fetch what is missing, then make it the resident model';
  row.addEventListener('click', () => loadModel(entry));
  return row;
}

function renderPanel() {
  const health = modelHealth || {};
  const loaded = !!health.engine;
  const resident = modelsSeen && (modelsSeen.models.find(one => one.loaded) || null);
  $('model_resident_name').textContent = loaded
    ? (resident ? resident.name : shortRecipe(health.recipe)) : 'no model loaded';
  const sub = [];
  if (loaded) {
    sub.push(health.engine, health.medium);
    if (health.recipe && (!resident || resident.name !== shortRecipe(health.recipe))) {
      sub.push(health.recipe);
    }
  }
  $('model_resident_sub').textContent = sub.join(' · ');
  $('model_unload').disabled = !loaded || !!swappingJob;
  $('model_reload').disabled = !loaded || !!swappingJob;
  $('model_reload').title = 'rebuild it from the same checkpoints — the repair for a model '
    + 'that has got itself into a state no request can undo';

  const list = $('model_list');
  list.innerHTML = '';
  if (!modelsSeen) {
    $('model_note').textContent = 'reading the recipes…';
    return;
  }
  const rows = modelRows(modelsSeen);
  for (const entry of rows) list.appendChild(modelRow(entry));
  $('model_note').textContent = recipeCount(modelsSeen.models.length, rows.length);
}

function recipeCount(found, shown) {
  if (!found) return 'no recipes found';
  const plural = shown === 1 ? 'recipe' : 'recipes';
  if (!shown) return `no recipe matches \u201c${modelQuery.trim()}\u201d`;
  return shown === found ? `${found} ${plural} found`
                         : `${shown} of ${found} ${plural}`;
}

function openPanel() {
  $('model_modal').classList.remove('hidden');
  $('model_search').focus();
  renderPanel();
  if (modelsSeen) return;
  fetchJSON('/models').then((data) => {
    modelsSeen = data;
    if (!$('model_modal').classList.contains('hidden')) renderPanel();
  });
}

function closePanel() {
  $('model_modal').classList.add('hidden');
}

/* ---------------------------------------------------------------------- swaps */

function setSwapping(on) {
  document.body.classList.toggle('swapping', on);
  for (const id of RUN_BUTTONS) $(id).title = on ? 'a model swap is running' : '';
}

document.addEventListener('click', (event) => {
  /* Blocked rather than dimmed-and-forgotten: the run buttons hold their own reasons for
     being disabled, and a swap is not entitled to overwrite them. */
  if (!document.body.classList.contains('swapping')) return;
  if (!event.target.closest('#' + RUN_BUTTONS.join(', #'))) return;
  event.preventDefault();
  event.stopPropagation();
}, true);

async function loadModel(entry) {
  if (swappingJob) return;
  swappingTo = entry.full_name;
  /* No switch for fetching: a recipe the server was given is one it is expected to be able
     to load, and the row already says what it will have to fetch first. */
  await submitSwap('/models/load', { name: entry.full_name, download: true });
}

async function unloadModel() {
  if (swappingJob) return;
  swappingTo = null;
  await submitSwap('/models/unload', {});
}

async function submitSwap(url, body) {
  setTimer('model_timer', 'model_timer_text', 'running', '');
  let accepted;
  try {
    accepted = await postJSONData(url, body);
  } catch (e) {
    swappingTo = null;
    setTimer('model_timer', 'model_timer_text', 'error', 'error: ' + e.message);
    renderPanel();
    return;
  }
  swappingJob = accepted.id;
  setSwapping(true);
  setProgress(MODEL_PROGRESS, { stage: 'queued' });
  renderPanel();
  watch(accepted.id);
}

function showSwapProgress(p) {
  setProgress(MODEL_PROGRESS, p);
  const stoppable = !cancelSent && !UNCANCELLABLE.includes(p.stage);
  $('model_cancel').disabled = !swappingJob || !stoppable;
  $('model_cancel').title = stoppable ? 'stop the swap'
    : 'the weights are moving; that part runs to its end';
}

async function watch(id) {
  if (watchedJob === id) return;
  watchedJob = id;
  try {
    await swapSettled(await pollJob(id, showSwapProgress));
  } catch (e) {
    setTimer('model_timer', 'model_timer_text', 'error', 'error: ' + e.message);
    await finishSwap();
  }
}

async function swapSettled(record) {
  if (record.status === 'completed') {
    setTimer('model_timer', 'model_timer_text', 'done',
      record.resolved && record.resolved.action === 'unload'
        ? 'nothing loaded' : STAGE_WORDS.completed);
    await reloadForNewModel();
  } else if (record.status === 'canceled') {
    setTimer('model_timer', 'model_timer_text', 'error', STAGE_WORDS.canceled);
    await readHealth();
  } else {
    setTimer('model_timer', 'model_timer_text', 'error',
      'error: ' + (record.error || STAGE_WORDS[record.status] || record.status));
    /* A swap that failed left the resident model where it was: the page has not changed,
       so say nothing and let the panel offer the recipes again. */
    await readHealth();
  }
  await finishSwap();
}

/* Everything the page asked the previous model about, asked again of the new one, in the
   order the page's own boot asks it — the LoRA names and the roles they can be given, the
   finish filters, then the capabilities, samplers, knobs and recipe defaults, which is what
   `applyModelState` ends with. */
async function reloadForNewModel() {
  await loadLoras();
  applyLoraPlaceholders();
  await loadKnobs('postprocess', ['', 'edit_']);
  await applyModelState();
}

async function finishSwap() {
  swappingJob = null;
  swappingTo = null;
  watchedJob = null;
  cancelSent = false;
  setSwapping(false);
  clearProgress(MODEL_PROGRESS);
  modelsSeen = null;   /* which recipes the store holds just changed */
  if (!$('model_modal').classList.contains('hidden')) openPanel();
}

/* ------------------------------------------------ noticing a swap started elsewhere */

async function adoptSwap() {
  if (swappingJob) return;
  const data = await fetchJSON('/jobs');
  const live = ((data || {}).jobs || [])
    .filter(one => one.kind === 'model'
      && (one.status === 'queued' || one.status === 'running'))
    .pop();
  if (!live) return;
  swappingJob = live.id;
  swappingTo = (live.resolved || {}).action === 'load' ? (live.resolved || {}).name : null;
  setSwapping(true);
  showSwapProgress(live.progress || { stage: 'queued' });
  watch(live.id);
}

async function checkHealth() {
  if (document.hidden) return;   /* a hidden tab asks again the moment it is visible */
  const health = await fetchJSON('/health');
  if (!health) return;
  const state = health.model_state || 'empty';
  const busy = BUSY_STATES.includes(state);
  paintChip(state, health.recipe);
  if (busy && !swappingJob) adoptSwap();
  const wasBusy = BUSY_STATES.includes(lastState);
  if (!busy && wasBusy && !swappingJob) {
    /* A swap this page never saw has settled. Whether it worked, the page has to ask the
       new resident about itself again. */
    await reloadForNewModel();
    modelsSeen = null;
    if (!$('model_modal').classList.contains('hidden')) openPanel();
  }
  lastState = state;
}

$('model_chip').addEventListener('click', openPanel);
$('model_close').addEventListener('click', closePanel);
$('model_backdrop').addEventListener('click', closePanel);
$('model_unload').addEventListener('click', unloadModel);
$('model_reload').addEventListener('click', () => {
  const resident = modelsSeen && modelsSeen.models.find(one => one.loaded);
  if (resident) loadModel(resident);
});
$('model_cancel').addEventListener('click', () => {
  cancelSent = true;
  cancelJob({ id: swappingJob }, $('model_cancel'));
});
document.querySelectorAll('[data-open-models]').forEach(btn =>
  btn.addEventListener('click', openPanel));
$('model_search').addEventListener('input', e => {
  modelQuery = e.target.value;
  renderPanel();
});

$('model_search').addEventListener('keydown', e => {
  /* One Escape empties the box, the next closes the panel: a filter mistyped should not
     mean opening the panel again to start over. */
  if (e.key !== 'Escape') return;
  e.stopPropagation();
  if (!modelQuery) { closePanel(); return; }
  modelQuery = '';
  e.target.value = '';
  renderPanel();
});

document.addEventListener('keydown', e => { if (e.key === 'Escape') closePanel(); });
document.addEventListener('visibilitychange', () => { if (!document.hidden) checkHealth(); });

readHealth().then(() => adoptSwap());
setInterval(checkHealth, SWAP_POLL_MS);
