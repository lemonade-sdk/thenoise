const MODEL_STAGES = {
  queued: 'in line', downloading: 'fetching',
  loading: 'reading weights', unloading: 'putting the model down',
  completed: 'done', canceled: 'canceled', failed: 'failed',
};

/* Fetching checkpoints is the one part of a swap that can be stopped: the read of the weights
   has no checkpoint to stop at, so a control offered there would answer a press with silence. */
const STOPPABLE = ['downloading'];

const BUSY_STATES = ['downloading', 'loading', 'unloading'];

const RUN_BUTTONS = Object.values(FLOWS).map(one => one.prefix + 'run');

const MODEL_CHIP_WORDS = { downloading: 'fetching', loading: 'loading',
  unloading: 'unloading' };

const SWAP_POLL_MS = 3000;   /* how long a swap started elsewhere takes to show up */

let modelsSeen = null;    
let swappingJob = null;   
let watchedJob = null;    
let swappingTo = null;    
let cancelSent = false;  
let lastState = null;
let modelQuery = '';
const modelMediums = new Set();

function fmtBytes(n) {
  if (!(n > 0)) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const step = Math.min(Math.floor(Math.log(n) / Math.log(1024)), units.length - 1);
  const value = n / Math.pow(1024, step);
  return `${value >= 10 || step === 0 ? Math.round(value) : value.toFixed(1)} ${units[step]}`;
}

/* The root is the line and its bar, not the whole block: a swap that stopped short keeps
   the block open for its reason while the progress itself goes silent. */
const MODEL_PROGRESS = { root: 'model_progress', label: 'model_progress_label',
  bar: 'model_bar', labels: MODEL_STAGES, fmt: fmtBytes,
  /* One line says what the swap is doing to which weights: the bytes belong there while
     they move, and `which weights` is the question asked while watching — the name the job
     carries, or, while a model is being put down, the one that is still resident. */
  format: (p, step, of, stage) => {
    const subject = swappingTo || residentName();
    const name = subject ? ` ${shortRecipe(subject)}` : '';
    return of ? `${stage}${name} \u00b7 ${step} of ${of}` : `${stage}${name}`;
  } };

/* Why a swap is not running — stopped, or refused — is the only thing worth its line once
   it has stopped; red is reserved for the answer nobody chose. */
function swapNote(kind, text) {
  const note = $('model_timer_text');
  note.textContent = text;
  note.classList.toggle('hidden', !text);
  note.classList.toggle('swap-error', kind === 'error');
}

/* A swap that stopped short keeps its block on screen: the reason is the only thing the person
   needs from it, and the block is where the reason is said. */
function keepSwapVisible() {
  $('model_swap').classList.remove('hidden');
  clearProgress(MODEL_PROGRESS);
}

function residentName() {
  const shown = $('model_resident_name').textContent;
  return shown === 'no model loaded' ? '' : shown;
}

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
  const words = modelQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const here = index.models.filter(one => (!modelMediums.size || modelMediums.has(one.medium))
    && (!words.length || words.every(word => modelWords(one).includes(word))));
  return here.sort((a, b) => Number(b.downloaded) - Number(a.downloaded)
    || a.name.localeCompare(b.name));
}

function renderMediumTags(index) {
  const counts = {};
  for (const one of (index ? index.models : [])) {
    counts[one.medium] = (counts[one.medium] || 0) + 1;
  }
  for (const btn of document.querySelectorAll('#model_tags .medium-tag')) {
    const medium = btn.dataset.medium;
    btn.classList.toggle('on', modelMediums.has(medium));
    btn.setAttribute('aria-pressed', String(modelMediums.has(medium)));
    btn.querySelector('.medium-count').textContent = counts[medium] || 0;
  }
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
  /* The row is the load control, so it says so: play for a model that is not running, the
     reload glyph for the one that is, since clicking it rebuilds it from its own checkpoints. */
  const go = document.createElement('span');
  go.className = 'model-row-go';
  go.innerHTML = icon(entry.loaded ? 'refresh-cw' : 'play');
  side.append(size, here, go);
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
  /* What it is for, what it weighs, which kind it is. The engine's own name said nothing
     anybody acts on; the name it answers to is the line above, so it is not said twice. */
  const sub = [];
  if (loaded) {
    const does = ((resident || {}).labels || []).filter(one => one !== health.medium);
    sub.push(does.length ? does.join(' + ') : 'generate', health.medium);
    if (resident && resident.size_gb) sub.push(`${resident.size_gb} GB`);
    const kind = (health.recipe || '').split('.')[0];
    if (kind && kind !== health.recipe) sub.push(kind);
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
  renderMediumTags(modelsSeen);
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

function chooseModel(medium) {
  modelMediums.clear();
  if (medium) modelMediums.add(medium);
  openPanel();
}

/* ---------------------------------------------------------------------- swaps */

function setSwapping(on) {
  document.body.classList.toggle('swapping', on);
  $('model_swap').classList.toggle('hidden', !on);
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
  swapNote('', '');
  let accepted;
  try {
    accepted = await postJSONData(url, body);
  } catch (e) {
    swappingTo = null;
    swapNote('error', 'error: ' + e.message);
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
  const stoppable = !cancelSent && STOPPABLE.includes(p.stage);
  $('model_cancel').disabled = !swappingJob || !stoppable;
  $('model_cancel').title = 'stop the swap';
}

async function watch(id) {
  if (watchedJob === id) return;
  watchedJob = id;
  try {
    await swapSettled(await pollJob(id, showSwapProgress));
  } catch (e) {
    swapNote('error', 'error: ' + e.message);
    await finishSwap();
  }
}

async function swapSettled(record) {
  if (record.status === 'completed') {
    rememberLoad(swappingTo);
    swapNote('', record.resolved && record.resolved.action === 'unload'
      ? 'nothing loaded' : STAGE_WORDS.completed);
    await reloadForNewModel();
    /* The panel was open to choose a model; the choice is made, so it steps aside and gives the
       screen back. A swap that failed or was stopped leaves it open to try again. */
    closePanel();
  } else if (record.status === 'canceled') {
    swapNote('', STAGE_WORDS.canceled);
    keepSwapVisible();
    await readHealth();
  } else {
    swapNote('error',
      'error: ' + (record.error || STAGE_WORDS[record.status] || record.status));
    keepSwapVisible();
    /* A swap that failed left the resident model where it was: the page has not changed,
       so say nothing and let the panel offer the recipes again. */
    await readHealth();
  }
  await finishSwap();
}

async function reloadForNewModel() {
  await loadLoras();
  applyLoraPlaceholder();

  for (const [name, set] of Object.entries(knobSets)) {
    if (set.url === '/postprocess') await loadKnobs(name, set.prefixes);
  }
  await applyModelState();
}

async function finishSwap() {
  swappingJob = null;
  swappingTo = null;
  watchedJob = null;
  cancelSent = false;
  setSwapping(false);
  clearProgress(MODEL_PROGRESS);
  refreshIndex();   /* which recipes the store holds just changed */
  if (!$('model_modal').classList.contains('hidden')) openPanel();
}

/* ---------------------------------------------------- the landing's last loads */

/* What this browser has loaded, newest first. The page keeps no memory of visits on the
   server, so the line lives in the browser and gains a name when a load finishes; four is
   what the strip shows, so four is what is kept. */
const RECENT_KEY = 'thenoise-recent';
const RECENT_MAX = 4;

const recentKept = () => (localStorage.getItem(RECENT_KEY) || '')
  .split(',').filter(Boolean);

function rememberLoad(name) {
  if (!name) return;   /* an unload loaded nothing to remember */
  localStorage.setItem(RECENT_KEY,
    [name, ...recentKept().filter(one => one !== name)].slice(0, RECENT_MAX).join(','));
}

/* The recipe's own name says what the recipe is, so the strip prints it plainly and sets
   what that name spells — the variant, then the quantization — after it, dimmer. A name
   that spells neither answers Base and BF16, which is what such a recipe is. */
const QUANTS = ['INT8', 'FP8', 'FP16', 'BF16'];

function modelMark(name) {
  const parts = name.split('-');
  const marked = parts.filter(one => one === 'Turbo' || QUANTS.includes(one.toUpperCase()));
  const quant = marked.find(one => QUANTS.includes(one.toUpperCase()));
  return { words: parts.filter(one => !marked.includes(one)).join(' '),
           type: [marked.includes('Turbo') ? 'Turbo' : 'Base', quant || 'BF16'].join(' ') };
}

/* A model that left the store keeps its place in the line, dimmed and inert: the strip
   says what was loaded here, and a name the chooser no longer knows has nothing to load. */
function paintRecent() {
  const line = $('start_recent_line');
  if (!line) return;
  const held = new Map((modelsSeen ? modelsSeen.models : []).map(one => [one.full_name, one]));
  line.replaceChildren(...recentKept().map((one) => {
    const entry = held.get(one);
    const mark = modelMark((entry ? entry.name : one).replace(/^(user|builtin|extra)\./, ''));
    const press = document.createElement('button');
    press.type = 'button';
    press.className = 'recent-name' + (entry ? '' : ' gone');
    press.innerHTML = `<span>${mark.words}</span><span class="recent-type">${mark.type}</span>`;
    if (entry) {
      press.title = 'load ' + entry.full_name;
      press.addEventListener('click', () => loadModel(entry));
    } else {
      press.disabled = true;
      press.title = one + ' is not in the store anymore';
    }
    return press;
  }));
  $('start_recent').classList.toggle('hidden', !line.children.length);
}

/* The line wants the index before anyone opens the chooser; an open chooser then paints
   without asking again. */
function refreshIndex() {
  modelsSeen = null;
  return fetchJSON('/models').then((data) => {
    modelsSeen = data;
    paintRecent();
  });
}

refreshIndex();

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
    refreshIndex();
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
  swapNote('', 'stopping');
  cancelJob({ id: swappingJob }, $('model_cancel'));
});
document.querySelectorAll('[data-open-models]').forEach(btn =>
  btn.addEventListener('click', () => chooseModel('')));
for (const btn of document.querySelectorAll('#model_tags .medium-tag')) {
  btn.addEventListener('click', () => {
    const medium = btn.dataset.medium;
    if (modelMediums.has(medium)) modelMediums.delete(medium);
    else modelMediums.add(medium);
    renderPanel();
  });
}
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
