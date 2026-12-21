/* Filling a pool: one button per pane.

 The click sends no variant, which is what the bare command does — the manifest's defaults,
 the one set whose size the manifest states. A fill started elsewhere is adopted, so a
 `models download` in another shell does not leave the pane idle while the bytes move.
*/

const FILL_STAGES = { queued: 'in line', downloading: 'fetching' };

/* Bytes read so far out of the total, in the sentence itself: a slash between two sizes
   is a fraction, and this line is asked for the remaining wait. */
const fillSaid = (p, step, of, stage) => `${stage} ${step} of ${of}`;

const FILL_PANES = {
  controlmaps: {
    prefix: 'cm_',
    progress: { root: 'cm_fill_progress', label: 'cm_fill_label', bar: 'cm_fill_bar',
                fmt: fmtBytes, labels: FILL_STAGES, format: fillSaid },
    reload: () => loadControlmaps(),
  },
  upscalers: {
    prefix: 'upscaler_',
    progress: { root: 'upscaler_fill_progress', label: 'upscaler_fill_label',
                bar: 'upscaler_fill_bar', labels: FILL_STAGES, fmt: fmtBytes,
                format: fillSaid },
    reload: () => loadUpscalers(),
  },
};

const fillBusy = {};   /* pool -> the job being followed */
const fillSeen = {};   /* pool -> the last listing painted */

function setFillNote(name, text, wrong) {
  const prefix = FILL_PANES[name].prefix;
  const note = $(prefix + 'fill_note');
  note.textContent = text || '';
  note.classList.toggle('fill-error', !!wrong);
}

function paintFill(name, body) {
  const pane = FILL_PANES[name];
  const prefix = pane.prefix;
  fillSeen[name] = body || {};
  const offers = fillSeen[name].fetchable || [];
  const missing = offers.filter(one => one.default && !one.present);
  const row = $(prefix + 'fill_row');
  /* Nothing to bring, nothing to show: a count with no way of raising it is a tease, and the
     entries outside the defaults are fetched by name on the server. */
  row.classList.toggle('hidden', !missing.length);
  if (!missing.length) return;

  const writable = fillSeen[name].writable !== false;
  const btn = $(prefix + 'fill');
  btn.disabled = !writable || !!fillBusy[name];
  btn.title = fillBusy[name] ? 'this fetch is already running'
    : !writable ? 'Store is read-only' : missing.map(one => one.id).join(', ');
  setFillNote(name, writable
    ? `${missing.reduce((sum, one) => sum + (one.size_gb || 0), 0).toFixed(2)} GB to fetch`
    : 'the store is read-only, so nothing can be fetched here');
}

async function fillPool(name) {
  const pane = FILL_PANES[name];
  try {
    watchFill(name, (await postJSONData('/' + name + '/download', {})).id);
  } catch (e) {
    setFillNote(name, e.message, true);
    pane.reload();
  }
}

async function watchFill(name, id) {
  const pane = FILL_PANES[name];
  fillBusy[name] = id;
  paintFill(name, fillSeen[name]);
  setProgress(pane.progress, { stage: 'queued' });
  try {
    const done = await pollJob(id, p => setProgress(pane.progress, p));
    clearProgress(pane.progress);
    if (done.status !== 'completed') {
      setFillNote(name, done.error || STAGE_WORDS[done.status] || done.status, true);
    }
  } catch (e) {
    clearProgress(pane.progress);
    setFillNote(name, e.message, true);
  } finally {
    fillBusy[name] = null;
    await pane.reload();
  }
}

async function adoptFills() {
  const jobs = await fetchJSON('/jobs');
  for (const job of ((jobs && jobs.jobs) || [])) {
    if (job.kind === 'pool' && ['queued', 'running'].includes(job.status)
        && FILL_PANES[job.model] && !fillBusy[job.model]) watchFill(job.model, job.id);
  }
}

for (const name of Object.keys(FILL_PANES)) {
  $(FILL_PANES[name].prefix + 'fill').addEventListener('click', () => fillPool(name));
}

adoptFills();
