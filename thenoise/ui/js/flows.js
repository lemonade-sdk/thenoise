const FLOWS = {
  image: {
    medium: 'image', prefix: '', stage: 'image', run: 'Generate',
    progressLabels: { conditioning: 'reading the prompt', sampling: 'drawing',
                      decoding: 'finishing the image' },
    tabs: [
      { id: 'main', label: 'Main', slots: ['refs'],
        groups: ['prompt', 'lora', 'canvas', 'output'] },
      { id: 'sampling', label: 'Sampling',
        groups: ['render', 'sampler', 'reference'] },
      { id: 'post', label: 'Post-processing', knobs: ['postprocess'] },
      { id: 'optimizations', label: 'Optimizations', groups: ['optimizations'] },
    ],
  },
  video: {
    medium: 'video', prefix: 'video_', stage: 'video', run: 'Generate video',
    thumbVideo: true,
    progressLabels: { conditioning: 'reading the prompt', sampling: 'rendering',
                      upscaling: 'growing the canvas', decoding: 'building the frames',
                      encoding: 'writing the video' },
    tabs: [
      { id: 'main', label: 'Main', slots: ['first', 'last', 'guides'],
        groups: ['prompt', 'lora', 'canvas', 'length', 'output'] },
      { id: 'sampling', label: 'Sampling',
        groups: ['render', 'sampler', 'frames', 'reference'] },
      { id: 'optimizations', label: 'Optimizations', groups: ['optimizations'] },
    ],
  },
  mesh: {
    medium: 'mesh', prefix: 'mesh_', stage: 'mesh', run: 'Generate shape',
    progressLabels: { conditioning: 'reading the image', sampling: 'shaping',
                      cutting: 'cutting the surface' },
    tabs: [
      { id: 'main', label: 'Main', slots: ['views'],
        groups: ['prompt', 'lora', 'shape', 'output'] },
      { id: 'sampling', label: 'Sampling',
        groups: ['render', 'sampler'] },
      { id: 'cutting', label: 'Cutting', groups: ['surface'] },
      { id: 'post', label: 'Post-processing', knobs: ['finish'] },
      { id: 'optimizations', label: 'Optimizations', groups: ['optimizations'] },
    ],
  },
};

const MEDIUM_OF = {};
const KNOB_TAB = {};
for (const flow of Object.values(FLOWS)) {
  MEDIUM_OF[flow.prefix] = flow.medium;
  flow.slots = flow.tabs.flatMap(one => one.slots || []);
  flow.knobs = flow.tabs.flatMap(one => one.knobs || []);
  for (const tab of flow.tabs) {
    for (const knob of tab.knobs || []) KNOB_TAB[flow.prefix + knob] = tab.id;
  }
}

const flowOf = (medium) => FLOWS[medium];
const flowOfPrefix = (prefix) => FLOWS[MEDIUM_OF[prefix]];
const mediumOf = (prefix) => MEDIUM_OF[prefix];

/* Only the artwork differs per medium. The mesh viewer binds its canvas by a fixed name. */
const STAGE_VIEW = {
  image: (p) => `<img id="${p}media" alt="">`,
  video: (p) => `<video id="${p}media" controls playsinline></video>
  <p class="media-note hidden" id="${p}media_note"></p>`,
  mesh: (p) => `<div class="stage-file stage-mesh" id="${p}out">
  <canvas id="mesh_view" class="mesh-view" tabindex="0" aria-label="The shape. Drag or use
    the arrow keys to turn it, plus and minus to zoom, zero to frame it again."></canvas>
  <div class="stage-file-name" id="${p}out_name"></div>
  <div class="stage-file-note" id="${p}out_note"></div>
</div>`,
};

const STAGE_ASK = {
  image: 'Enter a prompt and press Generate',
  video: 'Enter a prompt and press Generate video',
  mesh: 'Drop an image and press Generate shape',
};

/* What the finished picture offers. A shape is looked at by turning, not by zooming to 1:1,
   so only the flat media ask for their real size. */
const STAGE_ACTIONS = {
  image: [['info', 'Settings'], ['full', 'Full screen'], ['ref', 'Edit', 'hide'],
          ['upscale', 'Upscale', 'hide'], ['download', 'Download', 'word']],
  /* No full screen for a clip: the viewer is an <img>, and a shape is turned rather than
   zoomed, so the action belongs to the picture flow alone. */
  video: [['info', 'Settings'], ['upscale', 'Upscale', 'hide'],
          ['download', 'Download', 'word']],
  mesh: [['wire', 'Wireframe', 'word'], ['info', 'Settings'],
         ['download', 'Download', 'word']],
};

function hasStageAction(prefix, action) {
  return STAGE_ACTIONS[mediumOf(prefix)].some(([id]) => id === action);
}

function actionHtml(prefix, [id, title, word]) {
  return `<button class="ctrl stage-action${word ? ' wide' : ''}${
    id === 'download' ? ' dl' : ''}${id === 'ref' ? ' needs-i2i' : ''}${
    word === 'hide' ? ' hidden' : ''}"
    id="${prefix}${id}"${word === 'hide' ? ' data-wait="result"' : ''} disabled
    title="${title}" aria-label="${title}">${
    icon(id === 'upscale' ? 'image-up' : id === 'wire' ? 'shapes'
      : id === 'ref' ? 'image-plus' : id === 'full' ? 'maximize' : id)}${
    word ? title : ''}</button>`;
}

/* One card, one ask, two things that may be done to the picture on the stage. Each half is ticked
   or left alone, and the single button posts what is ticked:

   - the **model half** re-runs this request with the cleaning asked for. The latent pass belongs
     to the loaded model and is offered only while `capabilities.upscale` says it can run one now.
   - the **pixel half** runs a net over the picture being shown. It needs no model, so the picture
     flow always offers it.

   Ticked alone, the pixel half takes the shown bytes to `/upscale`, where a factor between 1 and
   the net's own scale is honoured. Ticked with the model half, the ask is one job whose pass list
   ends in the net at its native scale — that route takes no factor, so the rail says so and goes
   dead. Which half exists follows `pixelOffered`/`latentOffered` in app.js, mirrored in CSS. */
function refineHtml(p) {
  return `<div class="refine hidden" id="${p}refine" role="group" aria-label="Upscale this result">
    <div class="refine-head">
      <span class="label">Upscale this picture</span>
      <button class="refine-close ctrl" id="${p}refine_hide" type="button" data-icon="x"
        title="Close" aria-label="Close"></button>
    </div>
    <div class="refine-half" id="${p}refine_latent">
      <span class="label refine-name">Refiner</span>
      <label class="check"><span>Refine the picture</span>
        <input type="checkbox" id="${p}refine_on"></label>
      <div class="refine-pair">
        <div class="field">
          <label class="label" for="${p}refine_steps">Refine steps</label>
          <input type="number" id="${p}refine_steps" min="0" max="20" step="1" placeholder="own">
        </div>
        <div class="field">
          <label class="label" for="${p}refine_denoise">Refine denoise</label>
          <input type="number" id="${p}refine_denoise" min="0" max="1" step="0.05"
            placeholder="own">
        </div>
      </div>
    </div>
    <div class="refine-half" id="${p}refine_pixel">
      <span class="label refine-name">Upscaler</span>
      <label class="check"><span>Upscale the picture</span>
        <input type="checkbox" id="${p}pixel_on"></label>
      <div class="field">
        <label class="label" for="${p}pixel_upscaler">Upscaler model</label>
        <select id="${p}pixel_upscaler"></select>
      </div>
      <div class="field" id="${p}refine_scale_field">
        <label class="label" for="${p}refine_scale_range">Scale</label>
        <div class="slide">
          <span class="slide-track">
            <input type="range" class="slide-range" id="${p}refine_scale_range"
              min="1" max="4" step="0.25" value="2">
            <span class="slide-marks"><span id="${p}refine_scale_min">1</span><span
              id="${p}refine_scale_max">4</span></span>
          </span>
        </div>
        <div class="final-res" id="${p}refine_res"></div>
      </div>
    </div>
    <div class="hint hidden" id="${p}refine_pool">No nets in the upscaler pool — fetch them with
      <span class="kbd">thenoise models download upscalers</span>.</div>
    <button class="btn" id="${p}refine_run" disabled>Upscale</button>
  </div>`;
}

function stageHtml(flow) {
  const p = flow.prefix;
  return `<main class="main">
  <div class="stage" id="${p}stage">
    <div class="art">
      <div class="placeholder" id="${p}placeholder">${STAGE_ASK[flow.stage]}</div>
      ${pad(STAGE_VIEW[flow.stage](p), '      ')}
      <div class="actions">
${STAGE_ACTIONS[flow.stage].map(one => pad(actionHtml(p, one), '        ')).join('\n')}
      </div>
    </div>
    <div class="filmstrip hidden" id="${p}history" aria-label="This session">
      <button class="hist-reset" id="${p}history_reset" type="button"
        title="settings back to what this model asks for">
        ${icon('plus')}<span>Reset to default</span>
      </button>
      <div class="filmstrip-items" id="${p}history_items"></div>
    </div>
${hasStageAction(p, 'upscale') ? pad(refineHtml(p), '    ') : ''}
  </div>
  <div class="job-progress hidden" id="${p}progress">
    <div class="job-line">
      <span class="job-progress-label" id="${p}progress_label"></span>
      <button class="ctrl stage-action cancel" id="${p}cancel" disabled
        title="Stop this job" aria-label="Stop this job">${icon('x')}Cancel</button>
    </div>
    <div class="job-track"><div class="job-bar" id="${p}progress_bar"></div></div>
  </div>
  <div class="timer" id="${p}timer"><span class="dot"></span>
    <span id="${p}timer_text">idle</span></div>
</main>`;
}

function tabStripHtml(flow) {
  return `<div class="pane-tabs" id="${flow.prefix}tabs" role="tablist">
${flow.tabs.map((one, i) => `    <button class="pane-tab${i ? '' : ' active'}" role="tab"
      id="${flow.prefix}tab_${one.id}" data-tab="${one.id}"
      aria-selected="${i ? 'false' : 'true'}">${one.label}</button>`
).join('\n')}
  </div>`;
}

/* Where a clip starts and where it ends is one decision asked twice, so the two slots share a row
   rather than pushing everything below the fold. */
function slotRows(prefix, ids) {
  const rows = [];
  for (let i = 0; i < ids.length; i += 1) {
    if (ids[i] === 'first' && ids[i + 1] === 'last') {
      rows.push(`<div class="slot-pair">
  ${pad(slotHtml(prefix, 'first'), '  ')}
  ${pad(slotHtml(prefix, 'last'), '  ')}
</div>`);
      i += 1;
    } else {
      rows.push(slotHtml(prefix, ids[i]));
    }
  }
  return rows.map(one => pad(one, '  '));
}

function tabPanelHtml(prefix, tab) {
  const names = tabFields(prefix, tab);
  const listed = tab.groups || [];
  const slots = slotRows(prefix, tab.slots || []);
  const groups = listed.concat([null]).map((one) => {
    const asked = (name) => one === null ? !listed.includes(FIELDS[name].group)
                                         : FIELDS[name].group === one;
    const body = fieldsHtml(prefix, names, asked);
    if (!body) return null;
    /* The groups order the tab and are not otherwise seen: a heading over fields that name
       themselves repeats what was just read, so what a group leaves behind is its fields. */
    return pad(body, '  ');
  }).filter(Boolean);
  const knobs = (tab.knobs || []).map(one =>
    `  <div class="group" id="${prefix}${one}_controls"></div>`);
  const blocks = slots.concat(groups, knobs);
  return `<div class="tab-panel${tab.id === 'main' ? '' : ' hidden'}"
  id="${prefix}panel_${tab.id}" role="tabpanel">
${blocks.join('\n')}
</div>`;
}

function flowHtml(flow) {
  const p = flow.prefix;
  return `<section class="flow hidden" id="flow-${flow.medium}">
  <aside class="sidebar" data-pane="${p}">
${pad(tabStripHtml(flow), '    ')}
${flow.tabs.map(one => pad(tabPanelHtml(p, one), '    ')).join('\n')}
    <button class="btn" id="${p}run">${flow.run}</button>
  </aside>
${pad(stageHtml(flow), '  ')}
</section>`;
}

/* A tab's groups order its fields but do not gate them: a field `PANES` counts and the markup
   never drew would be looked up, found missing, and taken for a model that does not ask. */
function tabFields(prefix, tab) {
  const mine = PANES[prefix].filter((name) => tabOf(name, prefix) === tab.id);
  const ordered = (tab.groups || [])
    .flatMap((group) => mine.filter((name) => FIELDS[name].group === group));
  return [...ordered, ...mine.filter((name) => !ordered.includes(name))];
}

/* Built at boot, before anything binds to what it makes — the script order in index.html. */
function mountFlows() {
  $('flows').innerHTML = Object.values(FLOWS).map(flowHtml).join('\n');
  for (const id of Object.keys(FOLDS)) {
    $(`${id}_fold_bar`).addEventListener('click', () => setFold(id, folded(id)));
  }
  for (const flow of Object.values(FLOWS)) {
    const p = flow.prefix;
    initSlots(p, flow);
    if (PANES[p].includes('width')) bindSwap(p + 'swap', p + 'width', p + 'height');
    document.querySelectorAll(`#flow-${flow.medium} .swap-row`).forEach(initResCalc);
    for (const tab of flow.tabs) {
      $(`${p}tab_${tab.id}`).addEventListener('click', () => openTab(p, tab.id));
    }
  }
  initSlotPaste();
}

/* The only writer of panel visibility, so the strip and the panels cannot disagree. */
function openTab(prefix, id) {
  for (const one of flowOfPrefix(prefix).tabs) {
    const on = one.id === id;
    const tab = $(`${prefix}tab_${one.id}`);
    tab.classList.toggle('active', on);
    tab.setAttribute('aria-selected', on ? 'true' : 'false');
    $(`${prefix}panel_${one.id}`).classList.toggle('hidden', !on);
  }
}

/* A tab whose every field the model refused leaves the strip, and Main takes its place. */
function refreshTabs(prefix) {
  const tabs = flowOfPrefix(prefix).tabs;
  const usable = (id) => shown($(`${prefix}panel_${id}`));
  const open = tabs.find((one) => $(`${prefix}tab_${one.id}`).classList.contains('active'));
  const wanted = open && usable(open.id) ? open.id
    : (tabs.find((one) => usable(one.id)) || tabs[0]).id;
  for (const one of tabs) tuck($(`${prefix}tab_${one.id}`), !usable(one.id));
  openTab(prefix, wanted);
}

let shownFlow = 'image';

function showFlow(medium) {
  shownFlow = medium;
  markRailSoon();
  for (const one of Object.values(FLOWS)) {
    $('flow-' + one.medium).classList.toggle('hidden', one.medium !== medium);
  }
}
