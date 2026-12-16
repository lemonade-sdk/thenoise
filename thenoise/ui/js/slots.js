/* One dropzone per slot, and the wire fields its files become. A slot is addressed by its
   flow's prefix and its own id. */

const MEDIA = {
  refs: {field: 'image', many: true, accept: 'image/*', label: 'Edit a picture',
         note: 'the first sets the size', upTo: 4, fold: 'Editing',
         word: 'Edit', wordless: 'Generate'},
  first: {field: 'image', accept: 'image/*', label: 'Initial frame'},
  last: {field: 'end_image', accept: 'image/*', label: 'Last frame'},
  guides: {field: 'references', many: true, accept: 'image/*,video/*,audio/*',
           label: 'Reference picture', note: 'what the clip should look like, not a frame of it',
           upTo: 8},
  views: {field: 'image', many: true, accept: 'image/*', label: 'View of one shape',
          note: 'front, left, back, right', upTo: 4},
};

const KIND_WORDS = { picture: 'image', video: 'clip', audio: 'sound' };

const SLOTS = {};
const SLOT_CAPS = {};

const slotId = (prefix, id, part) => `${prefix}${id}_${part}`;
const slotCap = (prefix, id) => (SLOT_CAPS[slotId(prefix, id, '')]
  = SLOT_CAPS[slotId(prefix, id, '')] || {});

function slotFiles(prefix, id) {
  const key = slotId(prefix, id, '');
  return (SLOTS[key] = SLOTS[key] || []);
}

/* A slot *holds* what was dropped. It is filled only while its switch is on as well: off says
   this run is not an edit, and the files wait in queue for the mind to change. A slot with no
   switch is always in play. */
function slotFilled(prefix, id) {
  return slotFiles(prefix, id).length > 0
    && (!MEDIA[id].fold || !folded(`${prefix}${id}`));
}

function slotCeiling(prefix, id) {
  const cap = slotCap(prefix, id);
  if (!MEDIA[id].many || cap.many === false) return 1;
  return Math.min(MEDIA[id].upTo || Infinity, cap.upTo || Infinity);
}

function slotHtml(prefix, id) {
  const slot = MEDIA[id];
  /* A folded slot is already named by its bar, so it says it once: the dropzone borrows the
     bar's words instead of carrying a label of its own. */
  const named = slot.fold ? '' : `
  <label class="label" for="${slotId(prefix, id, 'input')}">${slot.label}${
    slot.note ? ` <span class="hint">${slot.note}</span>` : ''}</label>`;
  const box = `<div class="field" id="${slotId(prefix, id, 'field')}">${named}
  <div class="dropzone" id="${slotId(prefix, id, 'drop')}"${
    slot.fold ? ` aria-labelledby="${prefix}${id}_fold_word"` : ''}>
    <input type="file" id="${slotId(prefix, id, 'input')}" accept="${slot.accept}"
      ${slot.many ? 'multiple' : ''} hidden${
      slot.fold ? ` aria-labelledby="${prefix}${id}_fold_word"` : ''}>
    ${icon('image')}
    <div class="dz-hint" id="${slotId(prefix, id, 'hint')}">drop image(s),
      <span class="kbd">click to browse</span></div>
    <div class="dz-name" id="${slotId(prefix, id, 'name')}" style="display:none"></div>
  </div>
  <div class="ref-thumbs" id="${slotId(prefix, id, 'thumbs')}"></div>
</div>`;
  /* The bar names what the block is for and never changes its mind, so the dropzone keeps
     its own words for what to put in it. */
  return slot.fold
    ? foldHtml(`${prefix}${id}`, {closed: slot.fold, used: () => heldWords(prefix, id)}, box, true)
    : box;
}

function heldWords(prefix, id) {
  const held = slotFiles(prefix, id).length;
  if (!held) return '';
  if (held === 1) return slotFiles(prefix, id)[0].name;
  return `${held} pictures`;
}

/* The box that stands or falls with the slot: its fold when it has one. Asked by name only
   when declared, so a page does not go looking for folds that were never drawn. */
const slotBox = (prefix, id) => (MEDIA[id].fold ? $(`${prefix}${id}_fold`) : null)
  || $(slotId(prefix, id, 'field'));

function renderSlot(prefix, id) {
  const files = slotFiles(prefix, id);
  const box = $(slotId(prefix, id, 'thumbs'));
  const counted = {};
  box.innerHTML = '';
  files.forEach((item, i) => {
    const word = KIND_WORDS[item.kind] || KIND_WORDS.picture;
    counted[word] = (counted[word] || 0) + 1;
    const only = word === KIND_WORDS.picture && files.length === 1;
    const thumb = addThumb(box, {
      src: item.dataUrl, label: fileTag(item.name), alt: word + ' ' + counted[word],
      cls: i === 0 ? 'first' : '', title: only ? item.name : `${item.name} — ${word} ${counted[word]}`,
      onRemove: () => { files.splice(i, 1); renderSlot(prefix, id); slotChanged(prefix); },
    });
    if (i === 0 && MEDIA[id].note && files.length > 1) {
      const badge = document.createElement('span');
      badge.className = 'first-badge';
      badge.textContent = '1st';
      thumb.appendChild(badge);
    }
  });
  $(slotId(prefix, id, 'hint')).style.display = files.length ? 'none' : '';
  const names = files.map(one => one.name).filter(Boolean);
  const name = $(slotId(prefix, id, 'name'));
  name.textContent = names.length > 1 ? `${names.length} · ${names.join(', ')}` : names[0] || '';
  name.style.display = name.textContent ? 'block' : 'none';
  slotWords(prefix, id, files.length > 0);
}

/* A picture here changes what the run is, so the button says so before the click. */
function slotWords(prefix, id, filled) {
  const slot = MEDIA[id];
  const run = $(`${prefix}run`);
  if (slot.word && run) run.textContent = filled ? slot.word : slot.wordless;
}

async function addSlotFiles(prefix, id, files) {
  const slot = MEDIA[id];
  const held = slotFiles(prefix, id);
  let refused = false;
  for (const file of files) {
    const media = await readMediaFile(file);
    if (!media) continue;
    const entry = { b64: media.b64, dataUrl: media.dataUrl, kind: media.kind,
                    name: file.name, file };
    if (!slot.many) held.length = 0;
    else if (held.length >= slotCeiling(prefix, id)) { refused = true; break; }
    held.push(entry);
  }
  $(slotId(prefix, id, 'input')).value = '';
  renderSlot(prefix, id);
  /* Whatever arrived is now what the run is about, so the box it came into opens. */
  if (slot.fold && held.length) openFold(`${prefix}${id}`);
  if (refused) slotFail(prefix, `${slot.label.toLowerCase()} takes ${
    slotCeiling(prefix, id)} at most`);
  if (held.length) slotChanged(prefix);
}

function slotClear(prefix, id) {
  slotFiles(prefix, id).length = 0;
  renderSlot(prefix, id);
  slotChanged(prefix);
}

/* A held file handed back as a File, for a flow that shows its pictures again. */
async function slotAdopt(prefix, id, files) {
  slotFiles(prefix, id).length = 0;
  await addSlotFiles(prefix, id, [...files]);
}

/* What the slots add to the body: a lone picture goes out as one whatever the slot would
   take, because that is how the wire names the single case. */
function slotBody(prefix, flow) {
  const body = {};
  for (const id of flow.slots) {
    if (!slotFilled(prefix, id)) continue;
    const files = slotFiles(prefix, id);
    const field = MEDIA[id].field;
    body[field] = files.length === 1 ? files[0].b64 : files.map(one => one.b64);
  }
  return body;
}

function slotNames(prefix, flow) {
  const named = {};
  for (const id of flow.slots) {
    const files = slotFiles(prefix, id);
    if (slotFilled(prefix, id)) named[MEDIA[id].field] = files.map(one => one.name);
  }
  return named;
}

function slotShown(prefix, id) {
  return !slotBox(prefix, id).classList.contains('hidden');
}

/* What the model can serve: a slot the loaded model has no use for is taken away. */
function showSlot(prefix, id, shown, cap = {}) {
  slotBox(prefix, id).classList.toggle('hidden', !shown);
  Object.assign(slotCap(prefix, id), cap);
  $(slotId(prefix, id, 'input')).multiple = !!MEDIA[id].many && cap.many !== false;
  if (!shown) slotClear(prefix, id);
  slotWords(prefix, id, shown && slotFilled(prefix, id));
}

/* The flow's own answer to a slot changing: what it was showing is no longer what is asked. */
const SLOT_CHANGES = {};

function onSlotChange(prefix, done) {
  SLOT_CHANGES[prefix] = done;
}

function slotChanged(prefix) {
  if (SLOT_CHANGES[prefix]) SLOT_CHANGES[prefix]();
}

function slotFail(prefix, message) {
  const flow = flowOfPrefix(prefix);
  paneFail(flow.prefix + 'timer', flow.prefix + 'timer_text')(message);
}

function initSlots(prefix, flow) {
  for (const id of flow.slots) {
    bindDropzone(slotId(prefix, id, 'drop'), slotId(prefix, id, 'input'),
                 files => addSlotFiles(prefix, id, files));
    /* The switch decides what the run is, so moving it says so twice: the button's word, and
       the flow, whose panels were drawn for what the slot held a moment ago. */
    if (MEDIA[id].fold && FOLDS[`${prefix}${id}`]) {
      FOLDS[`${prefix}${id}`].changed = () => {
        slotWords(prefix, id, slotFilled(prefix, id));
        slotChanged(prefix);
      };
    }
    renderSlot(prefix, id);
  }
}

/* Pasting belongs to whichever flow is on screen, and to its first slot that is on show. */
function initSlotPaste() {
  document.addEventListener('paste', async e => {
    const flow = flowOf(shownFlow);
    if (!flow) return;
    const images = [...(e.clipboardData?.items || [])]
      .filter(item => item.kind === 'file' && item.type.startsWith('image/'))
      .map(item => item.getAsFile()).filter(Boolean);
    const id = images.length && flow.slots.find(one => slotShown(flow.prefix, one));
    if (!id) return;
    e.preventDefault();
    await addSlotFiles(flow.prefix, id, images);
  });
}

function fileTag(name) {
  const ext = (name || '').split('.').pop() || '';
  return ext ? ext.slice(0, 4).toUpperCase() : 'FILE';
}
