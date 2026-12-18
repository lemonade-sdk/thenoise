/* One dropzone per slot, and the wire fields its files become. A slot is addressed by its
   flow's prefix and its own id. */

const MEDIA = {
  refs: {field: 'image', many: true, accept: 'image/*', label: 'Edit a picture',
         note: 'the first sets the size', upTo: 4, pick: 'pictures',
         word: 'Edit', wordless: 'Generate'},
  first: {field: 'image', accept: 'image/*', label: 'Initial frame', pick: 'a frame'},
  last: {field: 'end_image', accept: 'image/*', label: 'Last frame', pick: 'a frame'},
  guides: {field: 'references', many: true, accept: 'image/*,video/*,audio/*',
           label: 'Reference picture', note: 'what the clip should look like, not a frame of it',
           upTo: 8, pick: 'references'},
  views: {field: 'image', many: true, accept: 'image/*', label: 'View of one shape',
          note: 'front, left, back, right', upTo: 4, pick: 'views of the shape'},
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

/* A slot is filled by what it holds, which is the whole of the question: a run with a picture in
   it is an edit, a run without one is not. Nothing else decides it, so nothing else can disagree
   with the request. */
function slotFilled(prefix, id) {
  return slotFiles(prefix, id).length > 0;
}

/* Whether the run about to go has anything a reference could act on: any slot that holds files
   and has not been switched away. */
function usesReference(prefix) {
  return ['refs', 'first', 'last', 'views'].some((id) => slotFilled(prefix, id));
}

function slotCeiling(prefix, id) {
  const cap = slotCap(prefix, id);
  if (!MEDIA[id].many || cap.many === false) return 1;
  return Math.min(MEDIA[id].upTo || Infinity, cap.upTo || Infinity);
}

/* A slot is a row of square tiles, always on the form: an empty one is a `+` the same size as a
   preview, and the previews join it as they arrive. A slot that takes one picture ends up with the
   picture in place of the `+`, and the row still answers a click, so changing it is one action. */
function slotHtml(prefix, id) {
  const slot = MEDIA[id];
  return `<div class="field" id="${slotId(prefix, id, 'field')}">
  <label class="label slot-label" for="${slotId(prefix, id, 'input')}">${slot.label}${
    slot.note ? ` <span class="hint">${slot.note}</span>` : ''}</label>
  <div class="dz-row" id="${slotId(prefix, id, 'drop')}">
    <input type="file" id="${slotId(prefix, id, 'input')}" accept="${slot.accept}"
      ${slot.many ? 'multiple' : ''} hidden>
    <div class="dz-tiles" id="${slotId(prefix, id, 'thumbs')}"></div>
  </div>
</div>`;
}

const slotBox = (prefix, id) => $(slotId(prefix, id, 'field'));

function renderSlot(prefix, id) {
  const slot = MEDIA[id];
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
    if (i === 0 && slot.note && files.length > 1) {
      const badge = document.createElement('span');
      badge.className = 'first-badge';
      badge.textContent = '1st';
      thumb.appendChild(badge);
    }
  });
  if (files.length < slotCeiling(prefix, id)) addTile(box, slot.pick || 'a picture');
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
    const slot = MEDIA[id];
    // A `many` slot's field is a list on the wire even for one file --
    // `references` accepts nothing else; `image` decodes a one-list the same
    // as a bare string. A single-value slot (`image`, `end_image`) is bare.
    body[slot.field] = slot.many ? files.map(one => one.b64) : files[0].b64;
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
