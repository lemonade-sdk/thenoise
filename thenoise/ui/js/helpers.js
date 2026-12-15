
const $ = id => document.getElementById(id);

const PATIENCE = 10000;

function initToggle({ key, btnId, initial, current, apply, next }) {
  apply(initial());
  const btn = $(btnId);
  if (btn) btn.addEventListener('click', () => {
    const value = next(current());
    localStorage.setItem(key, value);
    apply(value);
  });
}

const THEME_UI = {
  light: { icon: '\u2600', label: 'Light' },
  dark: { icon: '\u263E', label: 'Dark' },
};

function applyTheme(theme) {
  const light = theme === 'light';
  document.body.classList.toggle('light', light);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute('content', getComputedStyle(document.body).getPropertyValue('--bg').trim());
  const ui = THEME_UI[theme];
  const icon = $('theme_icon');
  if (icon) icon.textContent = ui.icon;
  const label = $('theme_label');
  if (label) label.textContent = ui.label;
}

initToggle({
  key: 'thenoise-theme', btnId: 'theme_toggle',
  initial: () => localStorage.getItem('thenoise-theme') ||
    (window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'),
  current: () => document.body.classList.contains('light') ? 'light' : 'dark',
  apply: applyTheme, next: v => v === 'light' ? 'dark' : 'light',
});

const SIDEBAR_UI = {
  left: { icon: '\u21E5' },
  right: { icon: '\u21E4' },
};

function applySidebar(side) {
  const right = side === 'right';
  document.body.classList.toggle('sidebar-right', right);
  const label = $('sidebar_label');
  if (label) label.textContent = right ? 'Right' : 'Left';
  const icon = $('sidebar_icon');
  if (icon) icon.textContent = right ? SIDEBAR_UI.right.icon : SIDEBAR_UI.left.icon;
}

initToggle({
  key: 'thenoise-sidebar', btnId: 'sidebar_toggle',
  initial: () => localStorage.getItem('thenoise-sidebar') === 'right' ? 'right' : 'left',
  current: () => document.body.classList.contains('sidebar-right') ? 'right' : 'left',
  apply: applySidebar, next: v => v === 'right' ? 'left' : 'right',
});

const knobSets = {};

function registerKnobs(name, url) {
  knobSets[name] = { options: [], prefixes: [], url };
}
function hintSpan(text) {
  const span = document.createElement('span');
  span.className = 'hint';
  span.textContent = ' (' + text + ')';
  return span;
}

function checkControl(prefix, option) {
  const label = document.createElement('label');
  label.className = 'check';
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.id = prefix + option.name;
  input.checked = option.default === true;
  input.addEventListener('change', refreshKnobNotes);
  label.append(input, document.createTextNode(' ' + option.label));
  if (option.hint) label.append(hintSpan(option.hint));
  return label;
}

function rangeControl(prefix, option) {
  const id = prefix + option.name;
  const box = document.createElement('div');
  box.className = 'range';

  const head = document.createElement('div');
  head.className = 'range-head';
  const label = document.createElement('label');
  label.className = 'label';
  label.htmlFor = id;
  label.textContent = option.label;
  const val = document.createElement('span');
  val.className = 'val';
  val.id = id + '_val';
  head.append(label, val);

  const input = document.createElement('input');
  input.type = 'range';
  input.id = id;
  const bounds = ['min', 'max'].map(key => option['ui_' + key] ?? option[key]);
  const step = option.ui_step ?? option.step;
  if (bounds.includes(undefined) || step === undefined) {
    for (const [key, attr] of [['min', 'min'], ['max', 'max'], ['step', 'step']]) {
      if (option['ui_' + key] !== undefined) input[attr] = option['ui_' + key];
      else if (option[key] !== undefined) input[attr] = option[key];
    }
    input.value = option.default;
  } else {
    const { unit, decimals } = ticks(step);
    input.dataset.unit = unit;
    input.dataset.decimals = decimals;
    input.min = Math.round(bounds[0] * unit);
    input.max = Math.round(bounds[1] * unit);
    input.step = 1;
    input.value = Math.round(option.default * unit);
  }
  input.addEventListener('input', () => {
    showRangeValue(prefix, option.name);
    refreshKnobNotes();
  });

  box.append(head, input);
  return box;
}

function buildKnobs(name, prefix) {
  const box = $(prefix + name + '_controls');
  if (!box) return;
  box.innerHTML = '';
  for (const option of knobSets[name].options) {
    box.append(option.type === 'boolean'
      ? checkControl(prefix, option) : rangeControl(prefix, option));
  }
  tuck(box, !knobSets[name].options.length);
}

function knobNote(name, prefix) {
  const active = [];
  for (const option of knobSets[name].options) {
    const input = $(prefix + option.name);
    if (!input) continue;
    if (option.type === 'boolean') {
      if (input.checked !== option.default) active.push(option.label);
      continue;
    }
    const value = knobValue(input);
    if (Number.isFinite(value) && value !== option.default) {
      active.push(option.label + ' ' + value.toFixed(knobUnit(input).decimals));
    }
  }
  return active.join(' · ');
}

function refreshKnobNotes() {
  for (const [name, set] of Object.entries(knobSets)) {
    for (const prefix of set.prefixes) {
      const note = $(prefix + name + '_note');
      if (note) note.textContent = knobNote(name, prefix);
    }
  }
}

function ticks(step) {
  const decimals = Math.min(6, (String(step).split('.')[1] || '').length);
  return { unit: 10 ** decimals, decimals };
}

function knobUnit(input) {
  return { unit: Number(input.dataset.unit || 1), decimals: Number(input.dataset.decimals || 2) };
}

function knobValue(input) {
  return input.valueAsNumber / knobUnit(input).unit;
}

function showRangeValue(prefix, name) {
  const input = $(prefix + name);
  const val = $(prefix + name + '_val');
  if (val && input) val.textContent = knobValue(input).toFixed(knobUnit(input).decimals);
}

function collectKnobs(name, prefix) {
  const body = {};
  for (const option of knobSets[name].options) {
    const input = $(prefix + option.name);
    if (!input) continue;
    body[option.name] = option.type === 'boolean' ? input.checked : knobValue(input);
  }
  return body;
}

function restoreKnobs(name, prefix, meta) {
  for (const option of knobSets[name].options) {
    const input = $(prefix + option.name);
    const value = meta[option.name];
    if (!input || value == null) continue;
    if (option.type === 'boolean') input.checked = !!value;
    else {
      input.value = Math.round(value * knobUnit(input).unit);
      showRangeValue(prefix, option.name);
    }
  }
  refreshKnobNotes();
}

function knobInfoRows(name, meta) {
  const rows = [];
  for (const option of knobSets[name].options) {
    if (!(option.name in meta) || meta[option.name] === option.default) continue;
    rows.push([option.label, meta[option.name], '']);
  }
  return rows;
}

async function loadKnobs(name, prefixes) {
  const data = await fetchJSON(knobSets[name].url);
  knobSets[name].options = (data && data.options) || [];
  knobSets[name].prefixes = prefixes;
  for (const prefix of prefixes) buildKnobs(name, prefix);
  refreshKnobNotes();
  refreshForm();
}

let loras = [];
let loraRoles = [];

const LORA_PLACEHOLDER = 'one per line, e.g. style:0.8\ndit_low: style:0.8 (low expert)';

async function loadLoras() {
  const data = await fetchJSON('/lora');
  loras = data ? (data.loras || []).sort() : [];
  loraRoles = data ? (data.roles || []) : [];
}

/* Whether a LoRA line may also name the component it belongs to is a fact about the loaded
   model, so it is said again after a swap. */
function applyLoraPlaceholders() {
  for (const prefix of Object.keys(PANES)) {
    const el = $(prefix + 'lora_specs');
    if (el) el.placeholder = loraRoles.length > 1 ? LORA_PLACEHOLDER
      : FIELDS.lora_specs.placeholder;
  }
}

const lorasLoaded = loadLoras();

function parseLora(value) {
  const lines = value.trim() ? value.split('\n').map(l => l.trim()).filter(Boolean) : [];
  if (!lines.length) return null;
  if (loraRoles.length <= 1) return lines;
  const byRole = {};
  for (const line of lines) {
    const named = line.match(/^([a-z_]+):\s*(.+)$/);
    const role = named && loraRoles.includes(named[1]) ? named[1] : null;
    (byRole[role || 'dit'] = byRole[role || 'dit'] || []).push(role ? named[2] : line);
  }
  const roles = Object.keys(byRole);
  return roles.length === 1 && roles[0] === 'dit' ? byRole.dit : byRole;
}

function formatLora(specs) {
  if (Array.isArray(specs)) return specs.join(', ');
  if (specs && typeof specs === 'object') {
    return Object.entries(specs)
      .map(([role, list]) => list.join(', ') + (role === 'dit' ? '' : `  [${role}]`))
      .join('\n');
  }
  return String(specs);
}

function initLora(prefix) {
  const specs = () => $(prefix + 'lora_specs');
  const ac = () => $(prefix + 'lora_ac');

  lorasLoaded.then(applyLoraPlaceholders);

  function openAc() { ac().classList.add('open'); }
  function closeAc() { ac().classList.remove('open'); ac().innerHTML = ''; }

  function tokenAtCursor(ta) {
    const s = ta.selectionStart;
    const before = ta.value.slice(0, s);
    const nl = before.lastIndexOf('\n');
    const lineStart = nl === -1 ? 0 : nl + 1;
    const sp = before.lastIndexOf(' ');
    const tokenStart = sp > lineStart ? sp + 1 : lineStart;
    return { token: ta.value.slice(tokenStart, s).trim(), tokenStart };
  }

  function insertLora(name, tokenStart) {
    const s = specs().selectionStart;
    specs().value = specs().value.slice(0, tokenStart) + name + specs().value.slice(s);
    const pos = tokenStart + name.length;
    specs().setSelectionRange(pos, pos);
    specs().focus();
  }

  function renderAc(items, tokenStart) {
    ac().innerHTML = '';
    if (!items.length) {
      const d = document.createElement('div');
      d.className = 'empty';
      d.textContent = 'No matching LoRAs';
      ac().appendChild(d);
      openAc();
      return;
    }
    items.forEach(name => {
      const d = document.createElement('div');
      d.className = 'item';
      d.dataset.name = name;
      d.dataset.tokenStart = tokenStart;
      d.textContent = name;
      ac().appendChild(d);
    });
    openAc();
  }

  specs().addEventListener('input', () => {
    const { token, tokenStart } = tokenAtCursor(specs());
    if (token.length < 2) { closeAc(); return; }
    const q = token.toLowerCase();
    renderAc(loras.filter(n => n.toLowerCase().includes(q)), tokenStart);
  });

  ac().addEventListener('mousedown', e => {
    const item = e.target.closest('.item');
    if (!item) return;
    e.preventDefault();
    insertLora(item.dataset.name, parseInt(item.dataset.tokenStart, 10));
    closeAc();
  });

  specs().addEventListener('keydown', e => {
    if (!ac().classList.contains('open')) return;
    if (e.key === 'Escape') { closeAc(); return; }
    const items = ac().querySelectorAll('.item');
    if (!items.length) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      let idx = -1;
      items.forEach((it, i) => { if (it.classList.contains('sel')) idx = i; });
      idx = e.key === 'ArrowDown'
        ? (idx + 1) % items.length
        : (idx === -1 ? items.length - 1 : (idx - 1 + items.length) % items.length);
      items.forEach((it, i) => it.classList.toggle('sel', i === idx));
    } else if (e.key === 'Enter' || e.key === 'Tab') {
      const sel = ac().querySelector('.item.sel');
      if (sel) {
        e.preventDefault();
        insertLora(sel.dataset.name, parseInt(sel.dataset.tokenStart, 10));
        closeAc();
      }
    }
  });
}

function collapsibles(pref) {
  return Array.from(document.querySelectorAll(`details.collapse[data-pref="${pref}"]`));
}

function initCollapses() {
  const prefKeys = new Set(
    Array.from(document.querySelectorAll('details.collapse[data-pref]'))
      .map(box => box.dataset.pref)
  );
  for (const pref of prefKeys) {
    const boxes = collapsibles(pref);
    const open = localStorage.getItem(pref) === '1';
    for (const box of boxes) {
      box.open = open;
      box.addEventListener('toggle', () => {
        localStorage.setItem(pref, box.open ? '1' : '0');
        for (const other of collapsibles(pref)) {
          if (other !== box) other.open = box.open;
        }
      });
    }
  }
}

initCollapses();

function bindRange(sliderId, valId, digits = 2) {
  $(sliderId).addEventListener('input', e =>
    $(valId).textContent = parseFloat(e.target.value).toFixed(digits));
}

function clampSlider(slider, max) {
  slider.max = max;
  if (parseFloat(slider.value) > max) slider.value = max;
}

function renderRes(resEl, w, h, factor) {
  resEl.textContent = (w && h)
    ? ` ${Math.round(w * factor)} \u00d7 ${Math.round(h * factor)} px`
    : '';
}

function setTimer(elId, textId, state, text) {
  $(elId).className = 'timer ' + state;
  $(textId).textContent = text;
}

function readPngText(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const texts = {};
  if (dv.getUint32(0) !== 0x89504e47) return texts;
  let off = 8;
  while (off + 8 <= bytes.byteLength) {
    const len = dv.getUint32(off);
    const type = String.fromCharCode(
      dv.getUint8(off + 4), dv.getUint8(off + 5),
      dv.getUint8(off + 6), dv.getUint8(off + 7)
    );
    const start = off + 8;
    if (type === 'tEXt') {
      const chunk = bytes.subarray(start, start + len);
      let sep = -1;
      for (let i = 0; i < chunk.length; i++) if (chunk[i] === 0) { sep = i; break; }
      if (sep >= 0) {
        const keyword = decodeLatin1(chunk.subarray(0, sep));
        const value = decodeLatin1(chunk.subarray(sep + 1));
        texts[keyword] = value;
      }
    }
    off = start + len + 4;
  }
  return texts;
}

function decodeLatin1(bytes) {
  let s = '';
  for (const b of bytes) s += String.fromCharCode(b);
  return s;
}

async function decodeMeta(blob, keyword) {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const texts = readPngText(bytes);
  Object.assign(texts, readXmpChunks(bytes));
  let meta = null;
  try { meta = texts[keyword] ? JSON.parse(texts[keyword]) : null; }
  catch { meta = null; }
  return meta;
}

/* Our XMP packet, wherever the container hides it: the element is scanned for
   directly, so webp and avif need no container parser. The JSON is written
   ASCII-safe, so a latin-1 view of the bytes carries it whole. */
function readXmpChunks(bytes) {
  const s = decodeLatin1(bytes);
  const start = s.indexOf('<tn:chunks');
  if (start < 0) return {};
  const open = s.indexOf('>', start);
  const end = s.indexOf('</tn:chunks>', open);
  if (open < 0 || end < 0) return {};
  const body = s.slice(open + 1, end)
    .replaceAll('&lt;', '<').replaceAll('&gt;', '>')
    .replaceAll('&amp;', '&');
  try {
    const chunks = JSON.parse(body);
    return chunks && typeof chunks === 'object' ? chunks : {};
  } catch { return {}; }
}

/* The extension the container's media type promises. */
function blobExt(blob) {
  return (blob.type || '').split('/')[1] || 'png';
}

function addRow(grid, label, value, cls) {
  const dt = document.createElement('dt'); dt.textContent = label;
  const dd = document.createElement('dd'); if (cls) dd.className = cls;
  if (Array.isArray(value)) dd.textContent = value.join(', ') || '—';
  else dd.textContent = value ?? '—';
  grid.append(dt, dd);
}

function renderInfoRows(rows) {
  const grid = $('info_modal_grid');
  grid.innerHTML = '';
  for (const [label, value, cls] of rows) addRow(grid, label, value, cls);
}

function formatUpscale(upscale) {
  /* The record of passes a generation_data chunk carries, as one line. */
  if (upscale == null) return 'none';
  if (!Array.isArray(upscale.passes)) return upscale ? 'yes' : 'none';
  if (!upscale.passes.length) return 'none';
  const passes = upscale.passes.map(p => `${p.name} ${p.scale}x`).join(', ');
  const [w, h] = upscale.delivered || [];
  return w ? `${passes} -> ${w}x${h}` : passes;
}

function renderInfo(meta, names) {
  if (!meta || typeof meta !== 'object') {
    const grid = $('info_modal_grid');
    grid.innerHTML = '';
    const dd = document.createElement('dd');
    dd.className = 'none';
    dd.textContent = 'No metadata found in this image.';
    grid.appendChild(dd);
    return;
  }
  const rows = [];
  if (meta.model) rows.push(['Model', meta.model, '']);
  rows.push(...fieldRows(meta, names || PANES['']));
  rows.push(...knobInfoRows('postprocess', meta));
  renderInfoRows(rows);
}

function makeHistory({ containerId, rootId, alt, onSelect, video: isVideo = false }) {
  const items = [];
  function select(i) {
    const item = items[i];
    if (!item) return;
    onSelect(item);
    $(containerId).querySelectorAll('.hist-item')
      .forEach((el, idx) => el.classList.toggle('current', idx === i));
  }
  function add(url, meta, thumb) {
    items.unshift({ url, meta, thumb, time: Date.now() });
    if (items.length > 10) {
      const removed = items.pop();
      if (removed.url) URL.revokeObjectURL(removed.url);
    }
    render();
  }
  function render() {
    const container = $(containerId);
    container.innerHTML = '';
    items.forEach((item, i) => {
      const div = document.createElement('div');
      div.className = 'hist-item' + (i === 0 ? ' current' : '');
      const el = document.createElement(isVideo ? 'video' : 'img');
      el.className = 'thumb-img';
      if (isVideo) {
        el.muted = true;
        el.playsInline = true;
        el.preload = 'metadata';
      } else {
        el.alt = alt + ' ' + (i + 1);
      }
      el.src = item.thumb || item.url;
      div.appendChild(el);
      const seed = document.createElement('span');
      seed.className = 'hist-seed';
      seed.textContent = item.meta && item.meta.seed != null ? item.meta.seed : '';
      div.appendChild(seed);
      div.addEventListener('click', () => select(i));
      container.appendChild(div);
    });
    $(rootId).classList.toggle('hidden', items.length === 0);
  }
  return { items, add };
}

function download(url, filename) {
  if (!url) return;
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

function setStageActions(dlBtn, infoBtn, enabled) {
  dlBtn.disabled = !enabled;
  infoBtn.disabled = !enabled;
}

function showResult(imgId, placeholderId, url) {
  $(imgId).src = url;
  $(imgId).style.display = 'block';
  $(placeholderId).style.display = 'none';
}

function hideResult(imgId, placeholderId) {
  $(imgId).style.display = 'none';
  $(placeholderId).style.display = 'block';
}

function mediaKind(file) {
  if (file.type.startsWith('image/')) return 'picture';
  if (file.type.startsWith('video/')) return 'video';
  if (file.type.startsWith('audio/')) return 'audio';
  return 'unknown';
}

function readMediaFile(file) {
  return new Promise(done => {
    if (!file) { done(null); return; }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = reader.result;
      const media = { b64: dataUrl.split(',')[1], dataUrl: null, kind: mediaKind(file) };
      if (media.kind !== 'picture') { done(media); return; }
      const img = new Image();
      img.onload = () => done({
        ...media, dataUrl,
        dims: { w: img.naturalWidth, h: img.naturalHeight },
      });
      img.onerror = () => done(null);
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  });
}

function readImageFile(file) {
  return readMediaFile(file).then(media =>
    (media && media.dataUrl) ? media : null);
}

function showInputPreview(dataUrl, file, ids) {
  $(ids.singleImg).src = dataUrl;
  $(ids.single).classList.remove('hidden');
  $(ids.result).classList.add('hidden');
  $(ids.placeholder).style.display = 'none';
  $(ids.dzName).textContent = file.name;
  $(ids.dzName).style.display = 'block';
  $(ids.dzHint).style.display = 'none';
}

function addThumb(box, { src, alt, title, cls, label, onRemove }) {
  const div = document.createElement('div');
  div.className = 'ref-thumb' + (cls ? ' ' + cls : '');
  div.title = title;
  if (src) {
    const img = document.createElement('img');
    img.className = 'thumb-img';
    img.src = src;
    img.alt = alt;
    div.appendChild(img);
  } else {
    const tag = document.createElement('div');
    tag.className = 'thumb-file';
    tag.textContent = label || '';
    div.appendChild(tag);
  }
  const rm = document.createElement('button');
  rm.className = 'ref-remove';
  rm.textContent = '\u00d7';
  rm.title = 'Remove';
  rm.addEventListener('click', onRemove);
  div.appendChild(rm);
  box.appendChild(div);
  return div;
}

function showOutputPreview(singleId, resultId, placeholderId, resultImgId, url) {
  $(singleId).classList.add('hidden');
  $(resultId).classList.remove('hidden');
  $(placeholderId).style.display = 'none';
  $(resultImgId).src = url;
}

function seedName(meta, fallback) {
  return meta && meta.seed != null ? meta.seed : fallback;
}

/* Fill a menu the server answers. A menu drawn with a blank first choice — the field asking
   for nothing — keeps it, so a filled menu can still ask for nothing. */
function fillSelect(sel, names, label) {
  const blank = Array.from(sel.options).find(one => one.value === '');
  sel.innerHTML = '';
  if (blank) sel.appendChild(blank);
  for (const name of names) {
    if (name === '') continue;
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = label ? label(name) : name;
    sel.appendChild(opt);
  }
}

async function fetchJSON(url) {
  try {
    const res = await fetchOrGone(url, undefined, PATIENCE);
    if (res.ok) return await res.json();
  } catch (e) { }
  return null;
}

async function errorMessage(res) {
  const text = await res.text().catch(() => '');
  if (!text) return res.statusText || `HTTP ${res.status}`;
  let refused;
  try {
    refused = JSON.parse(text);
  } catch (e) {
    return text;
  }
  const detail = refused.error || refused.detail;
  if (typeof detail === 'string' && detail) return detail;
  /* A schema refusal reports a list of places and complaints, and a list of objects is what
     the timer line would otherwise say. `loc` names which half of the exchange the field
     came from first, which is nothing the user sent; the rest is the path they got wrong. */
  if (Array.isArray(detail)) {
    return detail.map((one) => {
      const where = (one.loc || []).filter(part => part !== 'body').join('.');
      const said = one.msg || one.type || JSON.stringify(one);
      return where ? `${where}: ${said}` : said;
    }).join('; ');
  }
  return detail ? JSON.stringify(detail) : text;
}

async function fetchOrGone(url, init, patience = 0) {
  const ctl = patience ? new AbortController() : null;
  const deadline = ctl && setTimeout(() => ctl.abort(), patience);
  try {
    return await fetch(url, { ...init, signal: ctl ? ctl.signal : undefined });
  } catch (e) {
    throw new Error('the server is not answering — is it still running?', { cause: e });
  } finally {
    if (deadline) clearTimeout(deadline);
  }
}

async function serverGone() {
  try {
    await fetchOrGone('/health', undefined, PATIENCE);
    return false;
  } catch (e) {
    return true;
  }
}

async function postJSON(url, body) {
  const res = await fetchOrGone(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await errorMessage(res));
  return await res.blob();
}

async function postJSONData(url, body) {
  const res = await fetchOrGone(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }, PATIENCE);
  if (!res.ok) throw new Error(await errorMessage(res));
  return await res.json();
}

const JOB_POLL_MS = 500;
const JOB_POLL_RETRIES = 5;

const STAGE_WORDS = {
  queued: 'in line', loading: 'starting', conditioning: 'understanding the request',
  sampling: 'working', cutting: 'cutting the surface', decoding: 'finishing the pixels',
  encoding: 'writing the frames', upscaling: 'upscaling', postprocessing: 'polishing',
  finish: 'tidying up', completed: 'done', canceled: 'canceled', failed: 'failed',
};

const sleep = (ms) => new Promise(done => setTimeout(done, ms));

async function waitVisible() {
  while (document.hidden) {
    await new Promise(done =>
      document.addEventListener('visibilitychange', done, { once: true }));
  }
}

async function fetchJob(id) {
  const res = await fetchOrGone('/jobs/' + id, undefined, PATIENCE);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(await errorMessage(res));
  return await res.json();
}

async function pollJob(id, onProgress) {
  let misses = 0;
  for (;;) {
    await waitVisible();
    await sleep(JOB_POLL_MS);
    let status;
    try {
      status = await fetchJob(id);
    } catch (e) {
      if (await serverGone()) throw e;
      if (++misses >= JOB_POLL_RETRIES) throw e;
      continue;
    }
    if (status === null) throw new Error('the server no longer knows this job');
    misses = 0;
    onProgress(status.progress || {});
    if (status.status !== 'queued' && status.status !== 'running') return status;
  }
}

/* `fmt` says what the counts are: a model swap counts bytes, a sampler counts steps. */
function setProgress(els, p) {
  $(els.root).classList.remove('hidden');
  const stage = (els.labels || {})[p.stage] || STAGE_WORDS[p.stage] || p.stage || 'waiting';
  const bar = $(els.bar);
  if (p.of > 0) {
    const [step, of] = els.fmt ? [els.fmt(p.step), els.fmt(p.of)] : [p.step, p.of];
    $(els.label).textContent = `${stage} ${step}/${of}`;
    bar.classList.remove('indeterminate');
    bar.style.width = (100 * p.step / p.of).toFixed(1) + '%';
  } else {
    $(els.label).textContent = stage;
    bar.classList.add('indeterminate');
  }
}

function clearProgress(els) {
  $(els.root).classList.add('hidden');
  $(els.bar).classList.remove('indeterminate');
  $(els.bar).style.width = '0';
}

async function withBusy({ btn, overlay, timerEl, timerTextEl }, work) {
  const set = (state, text) => setTimer(timerEl, timerTextEl, state, text);
  btn.disabled = true;
  overlay.classList.remove('hidden');
  const start = Date.now();
  const elapsed = () => ((Date.now() - start) / 1000).toFixed(1) + 's';
  set('running', '0.0s');
  const clock = setInterval(() => set('running', elapsed()), 100);
  try {
    const end = await work(elapsed);
    set(end.state, end.text);
  } catch (e) {
    set('error', 'error: ' + e.message);
  } finally {
    clearInterval(clock);
    overlay.classList.add('hidden');
    btn.disabled = false;
  }
}

async function runQueuedJob({ job, submit, body, btn, cancelBtn, overlay,
                              timerEl, timerTextEl, progress, onArtifact }) {
  try {
    await withBusy({ btn, overlay, timerEl, timerTextEl }, async (elapsed) => {
      job.id = (await postJSONData(submit, body)).id;
      cancelBtn.disabled = false;
      setProgress(progress, { stage: 'queued' });
      const status = await pollJob(job.id, (p) => setProgress(progress, p));
      if (status.status === 'canceled') return { state: 'error', text: STAGE_WORDS.canceled };
      if (status.status !== 'completed') {
        throw new Error(status.error || STAGE_WORDS[status.status] || status.status);
      }
      const res = await fetchOrGone('/jobs/' + job.id + '/content', undefined, PATIENCE);
      if (!res.ok) throw new Error('downloading the result failed: ' + await errorMessage(res));
      await onArtifact(await res.blob(), status);
      return { state: 'done', text: elapsed() };
    });
  } finally {
    job.id = null;
    cancelBtn.disabled = true;
    clearProgress(progress);
  }
}

async function cancelJob(job, btn) {
  if (!job.id) return;
  btn.disabled = true;
  try {
    await postJSONData('/jobs/' + job.id + '/cancel');
  } catch (e) { }
}

async function runWithBusy({ btn, overlay, timerEl, timerTextEl, request, onSuccess }) {
  await withBusy({ btn, overlay, timerEl, timerTextEl }, async (elapsed) => {
    await onSuccess(await request());
    return { state: 'done', text: elapsed() };
  });
}

function collectSettings(prefix, extra) {
  const body = {
    ...fieldValues(prefix, PANES[prefix]),
    ...collectKnobs('postprocess', prefix),
  };
  Object.assign(body, extra);
  return body;
}

function parseTriState(value) {
  if (value === '' || value == null) return null;
  return value === 'true';
}

function announceSize(el) {
  el.dispatchEvent(new Event('input', { bubbles: true }));
}

function bindSwap(swapId, wId, hId) {
  $(swapId).addEventListener('click', () => {
    const w = $(wId), h = $(hId);
    const tmp = w.value; w.value = h.value; h.value = tmp;
    announceSize(w);
  });
}

/* ---------- the size pair's calculator ---------- */

const MEGAPIXEL = 1024 * 1024;
const RES_GRID = 16;
const CHIP_NEAR = 0.02;

function ratioOf(shown) {
  const [wide, tall] = shown.split(':').map(Number);
  return wide / tall;
}

function wideRatio(ratio) {
  return ratio < 1 ? 1 / ratio : ratio;
}

function asAsked(ratio, was) {
  return was < 1 ? 1 / ratio : ratio;
}

function onGrid(pixels) {
  return Math.max(RES_GRID, Math.round(pixels / RES_GRID) * RES_GRID);
}

function pixelsFor(ratio, stop, kind) {
  if (kind === 'side') {
    const long = onGrid(stop * wideRatio(ratio));
    return ratio < 1 ? { w: stop, h: long } : { w: long, h: stop };
  }
  const tall = onGrid(Math.sqrt(stop * MEGAPIXEL / ratio));
  return { w: onGrid(tall * ratio), h: tall };
}

function initResCalc(row) {
  const calc = row.querySelector('.res-calc');
  const [wide, tall] = calc.dataset.sizes.split(',').map(one => $(one));
  const kind = calc.dataset.kind;
  const readout = calc.querySelector('.res-out');
  const chips = Array.from(calc.querySelectorAll('.res-chip'));
  let asked = { ratio: ratioOf(calc.dataset.aspect), stop: Number(calc.dataset.start) };

  function near(one) {
    const shape = wideRatio(asked.ratio);
    return one.dataset.ratio
      ? Math.abs(ratioOf(one.dataset.ratio) - shape) < shape * CHIP_NEAR
      : Math.abs(Number(one.dataset.stop) - asked.stop) < asked.stop * CHIP_NEAR;
  }

  function currentPair() {
    const w = parseInt(wide.value, 10);
    const h = parseInt(tall.value, 10);
    return w > 0 && h > 0 ? { w, h } : pixelsFor(asked.ratio, asked.stop, kind);
  }

  function show() {
    const pair = currentPair();
    readout.textContent = `${pair.w} × ${pair.h} · `
      + (pair.w * pair.h / MEGAPIXEL).toFixed(2) + ' MP';
    for (const one of chips) one.classList.toggle('on', near(one));
  }

  function write() {
    const pair = pixelsFor(asked.ratio, asked.stop, kind);
    wide.value = pair.w;
    tall.value = pair.h;
    announceSize(wide);
    show();
  }

  function open() {
    const w = parseInt(wide.value, 10);
    const h = parseInt(tall.value, 10);
    if (w > 0 && h > 0) {
      asked = { ratio: w / h,
                stop: kind === 'side' ? Math.min(w, h) : w * h / MEGAPIXEL };
    }
    show();
    calc.classList.add('open');
  }

  row.addEventListener('focusout', e => {
    if (!row.contains(e.relatedTarget)) calc.classList.remove('open');
  });
  row.addEventListener('keydown', e => {
    if (e.key === 'Escape') e.target.blur();
  });
  for (const one of [wide, tall]) one.addEventListener('focusin', open);
  for (const one of chips) {
    one.addEventListener('mousedown', e => e.preventDefault());
    one.addEventListener('click', () => {
      asked = one.dataset.ratio
        ? { ratio: asAsked(ratioOf(one.dataset.ratio), asked.ratio), stop: asked.stop }
        : { ratio: asked.ratio, stop: Number(one.dataset.stop) };
      write();
    });
  }
}

document.querySelectorAll('.swap-row').forEach(initResCalc);

function bindDropzone(dzId, inputId, onFile) {
  const dz = $(dzId);
  const input = $(inputId);
  dz.addEventListener('click', () => input.click());
  input.addEventListener('change', e => onFile(e.target.files));
  dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('over'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('over'));
  dz.addEventListener('drop', e => {
    e.preventDefault(); dz.classList.remove('over');
    onFile(e.dataTransfer.files);
  });
}

function openInfo(title, render) {
  render();
  $('info_modal_title').textContent = title;
  $('info_modal').classList.remove('hidden');
}
function closeInfo() {
  $('info_modal').classList.add('hidden');
}
