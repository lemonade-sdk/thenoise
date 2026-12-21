const DEFAULT_LORA_ROLE = 'dit';
const LORA_LINE = /^([A-Za-z_][A-Za-z0-9_]*):(.*)$/;
const JUST_A_NUMBER = /^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$/;

/* With no roles loaded, the one a bare list means is the only reading that cannot be wrong. */
function loraRoleNames(roles) {
  return roles && roles.length ? roles : [DEFAULT_LORA_ROLE];
}

function splitLoraLine(line, roles) {
  /* A spec is never a bare number, so `dit:0.8` is a LoRA called dit at 0.8. */
  const named = line.match(LORA_LINE);
  if (!named) return [null, line];
  const spec = named[2].trim();
  if (!spec || JUST_A_NUMBER.test(spec)) return [null, line];
  const role = named[1];
  return loraRoleNames(roles).includes(role) ? [role, spec] : [null, line];
}

function loraRefusals(value, roles) {
  if (!roles || !roles.length) return [];
  const missing = [];
  for (const line of value.split('\n')) {
    const named = line.trim().match(LORA_LINE);
    if (!named) continue;
    const spec = named[2].trim();
    if (!spec || JUST_A_NUMBER.test(spec) || roles.includes(named[1])) continue;
    if (!missing.includes(named[1])) missing.push(named[1]);
  }
  return missing.map((one) => `LoRA part '${one}' is not in this model, which takes ${
    roles.join(', ')}`);
}

function parseLora(value, roles) {
  const lines = value.trim() ? value.split('\n').map(one => one.trim()).filter(Boolean) : [];
  if (!lines.length) return null;
  const byRole = {};
  for (const line of lines) {
    const [role, spec] = splitLoraLine(line, roles);
    const key = role || DEFAULT_LORA_ROLE;
    (byRole[key] = byRole[key] || []).push(spec);
  }
  /* Specs for the one role alone go out as a bare list */
  const named = Object.keys(byRole);
  return named.length === 1 && named[0] === DEFAULT_LORA_ROLE
    ? byRole[DEFAULT_LORA_ROLE] : byRole;
}

function formatLoraInput(specs, roles) {
  const listing = Array.isArray(specs)
    ? [[DEFAULT_LORA_ROLE, specs]] : Object.entries(specs || {});
  const choosing = loraRoleNames(roles).length > 1;
  const lines = [];
  for (const [role, named] of listing) {
    for (const one of named || []) {
      lines.push(choosing || role !== DEFAULT_LORA_ROLE ? `${role}: ${one}` : one);
    }
  }
  return lines.join('\n');
}

function formatLora(specs) {
  if (Array.isArray(specs)) return specs.join(', ');
  if (specs && typeof specs === 'object') {
    return Object.entries(specs)
      .map(([role, list]) => (list || []).join(', ')
        + (role === DEFAULT_LORA_ROLE ? '' : `  [${role}]`))
      .join('\n');
  }
  return String(specs);
}

/* The chips are a view over `lora_specs`, whose line format *is* the wire format: a chip is one
   line, nothing re-serialised. The textarea hides rather than leaves: its id, refusal and info row. */
function loraLines(prefix) {
  const el = $(prefix + 'lora_specs');
  return el ? el.value.split('\n').map(one => one.trim()).filter(Boolean) : [];
}

function writeLoraLines(prefix, lines) {
  const el = $(prefix + 'lora_specs');
  if (!el) return;
  el.value = lines.join('\n');
  el.dispatchEvent(new Event('input', { bubbles: true }));
  renderLoraChips(prefix);
}

function renderLoraChips(prefix) {
  const box = $(prefix + 'lora_chips');
  if (!box) return;
  box.innerHTML = loraLines(prefix).map((one, at) => `<span class="lora-chip${
    loraKnown(one) ? '' : ' warn'}" data-at="${at}" title="${one}">${one}
    <button class="lora-chip-x" type="button" aria-label="remove ${one}">&times;</button></span>`)
    .join('');
}

/* A name the pool has never heard of is marked, not refused: the pool belongs to the model
   that answered it, and a LoRA fetched afterwards is not an error. */
function loraKnown(line) {
  const name = splitLoraInput(line).name;
  return !name || !loras.length || loras.some(one => one === name);
}

/* Asking for a LoRA twice is one LoRA whose weight changed, so the entry is replaced; the
   part is part of the identity, because with two experts a file can be mounted twice. */
function loraKey(line) {
  const {role, name} = splitLoraInput(line);
  return `${role}\u0000${name}`;
}

function addLoraLine(prefix, text) {
  const line = text.trim().replace(/\s+/g, ' ');
  if (!line) return;
  const lines = loraLines(prefix);
  const at = lines.findIndex(one => loraKey(one) === loraKey(line));
  if (at < 0) lines.push(line);
  else lines[at] = line;
  writeLoraLines(prefix, lines);
}

/* A name still sitting in the add box is a name meant: `run.body` puts it through the same
   door Enter does before anything is collected. */
function commitPendingLora(prefix) {
  const input = $(prefix + 'lora_add');
  if (!input || !input.value.trim()) return;
  addLoraLine(prefix, input.value);
  input.value = '';
  const list = $(prefix + 'lora_suggest');
  if (list) {
    list.classList.remove('open');
    list.innerHTML = '';
    input.setAttribute('aria-expanded', 'false');
  }
}

function initLoraChips(prefix) {
  const box = $(prefix + 'lora_chips');
  const input = $(prefix + 'lora_add');
  const list = $(prefix + 'lora_suggest');
  if (!box || !input || !list) return;
  const commit = () => {
    addLoraLine(prefix, input.value);
    input.value = '';
    close();
  };
  const picked = () => list.querySelector('.sel');
  let selected = '';
  /* A suggestion completes the box rather than filling the row: the expert typed in front
     and the weight behind survive it. `selected` follows the name, not the row number. */
  const complete = (name) => {
    const held = splitLoraInput(input.value);
    if (held.name === name) return false;   /* already exactly this: Enter means commit */
    input.value = loraTyped({...held, name});
    selected = name;
    close();
    return true;
  };
  const take = () => {
    const one = picked();
    return !!one && complete(one.dataset.name);
  };
  function close() {
    list.classList.remove('open');
    list.innerHTML = '';
    input.setAttribute('aria-expanded', 'false');
  }
  /* Nothing is highlighted when the list opens: Enter on an untouched box must not silently
     mount the first LoRA in the pool. Arrows start at the top; the pointer marks what it is over. */
  function show(token) {
    const matches = (loras || []).filter(one => !token
      || one.toLowerCase().includes(token.toLowerCase())).slice(0, 8);
    const keep = matches.includes(selected) ? selected : '';
    list.innerHTML = matches.map(one => `<button type="button" class="item${
      one === keep ? ' sel' : ''}" role="option" data-name="${
      one.replace(/"/g, '&quot;')}">${one}</button>`).join('');
    list.classList.toggle('open', !!matches.length);
    input.setAttribute('aria-expanded', matches.length ? 'true' : 'false');
  }
  const move = (step) => {
    const items = [...list.querySelectorAll('.item')];
    if (!items.length) return;
    const at = items.findIndex(one => one.classList.contains('sel'));
    items.forEach(one => one.classList.remove('sel'));
    const next = items[(at + step + items.length) % items.length];
    next.classList.add('sel');
    selected = next.dataset.name;
  };

  const asking = () => show(splitLoraInput(input.value).name);
  input.addEventListener('input', asking);
  input.addEventListener('focus', asking);
  /* Escape closes the list while the input keeps focus, and clicking a field that already has it
     fires no focus event — so the click reopens it, or the list would be gone for good. */
  input.addEventListener('click', asking);
  input.addEventListener('blur', () => setTimeout(close, 120));
  list.addEventListener('mouseover', (e) => {
    const item = e.target.closest('.item');
    if (!item) return;
    list.querySelectorAll('.item').forEach(one => one.classList.remove('sel'));
    item.classList.add('sel');
    selected = item.dataset.name;
  });
  /* mousedown holds the input's focus so the list is still there when the press is read. */
  list.addEventListener('mousedown', (e) => {
    if (e.target.closest('.item')) e.preventDefault();
  });
  list.addEventListener('click', (e) => {
    const item = e.target.closest('.item');
    if (!item) return;
    complete(item.dataset.name);
    input.focus();
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      /* Only the list goes away — the chip's own × is how a chip is taken back — and
         Escape stops here rather than reaching the panel handlers. */
      e.stopPropagation();
      close();
      return;
    }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!list.classList.contains('open')) asking();
      e.preventDefault();
      move(e.key === 'ArrowDown' ? 1 : -1);
      return;
    }
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault();
      /* Enter takes what is highlighted when something is; otherwise it commits what was
         typed, which is how an unknown LoRA still gets in — marked, not refused. */
      if (list.classList.contains('open') && take()) return;
      commit();
    } else if (e.key === 'Backspace' && !input.value) {
      const lines = loraLines(prefix);
      lines.pop();
      writeLoraLines(prefix, lines);
    }
  });
  /* The separators are what a copied list arrives with, so a paste becomes chips in one go. */
  input.addEventListener('paste', (e) => {
    const text = (e.clipboardData || window.clipboardData).getData('text');
    const parts = text.split(/[\n,]+/).map(one => one.trim()).filter(Boolean);
    if (parts.length < 2) return;
    e.preventDefault();
    parts.forEach(one => addLoraLine(prefix, one));
    input.value = '';
  });
  box.addEventListener('click', (e) => {
    const chip = e.target.closest('.lora-chip');
    if (!chip || !e.target.closest('.lora-chip-x')) return;
    const lines = loraLines(prefix);
    lines.splice(Number(chip.dataset.at), 1);
    writeLoraLines(prefix, lines);
  });
}

/* The three parts of what is being typed — `dit_low: style 0.8` — since the pool answers names
   while the expert and the weight belong on either side of it. */
function splitLoraInput(text) {
  const at = text.indexOf(':');
  const [name = '', ...rest] = (at < 0 ? text : text.slice(at + 1)).trim().split(' ');
  return {role: at < 0 ? '' : text.slice(0, at).trim(), name, weight: rest.join(' ')};
}

const loraTyped = ({role, name, weight}) => `${role ? `${role}: ` : ''}${name}${
  weight ? ` ${weight}` : ''}`;
