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

/* The chips are a view over `lora_specs`, and that textarea stays the setting of record: its line
   format *is* the wire format, so a chip is one line and the row is those lines. Nothing here
   re-serialises what it did not write, which is why the request body cannot move. The textarea is
   hidden rather than removed so the field's id, its refusal rule and the info row all stay true. */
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

/* A name the pool has never heard of is marked, not refused: the pool belongs to the model that
   answered it, so a LoRA fetched after that answer — or typed from memory — is not an error. */
function loraKnown(line) {
  const name = (line.includes(':') ? line.split(':')[1] : line).trim().split(' ')[0];
  return !name || !loras.length || loras.some(one => one === name);
}

/* A LoRA is named, not counted: asking for `style` twice — or `style` then `style 0.8` — is one
   LoRA whose weight just changed, so the existing entry is replaced rather than a second chip
   appearing for the same file. The part is part of the identity, because with two experts the same
   file can genuinely be mounted twice. */
function loraKey(line) {
  const at = line.indexOf(':');
  const role = at < 0 ? '' : line.slice(0, at).trim();
  return `${role}\u0000${(at < 0 ? line : line.slice(at + 1)).trim().split(' ')[0]}`;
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

function initLoraChips(prefix) {
  const box = $(prefix + 'lora_chips');
  const input = $(prefix + 'lora_add');
  const list = $(prefix + 'lora_suggest');
  if (!box || !input || !list) return;
  const commit = (text) => {
    addLoraLine(prefix, text === undefined ? input.value : text);
    input.value = '';
    close();
  };
  const picked = () => list.querySelector('.sel');
  let selected = '';
  /* A suggestion completes the box, it does not fill the row: what was typed around the name —
     the `dit_low:` part in front, the weight behind — stays, and the chip only appears when Enter
     or a comma says so. That is why typing `dit_low:` and picking a file leaves `dit_low: style 0.8`
     in the input rather than a chip the user did not commit. */
  const take = () => {
    const one = picked();
    if (!one) return false;
    const {part, name, weight} = splitLoraInput(input.value);
    if (one.dataset.name === name) return false;   /* already exactly this: Enter means commit */
    input.value = `${part}${one.dataset.name}${weight ? ` ${weight}` : ''}`;
    close();
    return true;
  };
  function close() {
    list.classList.remove('open');
    list.innerHTML = '';
    input.setAttribute('aria-expanded', 'false');
  }
  /* Nothing is highlighted when the list opens: with a default selection, Enter on an untouched
     box silently mounted the first LoRA in the pool. Arrows start at the top, and the pointer
     marks what it is over, so a row can always be reached another way. The highlight follows the
     *name*, not the row number, so typing more letters keeps the file you were looking at. */
  function show(token) {
    const matches = (loras || []).filter(one => !token
      || one.toLowerCase().includes(token.toLowerCase())).slice(0, 8);
    const keep = selected && matches.includes(selected) ? selected : '';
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

  input.addEventListener('input', () => show(namePart(input.value)));
  input.addEventListener('focus', () => show(namePart(input.value)));
  /* Escape closes the list while the input keeps focus, and clicking a field that already has it
     fires no focus event — so the click reopens it, or the list would be gone for good. */
  input.addEventListener('click', () => show(namePart(input.value)));
  input.addEventListener('blur', () => setTimeout(close, 120));
  list.addEventListener('mouseover', (e) => {
    const item = e.target.closest('.item');
    if (!item) return;
    list.querySelectorAll('.item').forEach(one => one.classList.remove('sel'));
    item.classList.add('sel');
    selected = item.dataset.name;
  });
  /* A row is a button of its own, and the name it carries is written by the listener attached
     when that row was built — delegation kept taking the row the keyboard had marked rather than
     the row the pointer pressed. mousedown only holds the input's focus. */
  list.addEventListener('mousedown', (e) => {
    if (e.target.closest('.item')) e.preventDefault();
  });
  list.addEventListener('click', (e) => {
    const item = e.target.closest('.item');
    if (!item) return;
    const {part, weight} = splitLoraInput(input.value);
    input.value = `${part}${item.dataset.name}${weight ? ` ${weight}` : ''}`;
    selected = item.dataset.name;
    close();
    input.focus();
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      /* Only the list goes away: the chips are what the person chose, and Escape is not how one
         of them is taken back — the chip's own × is. Stopping here also keeps Escape from
         reaching the panel handlers that watch the document. */
      e.stopPropagation();
      close();
      return;
    }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!list.classList.contains('open')) show(namePart(input.value));
      e.preventDefault();
      move(e.key === 'ArrowDown' ? 1 : -1);
      return;
    }
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault();
      /* Enter takes what is highlighted when something is; otherwise it commits what was typed,
         which is how a LoRA the pool never heard of still gets in — marked, not refused. */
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

/* `name 0.8` and `dit_low: name 0.8`: the pool answers names, so only the first word of the name
   part is matched against it, and everything from the first space on is the weight the user is
   already writing. */
function namePart(text) {
  const named = text.includes(':') ? text.slice(text.indexOf(':') + 1) : text;
  return named.trim().split(' ')[0];
}

function weightTail(text) {
  const named = text.includes(':') ? text.slice(text.indexOf(':') + 1) : text;
  const rest = named.trim().split(' ').slice(1).join(' ');
  const part = text.includes(':') ? `${text.split(':')[0].trim()}: ` : '';
  return rest ? part + rest : '';
}

/* The three parts of what is being typed: which expert it is for, the name up to the first space,
   and everything after it — the weight, kept through a completion so finishing a name does not
   throw away the number written beside it. */
function splitLoraInput(text) {
  const at = text.indexOf(':');
  const part = at < 0 ? '' : `${text.slice(0, at).trim()}: `;
  const rest = (at < 0 ? text : text.slice(at + 1)).trim();
  const words = rest.split(' ');
  return {part, name: words[0] === '' ? '' : words[0], weight: words.slice(1).join(' ')};
}
