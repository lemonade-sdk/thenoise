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
