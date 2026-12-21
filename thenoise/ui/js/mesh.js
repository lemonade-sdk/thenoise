let meshShown = 0;

MODE_WORDS.mesh = {i2d: 'image-to-shape', mv2d: 'views-to-shape', t2d: 'text-to-shape'};

registerKnobs('finish', '/postprocess');
loadKnobs('finish', ['mesh_']);

registerRun('mesh', {
  submit: () => '/jobs/mesh',
  check: (prefix, fail) => slotFilled(prefix, 'views') || MODEL_CAPS.mesh?.t2d
    ? true
    : fail('a shape needs an image'),
  /* A record names the pictures it was made from; the bytes of a shape are enough to show
     it again, so history holds no File. */
  meta: (prefix, blob, status) => Object.assign({model: status.model}, status.resolved || {}, {
    picture: slotFiles(prefix, 'views').map(one => one.name).join(', '),
  }),
  name: (prefix, meta) =>
    `thenoise_mesh_${seedName(meta, 'x')}.${(meta || {}).output_format || 'glb'}`,
  show: (prefix, url, blob, meta) => drawShape(prefix, blob, meta),
  hide: (prefix) => clearShape(prefix),
  /* A shape is shown, not restored: the form keeps what it holds. */
  select: async (prefix, item) => {
    try {
      const answer = await fetch(item.url);
      if (!answer.ok) throw new Error('the browser has let it go');
      clearShape(prefix);
      await drawShape(prefix, await answer.blob(), item.meta);
    } catch (error) {
      setTimer(prefix + 'timer', prefix + 'timer_text', 'error',
        'error: cannot show that shape again: ' + error.message);
    }
  },
});

function clearShape(prefix) {
  meshShown += 1;
  clearMesh();
  $(prefix + 'wire').disabled = true;
  $(prefix + 'out').style.display = 'none';
  $(prefix + 'placeholder').style.display = '';
}

async function drawShape(prefix, blob, meta) {
  meshShown += 1;
  const shown = meshShown;
  $(prefix + 'placeholder').style.display = 'none';
  $(prefix + 'out').style.display = 'flex';
  $(prefix + 'out_name').textContent = MEDIUM_RUN.mesh.name(prefix, meta);
  const note = $(prefix + 'out_note');
  if (!meshViewerReady()) {
    note.textContent = 'this browser cannot show 3D — download it to look at the shape';
    return null;
  }
  note.textContent = 'putting it on screen\u2026';
  try {
    const shape = await showMeshBlob(blob, (meta || {}).output_format);
    if (shown !== meshShown) return null;
    $(prefix + 'wire').disabled = false;
    note.textContent = `${shape.triangles.toLocaleString()} triangles, `
      + `${shape.vertices.toLocaleString()} vertices \u2014 drag to turn, wheel to zoom`;
    return meshSnapshot();
  } catch (error) {
    if (shown === meshShown) note.textContent = 'could not open it: ' + error.message;
    return null;
  }
}
