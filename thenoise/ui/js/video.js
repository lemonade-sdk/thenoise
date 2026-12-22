MODE_WORDS.video = {t2v: 'text-to-video', i2v: 'image-to-video',
                    flf2v: 'first and last frame', ref2v: 'reference-to-video'};

registerRun('video', {
  submit: () => '/jobs/video',
  check: (prefix, fail) => $(prefix + 'prompt').value.trim()
    ? true : fail('enter a prompt'),
  /* A clip carries no provenance: the record writes from the request, a frame only while the slot still holds the bytes sent. */
  meta: (prefix, blob, status, body = {}) => {
    const record = Object.assign({model: status.model},
      slotNames(prefix, flowOf('video')), status.resolved || {},
      {prompt: body.prompt, negative_prompt: body.negative_prompt});
    for (const [slot, field, key] of FRAME_SLOTS) {
      const held = slotFiles(prefix, slot).find(one => one.b64 === body[field]);
      if (held) record[key] = held.dataUrl;
    }
    return record;
  },
  name: (prefix, meta) =>
    `thenoise_video_${seedName(meta, 'x')}.${(meta || {}).output_format || 'webm'}`,
  show: (prefix, url, blob, meta) => showClip(prefix, url, meta),
  select: (prefix, item) => showClip(prefix, item.url, item.meta),
});

/* What no browser will show: a file to take away, not a preview. */
const UNPLAYABLE = {mkv: 'A browser cannot play Matroska'};
const NO_PLAY = '. Take it with Download below to view or edit it.';

const clipWords = (meta) => UNPLAYABLE[(meta || {}).output_format] || '';

function showClip(prefix, url, meta) {
  showResult(prefix + 'media', prefix + 'placeholder', url);
  const words = clipWords(meta);
  sayInClip(prefix, words);
  if (words) return;
  const media = $(prefix + 'media');
  /* Autoplay can reject the unmuted play long after the click; muted is always allowed. */
  media.play().catch(() => {
    media.muted = true;
    media.play().catch(() => {});
  });
}

function sayInClip(prefix, words) {
  const media = $(prefix + 'media');
  const note = $(prefix + 'media_note');
  note.textContent = words ? words + NO_PLAY : '';
  note.classList.toggle('hidden', !words);
  /* A player with nothing it can show is not a preview: the words take its place. */
  media.style.display = words ? 'none' : 'block';
}

/* An unknown container is refused by the element itself, unless a note already explains it. */
$(FLOWS.video.prefix + 'media').addEventListener('error', () => {
  if (!$(FLOWS.video.prefix + 'media_note').textContent) {
    sayInClip(FLOWS.video.prefix, 'A browser cannot play this file');
  }
});
