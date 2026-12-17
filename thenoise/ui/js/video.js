MODE_WORDS.video = {t2v: 'text-to-video', i2v: 'image-to-video',
                    flf2v: 'first and last frame', ref2v: 'reference-to-video'};

registerRun('video', {
  submit: () => '/jobs/video',
  check: (prefix, fail) => $(prefix + 'prompt').value.trim()
    ? true : fail('enter a prompt'),
  meta: (prefix, blob, status) => Object.assign({model: status.model},
    slotNames(prefix, flowOf('video')), status.resolved || {}),
  name: (prefix, meta) =>
    `thenoise_video_${seedName(meta, 'x')}.${(meta || {}).output_format || 'webm'}`,
  show: (prefix, url, blob, meta) => showClip(prefix, url, meta),
  select: (prefix, item) => {
    applySettings(prefix, item.meta);
    showClip(prefix, item.url, item.meta);
  },
});

/* What a browser will not show, said plainly. The lossless master is a file to take away and open
   elsewhere — it is not a failure of the run — and a player that stays black with no word on it
   reads as a broken generation. The download beside it works either way. */
const UNPLAYABLE = {mkv: 'A browser cannot play Matroska'};
const NO_PLAY = '. Take it with Download below to view or edit it.';

const clipWords = (meta) => UNPLAYABLE[(meta || {}).output_format] || '';

function showClip(prefix, url, meta) {
  showResult(prefix + 'media', prefix + 'placeholder', url);
  const words = clipWords(meta);
  sayInClip(prefix, words);
  if (!words) $(prefix + 'media').play().catch(() => {});
}

function sayInClip(prefix, words) {
  const media = $(prefix + 'media');
  const note = $(prefix + 'media_note');
  note.textContent = words ? words + NO_PLAY : '';
  note.classList.toggle('hidden', !words);
  /* A player with nothing it can show is not a preview: the words take its place. */
  media.style.display = words ? 'none' : 'block';
}

/* A container this list has never heard of is refused by the element itself, and says so then —
   but not over an explanation already on screen, which knows what the file is. */
$(FLOWS.video.prefix + 'media').addEventListener('error', () => {
  if (!$(FLOWS.video.prefix + 'media_note').textContent) {
    sayInClip(FLOWS.video.prefix, 'A browser cannot play this file');
  }
});
