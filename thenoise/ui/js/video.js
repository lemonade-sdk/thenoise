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
  show: (prefix, url) => {
    showResult(prefix + 'media', prefix + 'placeholder', url);
    $(prefix + 'media').play().catch(() => {});
  },
  select: (prefix, item) => {
    showResult(prefix + 'media', prefix + 'placeholder', item.url);
    applySettings(prefix, item.meta);
    $(prefix + 'media').play().catch(() => {});
  },
});
