/** The answers of a server, in one file, so a rendered screen and an asserted screen are the
same app. Nothing here runs the engine: it is the JSON the page is told, and one picture. */

module.exports = (MEDIUM) => {
/* One answer per medium, with the capabilities that make its options appear. */
const HEALTH = {
  image: {model_state: 'loaded', engine: 'an-image-engine', medium: 'image',
          recipe: 'builtin.image', pixel_channels: 3, models: [{name: 'image-a'}],
          samplers: ['euler', 'dpmpp_2m'], defaults: {steps: 28, width: 1024, height: 1024},
          capabilities: {image: {i2i: true},
                         /* The latent pass this model can run right now — what the model half of
                            the Upscale card is offered on. */
                         upscale: {name: 'builtin.image-a.refine'},
                         ref_methods: ['index', 'index_timestep_zero'],
                         optimizations_supported: ['int8_attention', 'sparse_attention'],
                         optimizations_default: ['int8_attention']}},
  video: {model_state: 'loaded', engine: 'a-video-engine', medium: 'video',
          recipe: 'builtin.video', pixel_channels: 3, models: [{name: 'video-a'}],
          samplers: ['euler'],
          defaults: {steps: 50, width: 1280, height: 720, fps: 24, frames: 81, duration: 3.375,
                     optimizations: ['sparse_attention']},
          capabilities: {video: {i2v: true, flf2v: false, ref2v: true},
                         ref_methods: ['index', 'index_timestep_zero'],
                         optimizations_supported: ['int8_attention', 'sparse_attention'],
                         optimizations_default: ['int8_attention', 'sparse_attention']}},
  other: {model_state: 'loaded', engine: 'another-image-engine', medium: 'image',
          recipe: 'builtin.image-other', pixel_channels: 3, models: [{name: 'image-b'}],
          samplers: ['euler'], defaults: {steps: 40},
          capabilities: {image: {}, optimizations_supported: []}},
  /* No `upscale`: this one would have to fetch a pass before running it, so the card's model half
     and the video stage's action are not offered. */
  mesh: {model_state: 'loaded', engine: 'a-shape-engine', medium: 'mesh',
         recipe: 'builtin.mesh', pixel_channels: 3, models: [{name: 'mesh-a'}],
         defaults: {steps: 30, seed: 42},
         capabilities: {mesh: {i2d: true, mv2d: 1},
                        mesh_fields: {latents: {default: 4096, min: 256, max: 16384},
                                      octree_resolution: {default: 256, min: 64, max: 1024},
                                      bounds: {default: 1.0}, mc_level: {default: 0.5},
                                      smooth: {default: 1}}}},
};

const ROUTES = {
  '/lora': {loras: ['style', 'pose', '80s_fantasy_v11_wan_low_100'],
            roles: MEDIUM === 'video' ? ['dit', 'dit_low'] : ['dit']},
  '/upscalers': {upscalers: ['RealESRGAN'], scales: {RealESRGAN: 4}},
  '/postprocess': {options: [
    {name: 'saturation', label: 'Saturation', type: 'number', min: 0, max: 2, step: 0.05,
     default: 1},
    {name: 'enhance', label: 'Enhance', type: 'boolean', default: false}]},
  '/models': {models: [
    {name: 'image-a', full_name: 'builtin.image-a', medium: 'image', downloaded: true,
     loaded: true, size_gb: 23, labels: ['edit'], components: {main: {present: true}},
     defaults: {steps: 28}},
    {name: 'video-a', full_name: 'builtin.video-a', medium: 'video', downloaded: true,
     loaded: false, components: {main: {present: true}}, defaults: {steps: 50}},
    {name: 'mesh-a', full_name: 'builtin.mesh-a', medium: 'mesh', downloaded: true,
     loaded: false, components: {main: {present: true}}, defaults: {}},
    /* The families the landing row offers, as the real catalogue names them: the INT8-ConvRot
       sibling is its own recipe, and `family` is the recipe directory. Two are in store, so the
       row can be seen ordering what can be loaded ahead of what must be fetched. */
    {name: 'Qwen-Image-2.1-INT8', full_name: 'builtin.Qwen-Image-2.1-INT8', family: 'qwen-image2.1',
     medium: 'image', downloaded: true, loaded: false, size_gb: 14.2,
     components: {main: {present: true}}, defaults: {steps: 8, width: 1328, height: 1328}},
    {name: 'Qwen-Image-2.1-Turbo-INT8', full_name: 'builtin.Qwen-Image-2.1-Turbo-INT8',
     family: 'qwen-image2.1', medium: 'image', downloaded: false, loaded: false, size_gb: 14.2,
     components: {main: {present: false}}, defaults: {steps: 4, width: 1328, height: 1328}},
    {name: 'Ideogram-4.6-INT8', full_name: 'builtin.Ideogram-4.6-INT8', family: 'ideogram',
     medium: 'image', downloaded: true, loaded: false, size_gb: 11.9,
     components: {main: {present: true}}, defaults: {steps: 20}},
    /* No INT8 Turbo in this family: the quantized recipe wins the plain Turbo, so the row says
       INT8 for it whatever the version word. */
    {name: 'Ideogram-4.6-Turbo', full_name: 'builtin.Ideogram-4.6-Turbo', family: 'ideogram',
     medium: 'image', downloaded: false, loaded: false, size_gb: 11.9,
     components: {main: {present: false}}, defaults: {steps: 8}},
    {name: 'MOSS-Image-SFT-INT8', full_name: 'builtin.MOSS-Image-SFT-INT8', family: 'moss-image',
     medium: 'image', downloaded: false, loaded: false, size_gb: 9.4,
     components: {main: {present: false}}, defaults: {steps: 8}},
    {name: 'H3-Image-INT8', full_name: 'builtin.H3-Image-INT8', family: 'h3image',
     medium: 'image', downloaded: false, loaded: false, size_gb: 21.6,
     components: {main: {present: false}}, defaults: {steps: 30}},
    {name: 'H3-Video-INT8', full_name: 'builtin.H3-Video-INT8', family: 'h3video',
     medium: 'video', downloaded: false, loaded: false, size_gb: 41.2,
     components: {main: {present: false}}, defaults: {steps: 30, frames: 121}},
    {name: 'H3-Video-Turbo-INT8', full_name: 'builtin.H3-Video-Turbo-INT8', family: 'h3video',
     medium: 'video', downloaded: false, loaded: false, size_gb: 41.2,
     components: {main: {present: false}}, defaults: {steps: 4, frames: 121}},
    {name: 'LTX-2.5-22B-Distilled-INT8', full_name: 'builtin.LTX-2.5-22B-Distilled-INT8',
     family: 'ltx2.5', medium: 'video', downloaded: false, loaded: false, size_gb: 26.1,
     components: {main: {present: false}}, defaults: {steps: 20, frames: 121}},
    {name: 'Krea-2-Turbo-INT8', full_name: 'builtin.Krea-2-Turbo-INT8', family: 'krea2',
     medium: 'image', downloaded: false, loaded: false, size_gb: 12.4,
     components: {main: {present: false}}, defaults: {steps: 8}},
    {name: 'Hunyuan3D-2.1-Shape-INT8', full_name: 'builtin.Hunyuan3D-2.1-Shape-INT8',
     family: 'hunyuan3d2.1', medium: 'mesh', downloaded: false, loaded: false, size_gb: 18.3,
     components: {main: {present: false}}, defaults: {steps: 30}}]},
  '/controlmaps': {controlmaps: {canny: ['sketchkiste-sdxl-dldweights-canny'],
    lineart: ['skip-xl-lineart'], depth: ['depth-anything-pro-sdxl']},
    defaults: {}, detectors: ['canny', 'lineart', 'depth'],
    /* The depth kind's request fields, in the order its dataclass declares them — the page stacks
       them exactly as served, so the choice comes before the tick. */
    options: {depth: [
      {name: 'colormap', label: 'Colormap', type: 'select', default: 'gray',
       choices: ['gray', 'turbo'], help: 'paint the depth field'},
      {name: 'invert', label: 'Invert (near = dark)', type: 'boolean', default: false,
       help: 'swap near/far'}]}, missing: {}},
};

  const job = {status: 'completed', model: 'image-a',
    resolved: {steps: 28, seed: 7412, width: 1024, height: 1024, sampler: 'euler',
               guidance_scale: 4, output_format: 'png'}};

  return {HEALTH, ROUTES, job};
};

/* A real PNG, so the stage has pixels to lay out: a soft horizon, no photographic content.
   Written by hand because there is no image library here and the page must show a picture
   that behaves like one (aspect, decode, object URL, download). */
function picture(width = 1024, height = 1024) {
  const zlib = require('zlib');
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const row = y * (width * 4 + 1);
    raw[row] = 0;
    for (let x = 0; x < width; x += 1) {
      const t = y / height;
      const sky = 0.72 - 0.42 * t;
      const band = Math.abs(((x / width) + (y / height)) % 0.25) < 0.02 ? 18 : 0;
      const at = row + 1 + x * 4;
      raw[at] = Math.round((0.30 + 0.28 * (x / width)) * 255 * sky) + band;
      raw[at + 1] = Math.round((0.42 + 0.20 * t) * 255 * sky) + band;
      raw[at + 2] = Math.round((0.62 - 0.10 * t) * 255 * sky) + band;
      raw[at + 3] = 255;
    }
  }
  const chunk = (type, data) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type), data]);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(body) >>> 0);
    return Buffer.concat([len, body, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; ihdr[9] = 6;
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw, {level: 6})),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

let table = null;
function crc32(buf) {
  if (!table) {
    table = new Int32Array(256);
    for (let n = 0; n < 256; n += 1) {
      let c = n;
      for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      table[n] = c;
    }
  }
  let c = ~0;
  for (const byte of buf) c = table[(c ^ byte) & 0xff] ^ (c >>> 8);
  return ~c;
}

module.exports.picture = picture;
