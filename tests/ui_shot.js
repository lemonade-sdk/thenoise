/* Screens of the real page, laid out by a real browser.

   The DOM tests say what the page holds; a screen says what it looks like next to the
   mockups in models/mockup/v4, which no assertion can. Nothing here runs the engine: the
   answers come from tests/ui_stub.js, the same server the DOM tests are shown, so a screen
   cannot disagree with a test about what the app was told.

     node tests/ui_shot.js image idle sampling result      # one medium, chosen scenes
     SHOT_DIR=/tmp/shots node tests/ui_shot.js video all

   Needs a browser (PUPPETEER_PATH, default /tmp/shot/node_modules/puppeteer) and prints the
   files it wrote; nothing is written into the repo. */

const fs = require('fs');
const path = require('path');
const puppeteer = require(process.env.PUPPETEER_PATH || '/tmp/shot/node_modules/puppeteer');
const stub = require('./ui_stub');

const UI = path.join(__dirname, '..', 'thenoise', 'ui');
const OUT = process.env.SHOT_DIR || '/tmp/shots';
const WIDTH = Number(process.env.SHOT_WIDTH || 1280);
const HEIGHT = Number(process.env.SHOT_HEIGHT || 800);

/* Every scene is written against a medium's prefix, so the same list runs for image, video
   and shape. */
const SCENES = {
  /* What the form looks like before anything is asked of it. */
  /* The rail part-way down its own scroll, to see what the pinned ask leaves visible. */
  scrolled: async (page, P) => {
    await page.evaluate(() => {
      document.querySelector('.flow:not(.hidden) .sidebar').scrollTop = 520;
    });
  },
  idle: async () => {},
  sampling: async (page, P) => { await page.click(`#${P}tab_sampling`); },
  post: async (page, P) => { await page.click(`#${P}tab_post`); },
  cutting: async (page, P) => { await page.click(`#${P}tab_cutting`); },
  /* Where the accent ends against where the thumb is drawn, at several values. The accent is a
     gradient over the element and the thumb travels inside it, so only pixels say whether the
     two agree. */
  /* What the stage says about a container a browser will not open, and the way out under it. */
  clip: async (page, P) => {
    await page.evaluate((one) => window.showClip(one, 'about:blank', {output_format: 'mkv'}), P);
  },
  /* What a finished picture says about itself, in the panel beside it. */
  info: async (page, P) => {
    await page.click(`#${P}run`);
    await page.waitForFunction((one) => !document.getElementById(one + 'download').disabled,
      {timeout: 20000}, P);
    await page.click(`#${P}info`);
  },
  slide: async (page, P) => {
    await page.click(`#${P}tab_sampling`);
    const rows = [];
    for (const value of ['0', '25', '50', '80', '100']) {
      await page.evaluate((v) => {
        const box = document.getElementById('steps');
        box.value = v;
        box.dispatchEvent(new Event('input', {bubbles: true}));
      }, value);
      let one_diag = null;
      const one = await page.evaluate(() => {
        const t = document.getElementById('steps_range');
        const r = t.getBoundingClientRect();
        return {value: t.value, min: t.min, max: t.max,
                accent: t.parentElement.style.getPropertyValue('--f'),
                box: {x: Math.round(r.x), y: Math.round(r.y),
                      w: Math.round(r.width), h: Math.round(r.height)}};
      });
      await page.screenshot({path: path.join(OUT, `track-${value}.png`),
        clip: {x: one.box.x, y: one.box.y, width: one.box.w, height: one.box.h}});
      rows.push(one);
    }
    console.log(JSON.stringify(rows));
  },
  /* A picture in the dropzone: the fold opens itself, the run button changes its word. */
  editing: async (page, P) => {
    const input = await page.$(`#${P}refs_input`) || await page.$(`#${P}first_input`);
    if (!input) throw new Error('no dropzone to fill');
    await input.uploadFile(path.join(OUT, 'subject.png'));
  },
  /* The Upscale panel over a finished picture: it belongs to the result it acts on. */
  refine: async (page, P) => {
    await page.click(`#${P}run`);
    await page.waitForFunction((id) => !document.getElementById(id).disabled,
      {timeout: 8000}, `${P}download`);
    await page.click(`#${P}upscale`);
    await page.evaluate((one) => {
      const tick = document.getElementById(one + 'pixel_on');
      tick.checked = true;
      tick.dispatchEvent(new Event('change', {bubbles: true}));
    }, P);
    const box = await page.evaluate((one) => {
      const card = document.getElementById(one + 'refine');
      const r = card.getBoundingClientRect();
      const kids = [...card.children].map((el) => [el.className, Math.round(el.getBoundingClientRect().width), el.textContent.trim().slice(0, 30)]);
      return {r: [r.left, r.top, r.width, r.height].map(Math.round), kids};
    }, P);
    console.log('CARD ' + JSON.stringify(box));
  },
  /* A job in flight: the bar, the stage's own placeholder, the cancel control. */
  running: async (page, P) => {
    await page.click(`#${P}run`);
    await page.waitForFunction((id) => {
      const bar = document.getElementById(id);
      return bar && !bar.classList.contains('hidden');
    }, {timeout: 8000}, `${P}progress`);
    /* One more poll, so the line is caught saying a pace rather than the fact of queueing. */
    await new Promise((done) => setTimeout(done, 700));
  },
  /* The result: the picture, the actions over it, the filmstrip beside it. */
  result: async (page, P) => {
    await page.click(`#${P}run`);
    await page.waitForFunction((ids) => document.querySelectorAll(ids.items).length,
      {timeout: 9000}, {items: `#${P}history_items .hist-item`});
    await page.waitForFunction((id) => {
      const one = document.getElementById(id);
      return one && !one.disabled;
    }, {timeout: 4000}, `${P}download`);
  },
  /* The two tool views, which the same mockups cover under other names. */
  /* Press the strip's `+` and read back what the form holds: it should be the recipe's own
     numbers with nothing left over from the run whose picture is on the stage. */
  fresh: async (page, P) => {
    const read = () => page.evaluate((p) => ['prompt', 'steps', 'guidance_scale', 'seed']
      .map(n => `${n}=${(document.getElementById(p + n) || {}).value ?? '-'}`).join(' '), P);
    await page.type(`#${P}prompt`, 'a lighthouse in a storm');
    await page.type(`#${P}steps`, '47');
    await page.click(`#${P}run`);
    await page.waitForFunction((ids) => document.querySelectorAll(ids.items).length,
      {timeout: 9000}, {items: `#${P}history_items .hist-item`});
    console.log('run put: ' + await read());
    await page.click(`#${P}history_reset`);
    console.log('after +: ' + await read());
  },
  /* The chips write the field of record: two LoRAs (one with a weight), then the `+`, then the
     same two again — the value must read exactly as the textarea it replaces would have. */
  chips: async (page, P) => {
    const value = () => page.evaluate((p) => JSON.stringify(
      document.getElementById(p + 'lora_specs').value), P);
    const chips = () => page.evaluate((p) => [...document.querySelectorAll(
      `#${p}lora_chips .lora-chip`)].map(one => one.textContent.replace(/\s+/g, ' ').trim()), P);
    await page.click(`#${P}lora_add`);
    await page.type(`#${P}lora_add`, 'detail_v3');
    await page.keyboard.press('Enter');
    await page.type(`#${P}lora_add`, 'eyes 0.8');
    await page.type(`#${P}lora_add`, ',');
    await page.click(`#${P}lora_add`);
    await page.type(`#${P}lora_add`, 'style 0.8');
    await page.keyboard.press('Escape');
    await page.keyboard.press('Enter');
    console.log('chips: ' + JSON.stringify(await chips()));
    /* Same file, new weight: one chip, the weight changed — a LoRA is named, not counted. */
    await page.click(`#${P}lora_add`);
    await page.type(`#${P}lora_add`, 'style 0.4');
    await page.keyboard.press('Escape');
    await page.keyboard.press('Enter');
    console.log('after the same lora again: ' + JSON.stringify(await chips()));
    /* `part:` in the box, then a pick: the name lands in the box, the chip waits for Enter. */
    /* Escape closes the list and takes nothing back: the chips and the typed text both stay. */
    await page.click(`#${P}lora_add`);
    console.log('escape keeps: ' + JSON.stringify(await chips()) + ' (before) ');
    await page.keyboard.press('Escape');
    console.log('escape after: ' + JSON.stringify(await chips()));
    await page.click(`#${P}lora_add`);
    await page.type(`#${P}lora_add`, 'dit_low: ');
    await page.keyboard.press('ArrowDown');
    await page.keyboard.press('ArrowDown');
    await page.keyboard.press('Enter');
    console.log('box after a pick: ' + await page.evaluate((pp) => document.getElementById(pp
      + 'lora_add').value, P) + ' | chips: ' + JSON.stringify(await chips()));
    /* A click on the third row, having arrived from the first: the box gets the third row's name. */
    await page.click(`#${P}lora_add`);
    const rows = await page.$$(`#${P}lora_suggest .item`);
    console.log('rows: ' + rows.length);
    if (rows.length > 2) {
      await rows[2].click();
      console.log('box after clicking the third row: ' + await page.evaluate((pp) =>
        document.getElementById(pp + 'lora_add').value, P));
    }
    console.log('lora_specs: ' + await value());
    await page.click(`#${P}lora_chips .lora-chip-x`);
    console.log('after remove: ' + await value());
  },
  upscale: async (page) => { await page.click('[data-tab="upscale"]'); },
  maps: async (page) => { await page.click('[data-tab="controlmap"]'); },
  /* A kind's own options, in the order the server declares them: the choice, then the tick. */
  mapopts: async (page) => {
    await page.click('[data-tab="controlmap"]');
    await page.evaluate(() => {
      const row = document.getElementById('cm_type').closest('.seg');
      const cell = [...row.querySelectorAll('.seg-cell')].find((one) => one.dataset.value === 'depth');
      cell.click();
    });
  },
  /* The preference menu, since half its contents are toggles. */
  /* A swap in flight: the zone that says which weights are being read, and the way out. */
  swapping: async (page) => {
    await page.click('#model_chip');
    await page.waitForFunction(() => document.querySelectorAll('#model_list .model-row').length > 1,
      {timeout: 8000});
    await page.click('#model_list .model-row:not(.resident)');
    await page.waitForFunction(() => {
      const swap = document.getElementById('model_swap');
      return swap && !swap.classList.contains('hidden')
        && document.getElementById('model_progress_label').textContent.length > 0;
    }, {timeout: 12000});
  },
  /* The chooser: what is resident, and the list to load instead. */
  models: async (page) => {
    await page.click('#model_chip');
    await page.waitForFunction(() => {
      const rows = document.querySelectorAll('#model_list .model-row');
      return rows.length > 1;
    }, {timeout: 8000});
  },
  prefs: async (page) => { await page.click('#menu_btn'); },
  /* The other theme, because a colour pass is only half a pass. */
  light: async (page) => {
    await page.click('#menu_btn');
    await page.click('#theme_toggle');
    await page.click('#menu_btn');
  },
  /* Everything asked for at once, to catch a form that no longer fits its column. */
  full: async (page, P) => {
    const type = async (id, words) => {
      if (await page.$(id)) await page.type(id, words);
    };
    await type(`#${P}prompt`, 'a lighthouse in a storm, long exposure');
    await type(`#${P}negative_prompt`, 'text, watermark');
    await page.click(`#${P}tab_sampling`);
  },
  /* The narrow layout: the same result at a phone-ish width. */
  narrow: async (page, P) => { await SCENES.result(page, P); },
};

const MIME = {'.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript',
              '.png': 'image/png', '.svg': 'image/svg+xml', '.ico': 'image/x-icon',
              '.woff2': 'font/woff2'};

const MEDIUMS = ['image', 'video', 'mesh'];

/* The rails hold more than a mockup's height shows, so the scenes that are about the form
   are caught taller rather than scrolling a page and hoping the joints land. */
const TALL = ['idle', 'editing', 'sampling', 'post', 'cutting', 'full', 'prefs'];

const json = (body) => ({contentType: 'application/json', body: JSON.stringify(body)});

async function boot(browser, medium, tall) {
  const {HEALTH, ROUTES, job} = stub(medium);
  const page = await browser.newPage();
  await page.setViewport({width: WIDTH, height: tall ? 1040 : HEIGHT, deviceScaleFactor: 2});
  const noise = [];
  page.on('pageerror', (one) => noise.push(`pageerror: ${one.message}`));
  page.on('console', (one) => {
    if (one.type() === 'error' || one.type() === 'warning') noise.push(`${one.type()}: ${one.text()}`);
  });
  page.on('requestfailed', (one) => noise.push(`failed: ${one.url()}`));

  let polls = 0;
let swapPolls = 0;
  await page.setRequestInterception(true);
  page.on('request', (request) => {
    const where = new URL(request.url()).pathname;
    if (where === '/' || where === '/index.html') {
      return request.respond({contentType: 'text/html',
        body: fs.readFileSync(path.join(UI, 'index.html'))});
    }
    if (where.startsWith('/static/')) {
      const file = path.join(UI, where.slice('/static/'.length));
      if (!fs.existsSync(file)) {
        noise.push(`missing ${where}`);
        return request.respond({status: 404, body: 'no such file'});
      }
      return request.respond({contentType: MIME[path.extname(file)] || 'application/octet-stream',
        body: fs.readFileSync(file)});
    }
    if (where === '/health') {
      /* SHOT_EMPTY=1 says nothing is resident, which is the state the landing page is: the chooser
         and the drop target, with no model to answer a prompt. */
      const told = process.env.SHOT_EMPTY
        ? Object.assign({}, HEALTH[medium] || HEALTH.image, {model_state: 'empty', models: []})
        : HEALTH[medium] || HEALTH.image;
      return request.respond(json(told));
    }
    if (where === '/jobs/job-1/content') {
      return request.respond({contentType: 'image/png', body: stub.picture()});
    }
    if (where === '/jobs/job-1') {
      /* A job asked while the screen is being caught is still running for its first answers,
         so the progress line has something to draw. */
      polls += 1;
      if (polls <= 4) {
        return request.respond(json({id: 'job-1', status: 'running', model: 'image-a',
          progress: {stage: 'sampling', step: polls * 9, of: 28}, resolved: {}}));
      }
      return request.respond(json(job));
    }
    /* A model swap, so the chooser's own progress zone has a screen: the weights stage reports
       no count, exactly as the server's does. */
    if (where === '/models/load' || where === '/models/unload') {
      return request.respond(json({id: 'swap-1'}));
    }
    if (where === '/jobs/swap-1') {
      swapPolls += 1;
      const settled = swapPolls > 3;
      return request.respond(json({
        id: 'swap-1', kind: 'model', model: 'image-b',
        status: settled ? 'completed' : 'running',
        progress: settled ? {stage: 'completed'} : {stage: 'loading', step: 0, of: 0},
        resolved: {action: 'load', name: 'user.image-b'},
      }));
    }
    if (where.startsWith('/jobs')) return request.respond(json({id: 'job-1'}));
    if (ROUTES[where]) return request.respond(json(ROUTES[where]));
    return request.respond(json({}));
  });

  await page.goto('http://localhost/', {waitUntil: 'domcontentloaded'});
  await page.waitForFunction(() => document.querySelectorAll('#flows .pane-tab').length > 0,
    {timeout: 15000});
  await new Promise((done) => setTimeout(done, 500));
  page.__noise = noise;
  return page;
}

(async () => {
  const args = process.argv.slice(2);
  const medium = MEDIUMS.includes(args[0]) ? args[0] : 'image';
  const asked = args.filter(one => SCENES[one]);
  const scenes = asked.length ? asked : ['idle', 'sampling', 'result'];
  fs.mkdirSync(OUT, {recursive: true});
  fs.writeFileSync(path.join(OUT, 'subject.png'), stub.picture(768, 512));

  const browser = await puppeteer.launch({args: ['--no-sandbox', '--disable-gpu',
    '--force-color-profile=srgb', '--font-render-hinting=none']});
  const written = [];
  const noise = [];
  for (const name of scenes) {
    const page = await boot(browser, medium, TALL.includes(name));
    try {
      await SCENES[name](page, medium === 'image' ? '' : `${medium}_`);
      await new Promise((done) => setTimeout(done, 350));
    } catch (error) {
      noise.push(`${name}: ${error.message.split('\n')[0]}`);
    }
    const file = path.join(OUT, `${medium}-${name}.png`);
    await page.screenshot({path: file});
    written.push(file);
    noise.push(...page.__noise.map(one => `${name} ${one}`));
    await page.close();
  }
  await browser.close();
  console.log(written.join('\n'));
  if (noise.length) console.log(`\nconsole:\n${[...new Set(noise)].join('\n')}`);
})().catch((error) => { console.error(error.message); process.exit(1); });
