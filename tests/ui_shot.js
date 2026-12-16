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
  idle: async () => {},
  sampling: async (page, P) => { await page.click(`#${P}tab_sampling`); },
  post: async (page, P) => { await page.click(`#${P}tab_post`); },
  cutting: async (page, P) => { await page.click(`#${P}tab_cutting`); },
  /* A picture in the dropzone: the fold opens itself, the run button changes its word. */
  editing: async (page, P) => {
    const input = await page.$(`#${P}refs_input`) || await page.$(`#${P}first_input`);
    if (!input) throw new Error('no dropzone to fill');
    await input.uploadFile(path.join(OUT, 'subject.png'));
  },
  /* A job in flight: the bar, the stage's own placeholder, the cancel control. */
  running: async (page, P) => {
    await page.click(`#${P}run`);
    await page.waitForFunction((id) => {
      const bar = document.getElementById(id);
      return bar && !bar.classList.contains('hidden');
    }, {timeout: 8000}, `${P}progress`);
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
  upscale: async (page) => { await page.click('[data-tab="upscale"]'); },
  maps: async (page) => { await page.click('[data-tab="controlmap"]'); },
  /* The preference menu, since half its contents are toggles. */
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

const json = (body) => ({contentType: 'application/json', body: JSON.stringify(body)});

async function boot(browser, medium, narrow) {
  const {HEALTH, ROUTES, job} = stub(medium);
  const page = await browser.newPage();
  await page.setViewport({width: narrow ? 760 : WIDTH, height: narrow ? 940 : HEIGHT,
                          deviceScaleFactor: 2});
  const noise = [];
  page.on('pageerror', (one) => noise.push(`pageerror: ${one.message}`));
  page.on('console', (one) => {
    if (one.type() === 'error' || one.type() === 'warning') noise.push(`${one.type()}: ${one.text()}`);
  });
  page.on('requestfailed', (one) => noise.push(`failed: ${one.url()}`));

  let polls = 0;
  await page.setRequestInterception(true);
  page.on('request', (request) => {
    const where = new URL(request.url()).pathname;
    if (where === '/' || where === '/index.html') {
      return request.respond({contentType: 'text/html',
        body: fs.readFileSync(path.join(UI, 'index.html'))});
    }
    if (where.startsWith('/static/')) {
      const file = path.join(UI, where.slice('/static/'.length));
      if (!fs.existsSync(file)) return request.respond({status: 404, body: 'no such file'});
      return request.respond({contentType: MIME[path.extname(file)] || 'application/octet-stream',
        body: fs.readFileSync(file)});
    }
    if (where === '/health') return request.respond(json(HEALTH[medium] || HEALTH.image));
    if (where === '/jobs/job-1/content') {
      return request.respond({contentType: 'image/png', body: stub.picture()});
    }
    if (where === '/jobs/job-1') {
      /* A job asked while the screen is being caught is still running for its first answers,
         so the progress line has something to draw. */
      polls += 1;
      if (polls <= 2) {
        return request.respond(json({id: 'job-1', status: 'running', model: 'image-a',
          progress: {stage: 'sampling', step: polls * 9, of: 28}, resolved: {}}));
      }
      return request.respond(json(job));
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
    const page = await boot(browser, medium, name === 'narrow');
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
