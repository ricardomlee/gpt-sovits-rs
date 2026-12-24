const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const fs = require('node:fs');
const { tmpdir } = require('node:os');
const path = require('node:path');
const { chromium } = require('playwright-core');
const { serve, mime } = require('./serve.cjs');
const manifest = require('./manifest.json');
const { text: englishTranscript } = require('../examples/first-run/request.json');

function checkPackagerGuards(pkg) {
  const scratch = fs.mkdtempSync(path.join(tmpdir(), 'gpt-sovits-pages-'));
  const output = path.join(scratch, 'public site');
  const build = assets => spawnSync('bash', [path.join(__dirname, 'build.sh'), output, assets], { encoding: 'utf8' });
  try {
    const missing = build(path.join(scratch, 'missing package'));
    assert.equal(missing.status, 1);
    assert.match(missing.stderr, /Missing browser artifact/);
    assert(!fs.existsSync(output));

    fs.mkdirSync(output);
    const leftover = path.join(output, 'private.txt');
    fs.writeFileSync(leftover, 'keep unchanged');
    const occupied = build(pkg);
    assert.equal(occupied.status, 1);
    assert.match(occupied.stderr, /Refusing nonempty output directory/);
    assert.equal(fs.readFileSync(leftover, 'utf8'), 'keep unchanged');
  } finally {
    fs.rmSync(scratch, { recursive: true });
  }
}

(async () => {
  const directory = path.resolve(process.argv[2] || '_site');
  const expectedFiles = [
    '.nojekyll',
    ...manifest.static.map(entry => entry.dest),
    ...manifest.wasm.map(file => `lab/pkg/${file}`),
  ].sort();
  for (const relative of expectedFiles) {
    if (relative === '.nojekyll') continue;
    const ext = path.extname(relative);
    assert(mime[ext], `site/serve.cjs is missing MIME type for ${relative} (${ext})`);
  }
  const files = fs.readdirSync(directory, { recursive: true })
    .filter(relative => fs.statSync(path.join(directory, relative)).isFile());
  assert.deepEqual(files.sort(), expectedFiles);
  const englishWav = 'local-assistant-en.wav';
  assert.deepEqual(fs.readFileSync(path.join(directory, 'audio', englishWav)),
    fs.readFileSync(path.join(__dirname, '../examples/samples', englishWav)));
  checkPackagerGuards(path.join(directory, 'lab/pkg'));
  const launchOptions = process.env.CHROME_BIN
    ? { executablePath: process.env.CHROME_BIN }
    : { channel: 'chrome' };
  const browser = await chromium.launch(launchOptions);
  const { server, url } = await serve(directory);
  try {
    for (const [width, height, en] of [
      [1440, 1000, false],
      [1440, 1000, true],
      [390, 844, false],
      [390, 844, true],
      [320, 740, false],
      [320, 740, true],
    ]) {
      const page = await browser.newPage({ viewport: { width, height } });
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      const network = [];
      page.on('request', request => network.push([request.method(), request.url()]));
      const lang = en ? 'en' : 'zh-CN';
      const home = en ? 'en/' : '';
      const lab = en ? 'lab/en.html' : 'lab/';
      await page.goto(url + home);
      assert.equal(page.url(), url + home);
      assert.equal(await page.locator('html').getAttribute('lang'), lang);
      assert.equal(await page.locator('h1').innerText(), 'GPT-SoVITS-RS');
      assert.equal(await page.locator('link[rel="canonical"]').getAttribute('href'), 'https://tts.ricli.tech/' + home);
      const cli = await page.locator('pre[data-tab="cli"] code').textContent();
      assert(cli.includes('$releases/latest') && cli.includes('$releases/download/$tag/'));
      assert.doesNotMatch(await page.content(), /\bv\d+\.\d+|gpt-sovits-\d+\.\d+\.\d+/);
      const samples = await page.locator('.track').evaluateAll(tracks => tracks.map(track => ({
        wav: track.querySelector('audio').src, download: track.querySelector('a[download]').href,
        text: track.querySelector('.transcript').textContent,
      })));
      const names = en ? [englishWav, 'sun-greeting.wav', 'sun-zh.wav'] : ['sun-greeting.wav', 'sun-zh.wav', englishWav];
      assert.deepEqual(samples.map(s => s.wav), names.map(n => url + 'audio/' + n));
      assert(samples.every(s => s.download === s.wav));
      assert.equal(samples.find(s => s.wav.endsWith('/' + englishWav)).text, englishTranscript);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        `horizontal overflow on ${lang} ${width}x${height}`);
      const navBox = await page.locator('header nav').boundingBox();
      assert(navBox.height <= 60, `header nav must stay single-row (${lang} ${width}x${height}: ${navBox.height}px)`);
      const firstPlayer = await page.locator('audio').first().boundingBox();
      assert(firstPlayer.y + firstPlayer.height <= height,
        `first player must be visible without scrolling (${lang} ${width}x${height}: bottom=${firstPlayer.y + firstPlayer.height} > ${height})`);
      for (const player of await page.locator('audio').all()) {
        await player.evaluate(audio => audio.play());
        await page.waitForFunction(audio => audio.currentTime > 0.1, await player.elementHandle());
        assert(await player.evaluate(audio => Number.isFinite(audio.duration) && audio.duration > 2 && !audio.error));
        await player.evaluate(audio => { audio.pause(); audio.currentTime = 0; });
      }
      const comparison = page.locator('#compare');
      const choices = comparison.locator('[data-model]');
      assert.deepEqual(await choices.evaluateAll(links => links.map(a => a.dataset.model)),
        ['v2proplus', 'v3', 'v4', 'v5dev', 'v5turbo']);
      const preview = comparison.locator('audio');
      for (const choice of await choices.all()) {
        const id = await choice.getAttribute('data-model');
        const src = url + 'audio/model-' + id + '.wav';
        await choice.click();
        await page.waitForFunction(src => {
          const audio = document.querySelector('#compare audio');
          return audio.currentSrc === src && !audio.paused && audio.currentTime > 0.05;
        }, src);
        assert.equal(await choice.getAttribute('aria-current'), 'true');
        assert.equal(await comparison.locator('[download]').evaluate(a => a.href), src);
        const rate = fs.readFileSync(path.join(directory, 'audio/model-' + id + '.wav')).readUInt32LE(24);
        assert((await comparison.locator('[data-now]').innerText()).includes(rate / 1000 + ' kHz'));
        assert((await comparison.locator('[data-stat]').allTextContents()).every(value => parseFloat(value) > 0));
      }
      await page.locator('.track audio').first().evaluate(audio => audio.play());
      await page.waitForFunction(audio => audio.paused, await preview.elementHandle());
      await page.locator('.track audio').first().evaluate(audio => audio.pause());
      const reel = page.locator('video').first();
      await reel.scrollIntoViewIfNeeded();
      await page.waitForFunction(video => video.readyState >= 1 && Number.isFinite(video.duration) && video.duration > 8 && video.videoWidth === 1280 && !video.error,
        await reel.elementHandle());
      for (const img of await page.locator('img').all()) {
        await img.scrollIntoViewIfNeeded();
      }
      await page.waitForFunction(() => [...document.images].every(i => i.complete && i.naturalWidth > 0));
      const archBox = await page.locator('.arch-visual').boundingBox();
      const wrapBox = await page.locator('#architecture .wrap').boundingBox();
      if (width <= 680) {
        assert(Math.abs(archBox.width - wrapBox.width) <= 2,
          `arch figure must align flush on mobile (${lang} ${width}x${height}: ${archBox.width} vs ${wrapBox.width})`);
      }
      await page.evaluate(() => scrollTo(0, 0));
      assert.deepEqual(errors, []);

      await page.getByRole('link', { name: en ? 'Browser lab' : '浏览器实验', exact: true }).click();
      assert.equal(page.url(), url + lab);
      assert.equal(await page.locator('h1').innerText(), en ? 'Browser speech lab' : '浏览器语音实验');
      assert.equal(await page.locator('input[type="file"]').count(), 5);
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      const render = page.getByRole('button', { name: en ? 'Generate WAV' : '生成 WAV' });
      await render.waitFor();
      if (width === 1440) {
        const fake = { name: 'fixture.safetensors', mimeType: 'application/octet-stream', buffer: Buffer.from('not a checkpoint') };
        for (const input of await page.locator('input[type="file"]').all()) await input.setInputFiles(fake);
        await page.locator('textarea').fill('你好。');
        const wasmResponse = page.waitForResponse(`${url}lab/pkg/wasm_sovits_bg.wasm`);
        await render.click();
        const wasm = await wasmResponse;
        assert(wasm.ok());
        assert.equal(wasm.headers()['content-type'], 'application/wasm');
        await page.waitForFunction(() => document.querySelector('#result').textContent.includes('Invalid safetensors checkpoint'));
        assert(await page.locator('input[name="sovits"]').isEnabled());
        assert(await page.locator('audio').isHidden());
      }
      const switcher = page.locator('a[hreflang]');
      await switcher.click();
      assert.equal(page.url(), url + (en ? 'lab/' : 'lab/en.html'));
      await switcher.click();
      await page.locator('.wordmark').click();
      assert.equal(page.url(), url + home);
      await switcher.click();
      assert.equal(page.url(), url + (en ? '' : 'en/'));
      assert(network.every(([method, target]) => method === 'GET' && target.startsWith(url)), JSON.stringify(network));
      assert.deepEqual(errors, []);
      await page.close();
    }
    console.log('Pages: both locales, language switches, three voice clips, five model comparisons, showcase video, and shared Worker/Wasm startup passed.');
  } finally {
    await browser.close();
    server.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
