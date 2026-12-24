// GPT-SoVITS-RS flagship showcase interactions.
// Zero external dependencies. Zero AudioContext hijacking (native <audio> plays untouched).
(function () {
  'use strict';

  const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const finePointer = window.matchMedia && window.matchMedia('(pointer: fine)').matches;

  // Exact 96-bin RMS/peak envelopes extracted directly from examples/samples/*.wav (32 kHz mono PCM16).
  const WAVEFORMS = {
    'sun-greeting.wav': [4,9,16,31,51,70,89,99,53,15,14,78,79,76,77,36,14,52,75,67,52,16,11,20,17,23,30,29,20,25,27,28,30,33,35,34,27,20,15,4,4,4,4,4,4,14,17,38,71,76,79,40,40,40,49,64,72,60,80,72,60,45,38,28,13,14,28,24,19,16,7,16,21,20,22,15,9,30,57,47,42,42,13,15,24,39,58,52,38,10,9,36,45,41,27,5],
    'sun-zh.wav': [4,4,8,17,31,51,57,32,33,48,34,44,35,21,25,47,71,79,65,34,7,4,4,4,4,4,4,4,8,38,75,99,61,41,63,66,29,62,55,38,33,38,44,49,8,59,65,48,19,16,51,70,78,75,59,39,30,32,19,8,5,8,22,30,30,20,47,35,17,75,78,65,22,70,69,47,14,47,53,34,16,38,48,26,20,54,74,62,59,55,25,45,46,40,20,4],
    'local-assistant-en.wav': [4,4,4,4,4,4,4,4,25,85,84,58,32,66,94,94,76,75,74,77,72,60,55,47,25,9,6,4,7,22,37,84,86,51,86,76,76,69,36,11,56,68,47,28,13,4,4,4,4,4,18,37,7,4,4,4,4,23,59,77,78,21,63,69,43,48,54,90,99,74,46,9,39,23,56,61,48,34,31,26,71,77,66,36,46,39,31,76,73,30,29,46,40,19,8,4],
  };

  let liveVocalEnergy = 0;

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '0:00.0';
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(1).padStart(4, '0');
    return `${m}:${s}`;
  }

  function sampleKey(src) {
    if (!src) return '';
    const clean = src.split('?')[0].split('#')[0];
    return clean.slice(clean.lastIndexOf('/') + 1);
  }

  function roundBar(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
    ctx.fill();
  }

  const allAudios = Array.from(document.querySelectorAll('audio'));
  const reelVideo = document.querySelector('#reel video');

  function pauseOtherMedia(except) {
    for (const a of allAudios) {
      if (a !== except && !a.paused) a.pause();
    }
    if (reelVideo && reelVideo !== except && !reelVideo.paused) reelVideo.pause();
  }

  // Same prompts and sampling settings, with a fresh stream for each model.
  const comparison = document.getElementById('compare');
  const player = comparison.querySelector('audio');
  const options = comparison.querySelectorAll('[data-model]');
  const results = {
    v2proplus: { rate: 32, first: 184, total: 414, rtf: 0.115, peak: 1945 },
    v3: { rate: 24, first: 2082, total: 4311, rtf: 1.201, peak: 3417 },
    v4: { rate: 48, first: 2198, total: 4543, rtf: 1.262, peak: 3001 },
    v5dev: { rate: 48, first: 3967, total: 8168, rtf: 2.269, peak: 2937 },
    v5turbo: { rate: 48, first: 472, total: 981, rtf: 0.272, peak: 2969 },
  };

  function selectModel(option) {
    for (const link of options) {
      if (link === option) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    }
    const { rate, first, total, rtf, peak } = results[option.dataset.model];
    const now = option.textContent + ' · ' + rate + ' kHz';
    comparison.querySelector('[data-now]').textContent = now;
    comparison.querySelector('[download]').href = option.href;
    comparison.querySelector('[data-stat="first"]').textContent = first + ' ms';
    comparison.querySelector('[data-stat="total"]').textContent = total + ' ms';
    comparison.querySelector('[data-stat="rtf"]').textContent = rtf.toFixed(3);
    comparison.querySelector('[data-stat="peak"]').textContent = peak + ' MiB';
    if (player.src !== option.href) player.src = option.href;
  }

  selectModel(comparison.querySelector('[aria-current]'));
  player.addEventListener('play', () => pauseOtherMedia(player));
  for (const link of options) {
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      selectModel(link);
      player.currentTime = 0;
      player.play().catch(() => { /* Native audio controls remain available. */ });
    });
  }

  // --------------------------------------------------------------------------
  // 1. Sticky masthead scroll state & scroll-progress hairline
  // --------------------------------------------------------------------------
  const masthead = document.querySelector('.masthead');
  const progressBar = document.querySelector('.scroll-progress');
  const navAnchors = Array.from(document.querySelectorAll('.nav-links a[href^="#"]'));
  const navSections = navAnchors
    .map(a => ({ a, el: document.querySelector(a.getAttribute('href')) }))
    .filter(item => item.el);

  function updateScrollUI() {
    const y = window.scrollY || 0;
    if (masthead) masthead.classList.toggle('is-scrolled', y > 18);
    if (progressBar) {
      const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      progressBar.style.transform = `scaleX(${Math.min(1, Math.max(0, y / max)).toFixed(4)})`;
    }
    if (navSections.length) {
      const marker = y + 140;
      let current = navSections[0].a;
      for (const item of navSections) {
        if (item.el.offsetTop <= marker) current = item.a;
      }
      for (const item of navSections) {
        item.a.classList.toggle('is-active', item.a === current && y > 80);
      }
    }
  }
  window.addEventListener('scroll', updateScrollUI, { passive: true });
  window.addEventListener('resize', updateScrollUI, { passive: true });
  updateScrollUI();

  // --------------------------------------------------------------------------
  // 2. Hero interactive multi-ribbon acoustic field + damped pointer parallax
  // --------------------------------------------------------------------------
  const hero = document.querySelector('.hero');
  const heroCanvas = document.querySelector('.hero-field');
  if (hero && heroCanvas) {
    const ctx = heroCanvas.getContext('2d');
    if (ctx) {
      let heroVisible = true;
      let rafId = 0;
      let ptrX = 0.42, ptrY = 0.52;
      let curX = 0.42, curY = 0.52;
      let smoothEnergy = 0;

      if (finePointer && !reducedMotion) {
        hero.addEventListener('pointermove', e => {
          const rect = hero.getBoundingClientRect();
          if (!rect.width || !rect.height) return;
          ptrX = (e.clientX - rect.left) / rect.width;
          ptrY = (e.clientY - rect.top) / rect.height;
          hero.style.setProperty('--px', `${((0.5 - ptrX) * 18).toFixed(2)}px`);
          hero.style.setProperty('--py', `${((0.5 - ptrY) * 10).toFixed(2)}px`);
        }, { passive: true });
        hero.addEventListener('pointerleave', () => {
          ptrX = 0.42; ptrY = 0.52;
          hero.style.setProperty('--px', '0px');
          hero.style.setProperty('--py', '0px');
        });
      }

      const ribbons = [
        { amp: 24, freq: 0.0052, speed: 0.0009, phase: 0.0, yOff: 0.72, alpha: 0.42, width: 1.8, warm: false },
        { amp: 18, freq: 0.0068, speed: 0.00125, phase: 1.4, yOff: 0.75, alpha: 0.28, width: 1.3, warm: false },
        { amp: 15, freq: 0.0044, speed: -0.0008, phase: 2.8, yOff: 0.78, alpha: 0.24, width: 1.2, warm: true },
        { amp: 11, freq: 0.0085, speed: 0.00155, phase: 4.1, yOff: 0.70, alpha: 0.16, width: 1.0, warm: false },
        { amp: 28, freq: 0.0036, speed: 0.00065, phase: 0.9, yOff: 0.76, alpha: 0.18, width: 2.4, warm: false },
      ];

      function drawHero(now) {
        const w = heroCanvas.clientWidth;
        const h = heroCanvas.clientHeight;
        if (!w || !h) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const pw = Math.round(w * dpr);
        const ph = Math.round(h * dpr);
        if (heroCanvas.width !== pw || heroCanvas.height !== ph) {
          heroCanvas.width = pw;
          heroCanvas.height = ph;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        curX += (ptrX - curX) * 0.05;
        curY += (ptrY - curY) * 0.05;
        const targetEnergy = liveVocalEnergy > 0 ? liveVocalEnergy : (reelVideo && !reelVideo.paused ? 0.28 : 0);
        smoothEnergy += (targetEnergy - smoothEnergy) * 0.12;
        liveVocalEnergy *= 0.86;

        const gradEm = ctx.createLinearGradient(0, 0, w, 0);
        gradEm.addColorStop(0, 'rgba(255, 90, 54, 0)');
        gradEm.addColorStop(0.18, 'rgba(255, 108, 68, 0.55)');
        gradEm.addColorStop(0.46, 'rgba(61, 245, 184, 0.95)');
        gradEm.addColorStop(0.76, 'rgba(61, 245, 184, 0.45)');
        gradEm.addColorStop(1, 'rgba(61, 245, 184, 0)');

        const gradWarm = ctx.createLinearGradient(0, 0, w, 0);
        gradWarm.addColorStop(0, 'rgba(255, 90, 54, 0)');
        gradWarm.addColorStop(0.28, 'rgba(255, 90, 54, 0.85)');
        gradWarm.addColorStop(0.62, 'rgba(61, 245, 184, 0.35)');
        gradWarm.addColorStop(1, 'rgba(61, 245, 184, 0)');

        const step = Math.max(8, Math.round(w / 96));
        const boost = 1 + smoothEnergy * 1.9;
        const focalX = curX * w;
        const tiltY = (curY - 0.5) * 24;

        ctx.save();
        ctx.globalCompositeOperation = 'screen';
        for (const r of ribbons) {
          ctx.beginPath();
          ctx.lineWidth = r.width;
          ctx.globalAlpha = Math.min(0.85, r.alpha * (1 + smoothEnergy * 0.65));
          ctx.strokeStyle = r.warm ? gradWarm : gradEm;
          const baseY = h * r.yOff + tiltY * (r.warm ? -0.4 : 0.35);
          for (let x = 0; x <= w + step; x += step) {
            const dist = (x - focalX) / Math.max(240, w * 0.34);
            const focus = 0.45 + 0.95 * Math.exp(-dist * dist * 1.15);
            const edgeFade = Math.sin(Math.min(1, Math.max(0, x / w)) * Math.PI);
            const t = now * r.speed + r.phase;
            const y = baseY
              + Math.sin(x * r.freq + t) * r.amp * focus * boost * edgeFade
              + Math.sin(x * r.freq * 2.1 - t * 1.35) * (r.amp * 0.34) * focus * boost * edgeFade;
            if (x === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          }
          ctx.stroke();
        }
        ctx.restore();
      }

      function tick(now) {
        drawHero(now);
        if (heroVisible && !document.hidden && !reducedMotion) {
          rafId = requestAnimationFrame(tick);
        } else {
          rafId = 0;
        }
      }

      function startHero() {
        if (reducedMotion) { drawHero(1200); return; }
        if (!rafId && heroVisible && !document.hidden) {
          rafId = requestAnimationFrame(tick);
        }
      }

      if ('IntersectionObserver' in window) {
        new IntersectionObserver(entries => {
          heroVisible = entries[0].isIntersecting;
          if (heroVisible) startHero();
          else if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
        }, { threshold: 0.02 }).observe(hero);
      }
      document.addEventListener('visibilitychange', () => {
        if (!document.hidden && heroVisible) startHero();
        else if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
      });
      window.addEventListener('resize', () => { if (reducedMotion) drawHero(1200); }, { passive: true });
      startHero();
    }
  }

  // --------------------------------------------------------------------------
  // 3. Cursor-tracking specular spotlight on bento cards
  // --------------------------------------------------------------------------
  if (finePointer && !reducedMotion) {
    document.querySelectorAll('.spot-card').forEach(card => {
      card.addEventListener('pointermove', e => {
        const rect = card.getBoundingClientRect();
        card.style.setProperty('--mx', `${(e.clientX - rect.left).toFixed(1)}px`);
        card.style.setProperty('--my', `${(e.clientY - rect.top).toFixed(1)}px`);
      }, { passive: true });
    });
  }

  // --------------------------------------------------------------------------
  // 4. Real-PCM interactive waveform scrubber synced to native <audio>
  // --------------------------------------------------------------------------
  document.querySelectorAll('.track').forEach(track => {
    const audio = track.querySelector('audio');
    const shell = track.querySelector('.wave-shell');
    const canvas = track.querySelector('.wave-canvas');
    const tip = track.querySelector('.wave-tip');
    if (!audio || !canvas || !shell) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const key = sampleKey(audio.getAttribute('src'));
    const peaks = WAVEFORMS[key] || new Array(96).fill(24);
    const count = peaks.length;
    let raf = 0;
    let hoverRatio = -1;
    let dragging = false;

    function getDuration() {
      if (Number.isFinite(audio.duration) && audio.duration > 0) return audio.duration;
      const fallback = parseFloat(track.dataset.duration || '0');
      return Number.isFinite(fallback) ? fallback : 0;
    }

    function render(now) {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (!w || !h) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const pw = Math.round(w * dpr);
      const ph = Math.round(h * dpr);
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const playing = !audio.paused && !audio.ended;
      const dur = getDuration();
      const ratio = dur > 0 ? Math.min(1, Math.max(0, audio.currentTime / dur)) : 0;

      if (playing) {
        const idx = Math.min(count - 1, Math.floor(ratio * count));
        liveVocalEnergy = Math.max(liveVocalEnergy, (peaks[idx] || 0) / 99);
      }

      const padX = 10;
      const innerW = w - padX * 2;
      const step = innerW / count;
      const barW = Math.max(1.8, step * 0.56);
      const midY = h / 2;
      const maxH = h - 14;

      // Subtle center oscilloscope axis
      ctx.fillStyle = 'rgba(255, 255, 255, 0.06)';
      ctx.fillRect(padX, midY - 0.5, innerW, 1);

      for (let i = 0; i < count; i++) {
        const pos = i / (count - 1);
        let amp = peaks[i] / 99;
        if (playing && !reducedMotion) {
          const dist = Math.abs(pos - ratio);
          const near = Math.exp(-dist * dist * 420);
          const jitter = 1 + near * (0.14 + 0.16 * Math.sin(now * 0.018 + i * 0.9));
          amp = Math.min(1, amp * jitter);
        }
        const barH = Math.max(3, amp * maxH);
        const x = padX + i * step + (step - barW) / 2;
        if (ratio > 0 && pos <= ratio) {
          ctx.fillStyle = playing ? (Math.abs(pos - ratio) < 0.025 ? '#9effdd' : '#3df5b8') : '#29c492';
        } else if (hoverRatio >= 0 && pos <= hoverRatio) {
          ctx.fillStyle = 'rgba(123, 255, 210, 0.56)';
        } else {
          ctx.fillStyle = amp > 0.52 ? 'rgba(165, 232, 214, 0.42)' : 'rgba(196, 218, 226, 0.28)';
        }
        roundBar(ctx, x, midY - barH / 2, barW, barH, barW / 2);
      }

      // Hover scrub hairline
      if (hoverRatio >= 0) {
        const hx = padX + hoverRatio * innerW;
        ctx.fillStyle = 'rgba(255, 255, 255, 0.35)';
        ctx.fillRect(hx - 0.5, 4, 1, h - 8);
      }

      // Active vermilion playhead needle
      if (ratio > 0 || playing) {
        const px = padX + ratio * innerW;
        ctx.fillStyle = '#ff5a36';
        roundBar(ctx, px - 1, 3, 2, h - 6, 1);
      }

      if (playing) {
        raf = requestAnimationFrame(render);
      } else {
        raf = 0;
      }
    }

    function ratioFromEvent(e) {
      const rect = shell.getBoundingClientRect();
      const padX = 10;
      return Math.min(1, Math.max(0, (e.clientX - rect.left - padX) / Math.max(1, rect.width - padX * 2)));
    }

    function updateHover(r) {
      hoverRatio = r;
      if (tip) {
        const dur = getDuration();
        tip.textContent = fmtTime(r * dur);
        const clamped = Math.min(88, Math.max(12, r * 100));
        tip.style.left = `${clamped}%`;
      }
      shell.classList.add('is-hover');
      if (!raf) render(performance.now());
    }

    function seekTo(r, autoplay) {
      const dur = getDuration();
      if (Number.isFinite(audio.duration) && audio.duration > 0) {
        audio.currentTime = r * audio.duration;
      } else if (dur > 0) {
        audio.addEventListener('loadedmetadata', () => {
          if (Number.isFinite(audio.duration) && audio.duration > 0) {
            audio.currentTime = r * audio.duration;
          }
        }, { once: true });
      }
      if (autoplay) {
        const p = audio.play();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
      render(performance.now());
    }

    shell.addEventListener('pointerdown', e => {
      dragging = true;
      const r = ratioFromEvent(e);
      updateHover(r);
      seekTo(r, true);
      if (shell.setPointerCapture) shell.setPointerCapture(e.pointerId);
    });
    shell.addEventListener('pointermove', e => {
      const r = ratioFromEvent(e);
      if (dragging) {
        updateHover(r);
        seekTo(r, false);
      } else if (finePointer) {
        updateHover(r);
      }
    });
    shell.addEventListener('pointerup', () => { dragging = false; });
    shell.addEventListener('pointercancel', () => { dragging = false; });
    shell.addEventListener('pointerleave', () => {
      dragging = false;
      hoverRatio = -1;
      shell.classList.remove('is-hover');
      if (!raf) render(performance.now());
    });

    function start() {
      pauseOtherMedia(audio);
      track.classList.add('is-playing');
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(render);
    }
    function stop() {
      track.classList.remove('is-playing');
      cancelAnimationFrame(raf);
      raf = 0;
      render(0);
    }

    audio.addEventListener('play', start);
    audio.addEventListener('pause', stop);
    audio.addEventListener('ended', stop);
    audio.addEventListener('seeked', () => render(performance.now()));
    audio.addEventListener('timeupdate', () => { if (!raf) render(performance.now()); });
    window.addEventListener('resize', () => render(0), { passive: true });
    render(0);
  });

  // --------------------------------------------------------------------------
  // 5. Cinema Showcase Film: chapter selector & reactive ambient halo
  // --------------------------------------------------------------------------
  const cinemaStage = document.querySelector('.cinema-stage');
  const chapterBtns = Array.from(document.querySelectorAll('.chapter-btn'));
  if (reelVideo && cinemaStage) {
    function syncChapters() {
      const t = reelVideo.currentTime || 0;
      let activeIdx = 0;
      chapterBtns.forEach((btn, i) => {
        const start = parseFloat(btn.dataset.time || '0');
        if (t + 0.05 >= start) activeIdx = i;
      });
      chapterBtns.forEach((btn, i) => btn.classList.toggle('is-active', i === activeIdx));
    }
    reelVideo.addEventListener('play', () => {
      pauseOtherMedia(reelVideo);
      cinemaStage.classList.add('is-playing');
    });
    reelVideo.addEventListener('pause', () => cinemaStage.classList.remove('is-playing'));
    reelVideo.addEventListener('ended', () => cinemaStage.classList.remove('is-playing'));
    reelVideo.addEventListener('timeupdate', syncChapters);
    chapterBtns.forEach((btn, idx) => {
      btn.addEventListener('click', () => {
        const target = parseFloat(btn.dataset.time || '0');
        chapterBtns.forEach((b, i) => b.classList.toggle('is-active', i === idx));
        const jump = () => {
          try { reelVideo.currentTime = target; } catch (_) {}
          const p = reelVideo.play();
          if (p && typeof p.catch === 'function') p.catch(() => {});
          syncChapters();
        };
        if (reelVideo.readyState >= 1) jump();
        else {
          reelVideo.addEventListener('loadedmetadata', jump, { once: true });
          reelVideo.load();
        }
      });
    });
    syncChapters();
  }

  // --------------------------------------------------------------------------
  // 6. Scroll reveals & animated benchmark console
  // --------------------------------------------------------------------------
  const revealEls = Array.from(document.querySelectorAll('.reveal'));
  const benchConsole = document.querySelector('.bench-console');

  if (reducedMotion || !('IntersectionObserver' in window)) {
    revealEls.forEach(el => el.classList.add('is-visible'));
    if (benchConsole) benchConsole.classList.add('is-animated');
  } else {
    const revIO = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          revIO.unobserve(entry.target);
        }
      });
    }, { threshold: 0.08, rootMargin: '0px 0px -30px 0px' });
    revealEls.forEach(el => revIO.observe(el));

    if (benchConsole) {
      const benchIO = new IntersectionObserver(entries => {
        if (entries[0].isIntersecting) {
          benchConsole.classList.add('is-animated');
          benchIO.disconnect();
        }
      }, { threshold: 0.15 });
      benchIO.observe(benchConsole);
    }
  }

  // Benchmark tab switching
  const benchTabs = Array.from(document.querySelectorAll('.seg-tab'));
  const benchPanels = Array.from(document.querySelectorAll('.bench-panel'));
  benchTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const id = tab.dataset.panel;
      benchTabs.forEach(t => {
        const on = t === tab;
        t.classList.toggle('is-active', on);
        t.setAttribute('aria-selected', on ? 'true' : 'false');
      });
      benchPanels.forEach(p => p.classList.toggle('is-active', p.dataset.panel === id));
      if (benchConsole && !reducedMotion) {
        benchConsole.classList.remove('is-animated');
        void benchConsole.offsetWidth;
        benchConsole.classList.add('is-animated');
      }
    });
  });

  // --------------------------------------------------------------------------
  // 7. Interactive 4-stage pipeline sync
  // --------------------------------------------------------------------------
  const stageCards = Array.from(document.querySelectorAll('.stage-card'));
  const archNodes = Array.from(document.querySelectorAll('.arch-node'));
  function setStage(idx) {
    stageCards.forEach((c, i) => {
      const on = i === idx;
      c.classList.toggle('is-active', on);
      c.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    archNodes.forEach((n, i) => {
      const on = i === idx;
      n.classList.toggle('is-active', on);
      n.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  stageCards.forEach((c, i) => {
    c.addEventListener('click', () => setStage(i));
    if (finePointer) c.addEventListener('mouseenter', () => setStage(i));
  });
  archNodes.forEach((n, i) => n.addEventListener('click', () => setStage(i)));

  // --------------------------------------------------------------------------
  // 8. Quick-start deploy terminal tabs & one-click copy
  // --------------------------------------------------------------------------
  const termTabs = Array.from(document.querySelectorAll('.term-tab'));
  const termPanes = Array.from(document.querySelectorAll('.term-pane'));
  const copyBtn = document.querySelector('.copy-btn');

  termTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const id = tab.dataset.tab;
      termTabs.forEach(t => {
        const on = t === tab;
        t.classList.toggle('is-active', on);
        t.setAttribute('aria-selected', on ? 'true' : 'false');
      });
      termPanes.forEach(p => p.classList.toggle('is-active', p.dataset.tab === id));
    });
  });

  if (copyBtn) {
    let timer = 0;
    const labelDefault = copyBtn.textContent.trim();
    const labelCopied = copyBtn.dataset.copied || 'Copied';
    copyBtn.addEventListener('click', async () => {
      const active = termPanes.find(p => p.classList.contains('is-active'));
      if (!active) return;
      const text = active.textContent.trim();
      let ok = false;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
          ok = true;
        }
      } catch (_) { /* fall through */ }
      if (!ok) {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        try { ok = document.execCommand('copy'); } catch (_) { ok = false; }
        document.body.removeChild(ta);
      }
      if (ok) {
        copyBtn.textContent = labelCopied;
        copyBtn.classList.add('is-copied');
        clearTimeout(timer);
        timer = setTimeout(() => {
          copyBtn.textContent = labelDefault;
          copyBtn.classList.remove('is-copied');
        }, 1800);
      }
    });
  }
})();
