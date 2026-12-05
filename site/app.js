// Progressive-enhancement waveform visualizer synced cleanly to native <audio> progress.
// Zero AudioContext hijacking: never intercepts or alters native media playback.
(function () {
  const tracks = document.querySelectorAll('.track');
  if (!tracks.length) return;

  function seedBars(seed, count) {
    const bars = [];
    let x = seed | 0;
    for (let i = 0; i < count; i++) {
      x = (Math.imul(x, 1664525) + 1013904223) | 0;
      const rand = ((x >>> 0) / 4294967295);
      const envelope = 0.25 + 0.75 * Math.sin((Math.PI * (i + 0.5)) / count);
      const phrase = 0.65 + 0.35 * Math.sin(i * 0.45 + seed);
      bars.push(Math.max(0.14, Math.min(1, (0.28 + rand * 0.72) * envelope * phrase)));
    }
    return bars;
  }

  tracks.forEach((track, idx) => {
    const audio = track.querySelector('audio');
    const canvas = track.querySelector('.wave-canvas');
    if (!audio || !canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const count = 48;
    const base = seedBars(137 + idx * 97, count);
    let raf = 0;

    function render(now) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w === 0 || h === 0) return;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const playing = !audio.paused && !audio.ended;
      const ratio = Number.isFinite(audio.duration) && audio.duration > 0
        ? Math.min(1, audio.currentTime / audio.duration)
        : 0;

      const padX = 8;
      const step = (w - padX * 2) / count;
      const barW = Math.max(2, step * 0.56);
      const midY = h / 2;

      for (let i = 0; i < count; i++) {
        const pos = i / count;
        let amp = base[i];
        if (playing) {
          const pulse = 0.82 + 0.28 * Math.sin(now * 0.011 + i * 0.7);
          amp = Math.min(1, amp * pulse);
        }
        const barH = Math.max(3, amp * (h - 10));
        const x = padX + i * step;
        if (pos <= ratio && ratio > 0) {
          ctx.fillStyle = playing ? '#1f7a5c' : '#35886b';
        } else if (playing && Math.abs(pos - ratio) < 0.04) {
          ctx.fillStyle = '#f25c38';
        } else {
          ctx.fillStyle = '#c4d2cb';
        }
        ctx.fillRect(x, midY - barH / 2, barW, barH);
      }

      if (playing) {
        raf = requestAnimationFrame(render);
      }
    }

    function start() {
      // Pause sibling tracks so listening stays crisp
      tracks.forEach(other => {
        if (other !== track) {
          const a = other.querySelector('audio');
          if (a && !a.paused) a.pause();
        }
      });
      track.classList.add('is-playing');
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(render);
    }

    function stop() {
      track.classList.remove('is-playing');
      cancelAnimationFrame(raf);
      render(0);
    }

    audio.addEventListener('play', start);
    audio.addEventListener('pause', stop);
    audio.addEventListener('ended', stop);
    audio.addEventListener('seeked', () => render(performance.now()));
    window.addEventListener('resize', () => render(0));
    render(0);
  });
})();
