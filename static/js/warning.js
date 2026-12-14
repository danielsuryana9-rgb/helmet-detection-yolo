(() => {
  let context = null;
  let enabled = true;
  let lastPlayedAt = 0;

  function getContext() {
    if (!context) {
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      if (!AudioContext) return null;
      context = new AudioContext();
    }
    if (context.state === 'suspended') context.resume();
    return context;
  }

  function beep(frequency, startOffset, duration) {
    const ctx = getContext();
    if (!ctx || !enabled) return;
    const oscillator = ctx.createOscillator();
    const gain = ctx.createGain();
    const start = ctx.currentTime + startOffset;

    oscillator.type = 'square';
    oscillator.frequency.setValueAtTime(frequency, start);
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(0.18, start + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
    oscillator.connect(gain);
    gain.connect(ctx.destination);
    oscillator.start(start);
    oscillator.stop(start + duration);
  }

  function play() {
    const now = Date.now();
    if (!enabled || now - lastPlayedAt < 2500) return;
    lastPlayedAt = now;
    beep(880, 0, 0.18);
    beep(660, 0.22, 0.18);
  }

  function updateToggle(button) {
    button.classList.toggle('btn-warning', enabled);
    button.classList.toggle('btn-outline-secondary', !enabled);
    button.textContent = enabled ? 'Suara: Aktif' : 'Suara: Mati';
    button.setAttribute('aria-pressed', String(enabled));
  }

  document.addEventListener('DOMContentLoaded', () => {
    let button = document.getElementById('soundToggle');
    if (!button) {
      button = document.createElement('button');
      button.id = 'soundToggle';
      button.type = 'button';
      button.className = 'btn btn-sm ms-md-3 mt-2 mt-md-0';
      const navCollapse = document.getElementById('nav');
      if (navCollapse) navCollapse.appendChild(button);
      else document.body.appendChild(button);
    }
    updateToggle(button);
    button.addEventListener('click', () => {
      enabled = !enabled;
      updateToggle(button);
      if (enabled) play();
    });
  });

  document.addEventListener('pointerdown', () => getContext(), { once: true });

  window.HelmetWarning = { play, enable: () => { enabled = true; getContext(); } };
})();
