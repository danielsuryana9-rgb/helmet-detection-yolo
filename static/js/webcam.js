// Webcam: browser mengambil frame, server (YOLO) mendeteksi, hasil digambar di canvas.
(() => {
  const video = document.getElementById('video');
  const overlay = document.getElementById('overlay');
  const octx = overlay.getContext('2d');
  const grab = document.createElement('canvas');
  const gctx = grab.getContext('2d');
  const $ = (id) => document.getElementById(id);
  const conf = $('conf');
  let stream = null, running = false;

  conf.addEventListener('input', () => $('confVal').textContent = Number(conf.value).toFixed(2));

  function showError(msg) {
    const e = $('err'); e.textContent = msg; e.classList.toggle('d-none', !msg);
  }

  function drawBoxes(data) {
    overlay.width = data.width; overlay.height = data.height;
    octx.clearRect(0, 0, overlay.width, overlay.height);
    const lw = Math.max(3, data.width / 200), fs = Math.max(14, data.width / 38);
    octx.font = `700 ${fs}px sans-serif`; octx.textBaseline = 'top';
    for (const d of data.detections) {
      const [x1, y1, x2, y2] = d.box;
      const color = d.without ? '#d7263d' : '#1b9e5a';
      octx.strokeStyle = color; octx.lineWidth = lw;
      octx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const text = `${d.label} ${d.confidence.toFixed(2)}`;
      const tw = octx.measureText(text).width + 10;
      const ty = Math.max(0, y1 - fs - 6);
      octx.fillStyle = color; octx.fillRect(x1, ty, tw, fs + 6);
      octx.fillStyle = '#fff'; octx.fillText(text, x1 + 5, ty + 3);
    }
  }

  async function loop() {
    while (running) {
      if (video.videoWidth) {
        const w = Math.min(640, video.videoWidth);
        const h = Math.round(video.videoHeight * w / video.videoWidth);
        grab.width = w; grab.height = h;
        gctx.drawImage(video, 0, 0, w, h);
        const blob = await new Promise(r => grab.toBlob(r, 'image/jpeg', 0.7));
        const fd = new FormData();
        fd.append('frame', blob, 'frame.jpg');
        fd.append('conf', conf.value);
        try {
          const res = await fetch('/api/detect_frame', { method: 'POST', body: fd });
          const data = await res.json();
          if (!res.ok) { showError(data.error || 'Gagal mendeteksi.'); stop(); return; }
          showError('');
          drawBoxes(data);
          $('nOk').textContent = data.counts.with_helmet;
          $('nBad').textContent = data.counts.without_helmet;
          $('info').textContent = `Waktu deteksi: ${data.ms} ms per frame`;
          if (data.counts.without_helmet > 0) {
            window.HelmetWarning?.play();
          }
        } catch (e) {
          showError('Tidak bisa terhubung ke server.'); stop(); return;
        }
      }
      await new Promise(r => setTimeout(r, 30));
    }
  }

  async function start() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
    } catch (e) {
      showError('Kamera tidak bisa dibuka. Izinkan akses kamera di browser, dan buka lewat http://127.0.0.1:5000.');
      return;
    }
    video.srcObject = stream;
    running = true;
    $('btnStart').disabled = true; $('btnStop').disabled = false;
    $('info').textContent = 'Kamera menyala.';
    loop();
  }

  function stop() {
    running = false;
    if (stream) stream.getTracks().forEach(t => t.stop());
    video.srcObject = null;
    octx.clearRect(0, 0, overlay.width, overlay.height);
    $('btnStart').disabled = false; $('btnStop').disabled = true;
    $('nOk').textContent = 0; $('nBad').textContent = 0;
    $('info').textContent = 'Kamera mati.';
  }

  $('btnStart').addEventListener('click', start);
  $('btnStop').addEventListener('click', stop);
})();
