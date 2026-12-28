// 动画：首页星系、文章页的风（浅色）和星空（深色）、首页标题、深浅色切换。删掉 _config.yml 里引用它的那一项即可还原。
(() => {
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const wrap = document.querySelector(".wrap");
  const slides = document.querySelector(".wrap .slides");
  const reveal = slides && slides.parentElement; // 首页才有；reveal 类名是后来才加上的
  if (!wrap) return;

  // 风：粒子沿缓慢变化的流场走，鼠标经过时被带偏
  const canvas = document.createElement("canvas");
  canvas.id = "wind";
  canvas.setAttribute("aria-hidden", "true");
  wrap.prepend(canvas);
  const g = canvas.getContext("2d");

  // 星空：远处的星星原地闪，近处的星系绕着屏幕中心转，鼠标改变视角，翻页时加速
  const tints = ["#fff6e4", "#ffd9a0", "#bfe9e2", "#8fc9d8", "#ffffff"].map((c) => {
    const s = document.createElement("canvas"), k = s.getContext("2d");
    s.width = s.height = 32;
    const glow = k.createRadialGradient(16, 16, 0, 16, 16, 16);
    glow.addColorStop(0, "#fff");
    glow.addColorStop(0.14, c);
    glow.addColorStop(0.34, c + "38");
    glow.addColorStop(1, c + "00");
    k.fillStyle = glow;
    k.fillRect(0, 0, 32, 32);
    return s;
  });
  const pick = (a) => a[Math.floor(Math.random() * a.length)];
  const bell = () => Math.random() + Math.random() + Math.random() - 1.5;
  const view = { x: 0, y: 0, tx: 0, ty: 0, spin: 0, boost: 0 };
  let far = [], disc = [], comet = null, nextComet = 2500;
  const makeSky = () => {
    far = Array.from({ length: Math.round((w * h) / 3600) }, () => ({
      x: Math.random(), y: Math.random(), s: 1.6 + Math.random() ** 4 * 6, p: Math.random() * 6.3, q: 0.0006 + Math.random() * 0.0016, c: pick(tints),
    }));
    disc = !reveal ? [] : Array.from({ length: w < 700 ? 900 : 1900 }, (_, i) => {
      const r = 0.4 + Math.random() ** 1.3 * 0.95;
      const dust = i % 5 === 0;
      return {
        r, a: (i % 2) * Math.PI + Math.log(r) * 3.4 + bell() * (dust ? 2.4 : 0.62), y: bell() * 0.045,
        s: 1.8 + Math.random() ** 5 * 8, o: 0.35 + Math.random() * 0.65, c: r < 0.62 ? pick(tints.slice(0, 2)) : pick(tints.slice(2)),
      };
    });
  };
  const sky = (t, dt, fade) => {
    view.x += (view.tx - view.x) * 0.05;
    view.y += (view.ty - view.y) * 0.05;
    view.boost *= 0.955;
    view.spin += dt * (0.00006 + view.boost * 0.0011);
    g.globalCompositeOperation = "lighter";
    for (const d of far) {
      g.globalAlpha = fade * (0.35 + 0.4 * Math.sin(t * d.q + d.p));
      if (g.globalAlpha > 0.01) g.drawImage(d.c, d.x * w - view.x * 14 - d.s, d.y * h - view.y * 14 - d.s, d.s * 2, d.s * 2);
    }
    if (disc.length) {
      const size = Math.hypot(w, h) * 0.52, tilt = 1.12 + view.y * 0.22, roll = -0.3 + view.x * 0.12;
      const ct = Math.cos(tilt), st = Math.sin(tilt), cr = Math.cos(roll), sr = Math.sin(roll);
      for (const d of disc) {
        const a = d.a + view.spin, x0 = Math.cos(a) * d.r, z0 = Math.sin(a) * d.r;
        const y0 = d.y * st - z0 * ct, depth = 2.4 / (2.4 + z0 * st);
        const x = w / 2 + (x0 * cr - y0 * sr) * size * depth, y = h / 2 + (x0 * sr + y0 * cr) * size * depth;
        if (x < -20 || x > w + 20 || y < -20 || y > h + 20) continue;
        const s = d.s * depth * depth;
        g.globalAlpha = fade * Math.min(1, d.o * depth);
        g.drawImage(d.c, x - s, y - s, s * 2, s * 2);
      }
    }
    if (!comet && t > nextComet) comet = { x: w * (0.3 + Math.random() * 0.7), y: h * Math.random() * 0.35, n: 0 };
    if (comet) {
      comet.n += dt / 900;
      const go = comet.n * w * 0.42, x = comet.x - go, y = comet.y + go * 0.42, tail = g.createLinearGradient(x, y, x + 150, y - 63);
      tail.addColorStop(0, "#fff6e4");
      tail.addColorStop(1, "#8fc9d800");
      g.globalAlpha = fade * Math.sin(Math.min(1, comet.n) * Math.PI);
      g.strokeStyle = tail;
      g.lineWidth = 1.6;
      g.beginPath();
      g.moveTo(x, y);
      g.lineTo(x + 150, y - 63);
      g.stroke();
      if (comet.n >= 1) { comet = null; nextComet = t + 4000 + Math.random() * 6000; }
    }
    g.globalCompositeOperation = "source-over";
  };
  if (reveal) reveal.addEventListener("slidechanged", () => { view.boost = 1; });

  // 不蒜子偶尔拿不到结果，它自己不会重试；3 秒后还在转圈就重新取，最多 4 次
  const counters = ["page_pv", "site_pv", "site_uv"].map((id) => [id, document.getElementById(`busuanzi_value_${id}`)]).filter(([, el]) => el);
  const recount = (left) => {
    if (!left || !counters.some(([, el]) => el.querySelector(".fa-spinner"))) return;
    const name = `recount${left}`, tag = document.createElement("script");
    window[name] = (data) => counters.forEach(([id, el]) => { if (data[id] != null) el.textContent = data[id]; });
    tag.src = `https://busuanzi.ibruce.info/busuanzi?jsonpCallback=${name}`;
    document.head.append(tag);
    setTimeout(recount, 4000, left - 1);
  };
  setTimeout(recount, 3000, 4);

  // 侧边栏的「星空」：五声音阶的长音加随机铃声，现场合成，每响一声星系转快一点
  const song = document.querySelector(".star-song");
  // 网易云在大陆以外没有这首歌的音源；能连上 YouTube 就改放米津玄師官方频道的原曲
  const netease = document.querySelector(".music iframe");
  if (netease) {
    const probe = new Image();
    probe.onload = () => {
      const loser = document.createElement("button");
      loser.type = "button";
      loser.className = "star-song loser-song";
      loser.innerHTML = '<i class="fa-solid fa-play fa-fw"></i> LOSER <small>米津玄師</small>';
      loser.setAttribute("aria-pressed", "false");
      let video;
      loser.addEventListener("click", () => {
        const on = !video;
        if (on) {
          if (song && song.getAttribute("aria-pressed") === "true") song.click();
          video = document.createElement("iframe");
          video.className = "loser-video";
          video.title = "米津玄師 LOSER（YouTube 官方频道）";
          video.allow = "autoplay; encrypted-media; fullscreen";
          video.referrerPolicy = "strict-origin-when-cross-origin";
          video.src = "https://www.youtube.com/embed/Dx_fKPBPYUI?autoplay=1&playsinline=1&rel=0";
          loser.after(video);
        } else {
          video.remove();
          video = null;
        }
        loser.setAttribute("aria-pressed", on);
        loser.querySelector("i").className = `fa-solid fa-${on ? "stop" : "play"} fa-fw`;
      });
      netease.replaceWith(loser);
    };
    probe.src = "https://i.ytimg.com/vi/Dx_fKPBPYUI/default.jpg";
  }
  if (song && window.AudioContext) {
    song.hidden = false;
    let ac, out, echo, timer;
    const scale = [0, 2, 4, 7, 9], roots = [130.81, 110, 146.83, 98];
    const tone = (freq, at, attack, hold, level, to, type) => {
      const o = ac.createOscillator(), v = ac.createGain();
      o.type = type;
      o.frequency.value = freq;
      v.gain.setValueAtTime(0, at);
      v.gain.linearRampToValueAtTime(level, at + attack);
      v.gain.exponentialRampToValueAtTime(0.0001, at + attack + hold);
      o.connect(v).connect(to);
      o.start(at);
      o.stop(at + attack + hold + 0.1);
    };
    const build = () => {
      ac = new AudioContext();
      out = ac.createGain();
      out.gain.value = 0;
      out.connect(ac.destination);
      echo = ac.createDelay(2);
      echo.delayTime.value = 0.62;
      const back = ac.createGain(), soft = ac.createBiquadFilter();
      back.gain.value = 0.52;
      soft.frequency.value = 1900;
      echo.connect(soft).connect(back).connect(echo);
      soft.connect(out);
    };
    let n = 0;
    const step = () => {
      const now = ac.currentTime + 0.05, root = roots[Math.floor(n / 16) % roots.length];
      if (n % 16 === 0) for (const [k, d] of [[1, 0], [1.5, 0.4], [2.005, 0.8]]) tone(root * k, now + d, 4, 9, 0.055, out, "triangle");
      if (n % 16 === 0 || Math.random() < 0.55) {
        const f = root * 4 * 2 ** ((pick(scale) + 12 * (Math.random() < 0.3)) / 12);
        tone(f, now, 0.012, 2.6, 0.07, out, "sine");
        tone(f, now, 0.012, 2.2, 0.05, echo, "sine");
        view.boost = Math.max(view.boost, 0.28);
      }
      n++;
    };
    song.addEventListener("click", () => {
      const on = song.getAttribute("aria-pressed") !== "true";
      const loser = document.querySelector('.loser-song[aria-pressed="true"]');
      if (on && loser) loser.click();
      song.setAttribute("aria-pressed", on);
      song.querySelector("i").className = `fa-solid fa-${on ? "pause" : "play"} fa-fw`;
      if (!ac) build();
      clearInterval(timer);
      out.gain.cancelScheduledValues(ac.currentTime);
      out.gain.setTargetAtTime(on ? 0.9 : 0, ac.currentTime, on ? 0.6 : 0.25);
      if (on) { ac.resume(); step(); timer = setInterval(step, 750); }
      else timer = setTimeout(() => ac.suspend(), 1500);
    });
  }

  const mouse = { x: -999, y: -999, vx: 0, vy: 0 };
  let w, h, dots, last = 0, frame = 0;
  const spawn = (d, anywhere) => {
    d.x = anywhere ? Math.random() * w : -20 - Math.random() * 80;
    d.y = Math.random() * h;
    d.s = 0.6 + Math.random() * 1.3;
    d.trail = [];
    return d;
  };
  const resize = () => {
    const r = Math.min(devicePixelRatio || 1, 2);
    w = innerWidth;
    h = innerHeight;
    canvas.width = w * r;
    canvas.height = h * r;
    g.setTransform(r, 0, 0, r, 0, 0);
    dots = Array.from({ length: Math.min(60, Math.round((w * h) / 16000)) }, () => spawn({}, true));
    makeSky();
    if (still.matches) draw(0);
  };
  const draw = (t) => {
    if (!still.matches) frame = requestAnimationFrame(draw);
    const dark = document.body.classList.contains("dark-mode"), night = reveal || dark, dt = Math.min(60, t - last);
    if (!night && dt < 30) return;
    last = t;
    g.clearRect(0, 0, w, h);
    const fade = reveal ? 1 : Math.max(0, 1 - scrollY / (h * 0.7));
    if (!fade) return;
    if (night) return sky(t, dt, fade);
    g.strokeStyle = "#2c6e68";
    g.lineCap = "round";
    for (const d of dots) {
      const a = Math.sin(d.x * 0.0032 + t * 0.00013) * 0.55 + Math.cos(d.y * 0.0058 - t * 0.0001) * 0.5;
      const dx = d.x - mouse.x, dy = d.y - mouse.y;
      const pull = Math.exp(-(dx * dx + dy * dy) / 16000);
      d.x += Math.cos(a) * d.s * 1.7 + mouse.vx * pull * 0.35;
      d.y += Math.sin(a) * d.s * 1.7 + mouse.vy * pull * 0.35;
      d.trail.push(d.x, d.y);
      if (d.trail.length > 44) d.trail.splice(0, 2);
      if (d.x > w + 60 || d.y < -60 || d.y > h + 60) { spawn(d, false); continue; }
      g.globalAlpha = fade * 0.16 * (d.s / 1.9);
      g.lineWidth = d.s * 0.8;
      g.beginPath();
      for (let i = 0; i < d.trail.length; i += 2) g.lineTo(d.trail[i], d.trail[i + 1]);
      g.stroke();
    }
    mouse.vx *= 0.92;
    mouse.vy *= 0.92;
  };
  const play = () => {
    cancelAnimationFrame(frame);
    if (!document.hidden) frame = requestAnimationFrame(draw);
  };
  addEventListener("resize", resize);
  addEventListener("pointermove", (e) => {
    mouse.vx = Math.max(-14, Math.min(14, e.movementX));
    mouse.vy = Math.max(-14, Math.min(14, e.movementY));
    mouse.x = e.clientX;
    mouse.y = e.clientY;
    view.tx = (e.clientX / w) * 2 - 1;
    view.ty = (e.clientY / h) * 2 - 1;
  }, { passive: true });
  document.addEventListener("visibilitychange", play);
  resize();
  if (still.matches) return;
  play();

  // 首页标题逐字被风吹进来
  if (reveal) {
    const blow = () => {
      const title = reveal.querySelector(".slides h1");
      if (!title || title.dataset.blown) return !!title;
      const text = title.textContent.trim();
      title.dataset.blown = "1";
      title.setAttribute("aria-label", text);
      title.replaceChildren(...[...text].map((c, i) => {
        const s = document.createElement("span");
        s.className = "blow";
        s.style.setProperty("--i", i);
        s.setAttribute("aria-hidden", "true");
        s.textContent = c;
        return s;
      }));
      return true;
    };
    if (!blow()) {
      const watch = new MutationObserver(() => blow() && watch.disconnect());
      watch.observe(reveal, { childList: true, subtree: true });
    }
  }

  // 深浅色从按钮处一圈铺开
  let passing = false;
  document.addEventListener("click", (e) => {
    const button = e.target.closest && e.target.closest(".dark-mode-toggle");
    if (!button || passing || !document.startViewTransition) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    const b = button.getBoundingClientRect(), root = document.documentElement;
    const x = b.left + b.width / 2, y = b.top + b.height / 2;
    root.style.setProperty("--wx", x + "px");
    root.style.setProperty("--wy", y + "px");
    root.style.setProperty("--wr", Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y)) + "px");
    root.classList.add("theme-wipe");
    const change = document.startViewTransition(() => {
      passing = true;
      button.click();
      passing = false;
    });
    change.finished.finally(() => root.classList.remove("theme-wipe"));
  }, true);
})();
