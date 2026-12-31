/* Recognition engine, taken from live.html. It needs the element ids used on translator.html. */
    import { HandLandmarker, FilesetResolver, DrawingUtils } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

    // ---------- Settings you can tune ----------
    const T = 30, F = 130;        // must match extract_sequences.py and train_seq.html
    // Letters (favor speed)
    const LETTER_AVG = 6;         // average the letter probabilities over the last N frames
    const LETTER_HOLD = 8;        // frames the averaged answer must stay the same
    const LETTER_CONF = 0.85;     // averaged confidence needed
    const LETTER_MARGIN = 0.30;   // best answer must beat the second best by this much
    // Words (favor precision)
    const WORD_CONF = 0.70;       // confidence needed
    const WORD_MARGIN = 0.25;     // best answer must beat the second best by this much
    // Hand state. Motion is measured in hand sizes per frame (wrist and fingertips).
    const MOVE_ON = 0.045;        // above this the hand counts as MOVING
    const MOVE_OFF = 0.025;       // below this for END_STILL frames the sign has ended
    const END_STILL = 6;          // frames of low motion (measured over the last 4 frames) that end a sign
    const ENTRY_SKIP = 8;         // frames ignored while the hand settles into view
    const MIN_RUN = 12;           // fewest frames with a hand before a word is guessed
    const MAX_BUF = 120;          // about 4 seconds of frames
    const MAX_GAP = 10;           // frames without a hand that are tolerated inside one sign
    const PREVIEW_EVERY = 6;      // show a word preview every N frames while moving (never typed)
    const DONT_MERGE = [];        // words whose dataset versions must stay apart, e.g. ["MOTHER"] (an FSL signer decides)
    const NUMBER_ALIASES = { O: "0", V: "2", W: "6" };
    const NUMBER_WORDS = { ZERO: "0", ONE: "1", TWO: "2", THREE: "3", FOUR: "4", FIVE: "5", SIX: "6", SEVEN: "7", EIGHT: "8", NINE: "9", TEN: "10" };

    const $ = (id) => document.getElementById(id);
    const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
    const statusEl = $("status"), predEl = $("pred"), barFill = $("barfill"), textEl = $("text");
    const wordEl = $("wordguess"), motionEl = $("motion"), autoEl = $("auto"), voiceSel = $("voice");
    const modeEl = $("mode"), recog = $("recog");
    const letterOn = () => recog.value !== "words";
    const wordOn = () => recog.value !== "letters";
    const drawing = new DrawingUtils(ctx);

    let landmarker = null, lastVideoTime = -1;
    let letterModel = null, wordModel = null, letterLabels = [], wordLabels = [];
    let text = "";
    let cand = null, hold = 0, locked = false;                       // letters
    let buf = [], gap = 0, frameNo = 0, wordCand = null, wordCount = 0;  // words
    let wordLocked = false, letterInRun = false, runCount = 0;
    let state = "IDLE", stillCount = 0, segN0 = 0;
    const letterProbs = [];
    let wordNames = [], wordGroup = [];

    function displayLabel(l) {
      return (modeEl.value === "numbers" && NUMBER_ALIASES[l]) ? NUMBER_ALIASES[l] : l;
    }

    // ---------- Text and speech ----------
    let voices = [];
    function loadVoices() {
      voices = speechSynthesis.getVoices().filter(v => /^en/i.test(v.lang));
      voiceSel.innerHTML = voices.map((v, i) => `<option value="${i}">${v.name} (${v.lang})</option>`).join("");
    }
    speechSynthesis.onvoiceschanged = loadVoices;
    loadVoices();
    function speak(str) {
      if (!str.trim()) return;
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(str);
      u.lang = "en-US";
      u.onstart = () => $("speak").classList.add("on");
      u.onend = u.onerror = () => $("speak").classList.remove("on");
      const v = voices[Number(voiceSel.value)];
      if (v) { u.voice = v; u.lang = v.lang; }
      speechSynthesis.speak(u);
    }
    function renderText() { textEl.textContent = text || "(your text appears here)"; }
    function addLetter(l, info) { text += l; renderText(); if (autoEl.checked) speak(l); onOutput((info && info.kind) || "letter", l, info); }
    function addWord(label, info) {
      info = Object.assign({}, info || {}, { kind: "word" });
      if (modeEl.value === "numbers" && NUMBER_WORDS[label]) { addLetter(NUMBER_WORDS[label], info); return; }
      if (label.length === 1) { addLetter(label, info); return; }      // single letters such as J and Z
      const w = label.toLowerCase();
      if (text && !text.endsWith(" ")) text += " ";
      text += w + " ";
      renderText();
      if (autoEl.checked) speak(w);
      onOutput("word", label, info);
    }
    $("space").onclick = () => { text += " "; renderText(); };
    $("back").onclick = () => { text = text.slice(0, -1); renderText(); };
    $("clear").onclick = () => { text = ""; renderText(); };
    $("speak").onclick = () => speak(text);

    // ---------- Features: same maths as extract_sequences.py ----------
    function handVec(lm) {
      const w = lm[0];
      const p = lm.map(q => [q.x - w.x, q.y - w.y, q.z - w.z]);
      let max = 0;
      for (const a of p) max = Math.max(max, Math.hypot(a[0], a[1], a[2]));
      if (!max) max = 1;
      return p.flat().map(x => x / max);
    }
    const TIPS = [0, 4, 8, 12, 16, 20];   // wrist and the five fingertips
    function frameVec(res) {
      const v = new Float32Array(F), used = [false, false], tip = [null, null], size = [1, 1];
      const hs = res.handednesses || res.handedness || [];
      res.landmarks.forEach((lm, i) => {
        let slot = (hs[i] && hs[i][0] && hs[i][0].categoryName === "Left") ? 0 : 1;
        if (used[slot]) { slot = 1 - slot; if (used[slot]) return; }
        used[slot] = true;
        v.set(handVec(lm), slot * 63);
        v[126 + slot * 2] = lm[0].x;
        v[127 + slot * 2] = lm[0].y;
        tip[slot] = TIPS.map(j => [lm[j].x, lm[j].y]);
        size[slot] = Math.max(1e-6, ...lm.map(q => Math.hypot(q.x - lm[0].x, q.y - lm[0].y)));
      });
      return { v, has: used[0] || used[1], used, tip, size };
    }

    // average movement of wrist and fingertips per frame, in hand sizes, over the last n frames
    function motion(n) {
      const k = Math.min(n, buf.length - 1);
      let sum = 0, cnt = 0;
      for (let i = buf.length - k; i < buf.length; i++) {
        const a = buf[i - 1], b = buf[i];
        if (b.n < ENTRY_SKIP) continue;
        for (let s = 0; s < 2; s++) {
          if (a.used[s] && b.used[s]) {
            let d = 0;
            for (let j = 0; j < TIPS.length; j++) d += Math.hypot(b.tip[s][j][0] - a.tip[s][j][0], b.tip[s][j][1] - a.tip[s][j][1]);
            sum += d / TIPS.length / ((a.size[s] + b.size[s]) / 2);
            cnt++;
          }
        }
      }
      return cnt ? sum / cnt : 0;
    }

    // ---------- Models ----------
    function second(p, b) { let m = 0; for (let i = 0; i < p.length; i++) if (i !== b && p[i] > m) m = p[i]; return m; }
    function argmax(p) { let b = 0; for (let i = 1; i < p.length; i++) if (p[i] > p[b]) b = i; return b; }
    function predictLetter(hv) {
      const x = tf.tensor2d([Array.from(hv)]);
      const o = letterModel.predict(x), p = o.dataSync();
      const b = argmax(p), r = { label: letterLabels[b], conf: p[b], margin: p[b] - second(p, b), probs: Array.from(p) };
      x.dispose(); o.dispose();
      return r;
    }
    // Classes look like "MOTHER|fsl105". Classes with the same word are added together.
    function buildGroups() {
      wordNames = []; wordGroup = [];
      const idx = {};
      wordLabels.forEach(l => {
        const parts = l.split("|"), name = parts[0], src = parts[1];
        const key = (src && DONT_MERGE.includes(name)) ? name + " (" + src + ")" : name;
        if (!(key in idx)) { idx[key] = wordNames.length; wordNames.push(key); }
        wordGroup.push(idx[key]);
      });
    }
    // Same steps as training: cut to the part with a hand, then pick T evenly spaced frames
    function predictWord(frames) {
      let a = 0, b = frames.length - 1;
      while (a <= b && !frames[a].has) a++;
      while (b >= a && !frames[b].has) b--;
      if (b - a + 1 < MIN_RUN) return null;
      const seg = frames.slice(a, b + 1), x = new Float32Array(T * F);
      for (let i = 0; i < T; i++) x.set(seg[Math.round(i * (seg.length - 1) / (T - 1))].v, i * F);
      const t = tf.tensor3d(x, [1, T, F]);
      const o = wordModel.predict(t), raw = o.dataSync();
      const p = new Float32Array(wordNames.length);
      for (let i = 0; i < raw.length; i++) p[wordGroup[i]] += raw[i];
      // Never output number words, or signs switched off in Team > My signs
      const off = JSON.parse(localStorage.getItem("fsl-removed") || "{}");
      wordNames.forEach((n, i) => {
        if (/^(ZERO|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)$/i.test(n) || off["move:" + n]) p[i] = 0;
      });
      const k = argmax(p);
      const top = Array.from(p, (c, i) => [i, c]).sort((u, w) => w[1] - u[1]).slice(0, 3)
        .map(([i, c]) => wordNames[i].toLowerCase() + " " + (c * 100).toFixed(0) + "%").join("  |  ");
      const r = { label: wordNames[k], conf: p[k], top, margin: p[k] - second(p, k) };
      t.dispose(); o.dispose();
      return r;
    }

    function resetLetters() { cand = null; hold = 0; locked = false; letterProbs.length = 0; barFill.style.width = "0%"; }
    const isNone = (l) => /^\(?none\)?$/i.test(l);

    // A moving segment has ended: classify it ONCE (no early typing from partial signs)
    function finishSegment(trimTail) {
      if (!wordOn() || !wordModel || wordLocked) return;
      let seg = buf.filter(f => f.n >= segN0);
      if (trimTail) seg = seg.slice(0, Math.max(0, seg.length - trimTail));
      const r = predictWord(seg);
      if (!r) return;
      wordEl.textContent = "Word: " + r.top;
      if (isNone(r.label)) wordEl.textContent += "   (no sign, ignored)";
      else if (r.conf >= WORD_CONF && r.margin >= WORD_MARGIN) { addWord(r.label, r); wordLocked = true; resetLetters(); }
      else wordEl.textContent += "   (not sure, ignored)";
    }

    function endRun() {
      if (state === "MOVING") finishSegment(0);
      buf = []; gap = 0; runCount = 0; stillCount = 0; wordLocked = false; state = "IDLE";
      resetLetters();
      predEl.textContent = "-"; motionEl.textContent = "State: IDLE";
      evHandGone();
    }

    // STATIC hand: average the letter probabilities over a few frames, then commit
    function letterStep(v, used) {
      if (!letterOn() || !letterModel || wordLocked) { predEl.textContent = "-"; return; }
      const r = predictLetter(used[1] ? v.subarray(63, 126) : v.subarray(0, 63));
      letterProbs.push(r.probs);
      if (letterProbs.length > LETTER_AVG) letterProbs.shift();
      if (letterProbs.length < LETTER_AVG) return;
      const avg = letterProbs[0].map((_, i) => letterProbs.reduce((s, q) => s + q[i], 0) / letterProbs.length);
      // Numbers mode: only number shapes and recorded digits. Letters mode: no digits.
      const numbers = modeEl.value === "numbers";
      avg.forEach((_, i) => {
        const l = letterLabels[i], digit = /^\d+$/.test(l);
        if (numbers ? !(digit || NUMBER_ALIASES[l]) : digit) avg[i] = 0;
      });
      const b = argmax(avg), conf = avg[b], margin = conf - second(avg, b);
      if (conf >= LETTER_CONF && margin >= LETTER_MARGIN) {
        const label = letterLabels[b];
        predEl.textContent = displayLabel(label) + "  (" + (conf * 100).toFixed(0) + "%)";
        if (label === cand) hold++; else { cand = label; hold = 1; locked = false; }
        if (!locked && hold >= LETTER_HOLD) { addLetter(displayLabel(label), { kind: "letter", conf, margin, top: label }); locked = true; }
        barFill.style.width = (locked ? 100 : Math.min(100, hold / LETTER_HOLD * 100)) + "%";
      } else {
        predEl.textContent = "?  (not sure)";
        cand = null; hold = 0; locked = false; barFill.style.width = "0%";
      }
    }

    function onFrame(res) {
      const { v, has, used, tip, size } = frameVec(res);
      evFrame(has);
      if (has) {
        if (!buf.length) { wordEl.textContent = ""; state = "ENTERING"; }
        gap = 0;
        buf.push({ v, has, used, tip, size, n: runCount++ });
      } else if (buf.length) {
        gap++;
        if (gap > MAX_GAP) { endRun(); return; }
        buf.push({ v, has: false, used, tip, size, n: runCount++ });
      } else {
        return;
      }
      if (buf.length > MAX_BUF) buf.shift();
      frameNo++;
      if (!has) return;

      // hand state with hysteresis: ENTERING -> STATIC <-> MOVING
      const lastN = buf[buf.length - 1].n, m = motion(6), mEnd = motion(4);
      if (state === "ENTERING" && lastN >= ENTRY_SKIP) state = "STATIC";
      if (state === "STATIC" && m > MOVE_ON) {
        state = "MOVING"; stillCount = 0; wordLocked = false; segN0 = Math.max(0, lastN - 10); resetLetters();
      } else if (state === "MOVING") {
        if (mEnd < MOVE_OFF) {
          if (++stillCount >= END_STILL) { finishSegment(END_STILL - 2); state = "STATIC"; stillCount = 0; }
        } else stillCount = 0;
      }
      motionEl.textContent = "State: " + state + "  |  motion " + m.toFixed(3) +
        "  |  slots  L:" + (used[0] ? "yes" : "no") + "  R:" + (used[1] ? "yes" : "no");

      if (state === "STATIC") letterStep(v, used);
      else { resetLetters(); predEl.textContent = state === "MOVING" ? "..." : "-"; }

      if (state === "MOVING" && wordOn() && wordModel && frameNo % PREVIEW_EVERY === 0) {
        const r = predictWord(buf.filter(f => f.n >= segN0));
        if (r) wordEl.textContent = "Preview: " + r.top;
      }
    }

    // ---------- Start ----------
    async function init() {
      try {
        statusEl.textContent = "Loading models ...";
        try {
          letterModel = await tf.loadLayersModel("indexeddb://fsl-model");
          letterLabels = JSON.parse(localStorage.getItem("fsl-labels") || "[]");
        } catch (e) { letterModel = null; }
        try {
          wordModel = await tf.loadLayersModel("indexeddb://fsl-seq-model");
          wordLabels = JSON.parse(localStorage.getItem("fsl-seq-labels") || "[]");
          buildGroups();
        } catch (e) { wordModel = null; }
        if (!letterModel && !wordModel) {
          statusEl.textContent = "No trained model found. Train in train.html and train_seq.html at this SAME address first.";
          return;
        }
        const fileset = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
        statusEl.textContent = "Loading hand finder ...";
        const handOptions = {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.4,
          minHandPresenceConfidence: 0.4,
          minTrackingConfidence: 0.4
        };
        try { landmarker = await HandLandmarker.createFromOptions(fileset, handOptions); }
        catch (e) { handOptions.baseOptions.delegate = "CPU"; landmarker = await HandLandmarker.createFromOptions(fileset, handOptions); }
        statusEl.textContent = "Opening camera ...";
        video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
        video.addEventListener("loadeddata", () => {
          canvas.width = video.videoWidth; canvas.height = video.videoHeight;
          statusEl.textContent = "Ready. Letters: " + (letterModel ? letterLabels.length + " signs" : "no model") +
            " | Words: " + (wordModel ? wordNames.length + " signs" : "no model");
          loop();
        }, { once: true });
      } catch (err) {
        console.error(err);
        statusEl.textContent = "Error after '" + statusEl.textContent + "' " + (err.message || err.name || (err.type && "could not download (" + err.type + ")") || String(err));
      }
    }

    function loop() {
      if (!video.srcObject) return;
      if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        const tA = performance.now();
        const res = landmarker.detectForVideo(video, tA);
        const tB = performance.now();
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        for (const lm of res.landmarks) {
          drawing.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: "#00ff88", lineWidth: 3 });
          drawing.drawLandmarks(lm, { color: "#ff3366", radius: 3 });
        }
        onFrame(res);
        timers.detect.push(tB - tA); timers.proc.push(performance.now() - tB);
        if (timers.detect.length > 600) { timers.detect.shift(); timers.proc.shift(); }
      }
      requestAnimationFrame(loop);
    }


    // ---------- Evaluation mode ----------
    const timers = { detect: [], proc: [] };
    const ev = { rows: [], queue: [], idx: 0, active: false, t0: 0, cur: null, waiting: false, idle: null, idleRes: null, fb: null };
    const nowMs = () => Math.round(performance.now() - ev.t0);
    const normP = (t) => String(t).replace(/[_-]/g, " ").toUpperCase().split(/\s+/).filter(Boolean).join(" ");
    function pct(arr, q) {
      if (!arr.length) return NaN;
      const a = arr.slice().sort((x, y) => x - y), i = (a.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i);
      return a[lo] + (a[hi] - a[lo]) * (i - lo);
    }
    function wilson(k, n) {
      const z = 1.96, p = k / n, d = 1 + z * z / n;
      const c = (p + z * z / (2 * n)) / d, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
      return { lo: (c - h) * 100, hi: (c + h) * 100 };
    }
    function addRow(r) {
      ev.rows.push(Object.assign({ participant: ($("pid").value || "P").trim(), trial: "", prompt: "", prediction: "", correct: 0, kind: "",
        recognize: recog.value, confidence: "", margin: "", top3: "", t_prompt: "", t_sign_start: "", t_output: "", start_to_output: "" }, r));
    }
    function waitForHandGone() {
      ev.waiting = true;
      $("evPrompt").textContent = "Lower your hand ...";
      clearTimeout(ev.fb);
      ev.fb = setTimeout(() => { if (ev.waiting) { ev.waiting = false; nextTrial(); } }, 6000);
    }
    function evHandGone() {
      if (ev.waiting) { ev.waiting = false; clearTimeout(ev.fb); setTimeout(nextTrial, 800); }
    }
    function evFrame(has) {
      if (has && ev.cur && !ev.cur.done && ev.cur.tStart == null) ev.cur.tStart = nowMs();
    }
    function onOutput(kind, shown, info) {
      if (!ev.active && !ev.idle) return;
      info = info || {};
      const t = nowMs();
      const base = { kind, prediction: shown, confidence: info.conf == null ? "" : info.conf.toFixed(3),
        margin: info.margin == null ? "" : info.margin.toFixed(3), top3: String(info.top || "").replace(/,/g, ";"), t_output: t };
      const c = ev.cur;
      if (ev.idle) { ev.idle.count++; addRow(Object.assign({ prompt: "(idle)" }, base)); }
      else if (c && !c.done) {
        clearTimeout(c.timeout); c.done = true;
        addRow(Object.assign({ trial: c.n, prompt: c.prompt, correct: normP(shown) === c.prompt ? 1 : 0, t_prompt: c.tPrompt,
          t_sign_start: c.tStart == null ? "" : c.tStart, start_to_output: c.tStart == null ? "" : t - c.tStart }, base));
        waitForHandGone();
      } else addRow(Object.assign({ prompt: "(extra output)" }, base));
      renderSummary();
    }
    function nextTrial() {
      if (!ev.active) return;
      if (ev.idx >= ev.queue.length) {
        ev.active = false; $("evPrompt").textContent = "Test finished. Download the CSV."; renderSummary(); return;
      }
      const c = { prompt: ev.queue[ev.idx], n: ++ev.idx, tPrompt: nowMs(), tStart: null, done: false };
      c.timeout = setTimeout(() => {
        if (c.done) return;
        c.done = true;
        addRow({ trial: c.n, prompt: c.prompt, prediction: "(none)", t_prompt: c.tPrompt, t_sign_start: c.tStart == null ? "" : c.tStart });
        renderSummary(); setTimeout(nextTrial, 1500);
      }, 10000);
      ev.cur = c;
      $("evPrompt").textContent = "SIGN: " + c.prompt + "    (" + c.n + " of " + ev.queue.length + ")";
    }
    function startTest() {
      const lines = $("prompts").value.split("\n").map(normP).filter(Boolean);
      const n = parseInt($("trials").value) || 10;
      const q = [];
      lines.forEach(l => { for (let i = 0; i < n; i++) q.push(l); });
      for (let i = q.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [q[i], q[j]] = [q[j], q[i]]; }
      if (!q.length) { $("evPrompt").textContent = "Type at least one sign."; return; }
      clearTimeout(ev.fb);
      Object.assign(ev, { rows: [], queue: q, idx: 0, active: true, t0: performance.now(), cur: null, waiting: false, idle: null, idleRes: null });
      nextTrial();
    }
    function stopTest() {
      ev.active = false; ev.waiting = false; clearTimeout(ev.fb);
      if (ev.cur) clearTimeout(ev.cur.timeout);
      $("evPrompt").textContent = "Stopped."; renderSummary();
    }
    function skipTrial() {
      const c = ev.cur;
      if (!ev.active || !c || c.done) return;
      clearTimeout(c.timeout); c.done = true;
      addRow({ trial: c.n, prompt: c.prompt, prediction: "(skipped)", t_prompt: c.tPrompt });
      nextTrial();
    }
    function startIdle() {
      if (ev.active || ev.idle) return;
      ev.t0 = performance.now(); ev.idle = { count: 0 };
      let left = 60;
      const iv = setInterval(() => {
        left--;
        $("evPrompt").textContent = "IDLE TEST: do not sign. Rest or talk.  " + left + " s";
        if (left <= 0) { clearInterval(iv); ev.idleRes = ev.idle.count; ev.idle = null; $("evPrompt").textContent = "Idle test finished."; renderSummary(); }
      }, 1000);
      $("evPrompt").textContent = "IDLE TEST: do not sign. Rest or talk.  60 s";
    }
    function renderSummary() {
      const trials = ev.rows.filter(r => r.trial !== "" && r.prediction !== "(skipped)");
      const n = trials.length, k = trials.filter(r => r.correct === 1).length;
      let t = "Trials: " + n + "   correct: " + k;
      if (n) { const w = wilson(k, n); t += "  (" + (k / n * 100).toFixed(1) + "%, 95% CI " + w.lo.toFixed(0) + "-" + w.hi.toFixed(0) + "%)"; }
      t += "\nNo output: " + trials.filter(r => r.prediction === "(none)").length +
           "   Extra outputs: " + ev.rows.filter(r => r.prompt === "(extra output)").length;
      const lat = trials.map(r => r.start_to_output).filter(x => x !== "" && x >= 0);
      if (lat.length) t += "\nSign start to text (ms): median " + pct(lat, .5).toFixed(0) + ", IQR " + pct(lat, .25).toFixed(0) + "-" + pct(lat, .75).toFixed(0) + ", p95 " + pct(lat, .95).toFixed(0);
      const by = {};
      trials.forEach(r => { const e = by[r.prompt] = by[r.prompt] || [0, 0]; e[1]++; if (r.correct === 1) e[0]++; });
      const names = Object.keys(by).sort();
      if (names.length) t += "\n\nBy sign:\n" + names.map(m => "  " + m + ": " + by[m][0] + "/" + by[m][1]).join("\n");
      if (ev.idleRes != null) t += "\n\nIdle test: " + ev.idleRes + " false outputs in 60 s";
      if (timers.detect.length > 10)
        t += "\n\nTimers per frame (ms), median / p95:\n  hand detection: " + pct(timers.detect, .5).toFixed(1) + " / " + pct(timers.detect, .95).toFixed(1) +
             "\n  features + models: " + pct(timers.proc, .5).toFixed(1) + " / " + pct(timers.proc, .95).toFixed(1);
      $("evSummary").textContent = t;
    }
    function downloadCsv() {
      const cols = ["participant", "trial", "prompt", "prediction", "correct", "kind", "recognize", "confidence", "margin", "top3",
                    "t_prompt", "t_sign_start", "t_output", "start_to_output"];
      const q = (x) => '"' + String(x).replace(/"/g, '""') + '"';
      const csv = [cols.join(",")].concat(ev.rows.map(r => cols.map(c => q(r[c])).join(","))).join("\n");
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
      a.download = "fsl_eval_" + ($("pid").value || "P") + ".csv";
      a.click();
      URL.revokeObjectURL(a.href);
    }
    $("evStart").onclick = startTest; $("evSkip").onclick = skipTrial; $("evStop").onclick = stopTest;
    $("evIdle").onclick = startIdle; $("evCsv").onclick = downloadCsv;
    setInterval(() => { if ($("evbox").open) renderSummary(); }, 2000);

    $("start").addEventListener("click", async () => {
      const b = $("start");
      if (video.srcObject) {
        video.srcObject.getTracks().forEach(t => t.stop()); video.srcObject = null;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        b.textContent = "Start camera"; b.classList.remove("stop"); $("hint").hidden = false; statusEl.textContent = "Camera stopped."; return;
      }
      b.disabled = true; await init(); b.disabled = false;
      if (video.srcObject) { b.textContent = "Stop camera"; b.classList.add("stop"); }
    });
    window.__dbg = {
      onFrame, getText: () => text, ev, startTest, startIdle, renderSummary, downloadCsv,
      setModels: (lm, wm, ll, wl) => { letterModel = lm; wordModel = wm; letterLabels = ll; wordLabels = wl; buildGroups(); }
    };
  