/* Shared header, footer and the sign list used by Home, Learn and About. */
(function () {
  const pages = [["index.html", "Home"], ["translator.html", "Translator"], ["learn.html", "Learn"], ["about.html", "About"], ["team.html", "Team"]];
  const cur = document.body.dataset.page;
  const top = document.getElementById("shell-top");
  if (top) top.innerHTML = '<div class="wrap top"><a class="brand" href="index.html"><span class="mark"></span>FSL Translator</a>' +
    '<nav class="tabs" aria-label="Main">' + pages.map(([h, n]) => '<a href="' + h + '"' + (n.toLowerCase() === cur ? ' aria-current="page"' : '') + '>' + n + '</a>').join("") +
    '</nav><a class="btn small" href="translator.html">Open translator</a></div>';
  const foot = document.getElementById("shell-foot");
  if (foot) foot.innerHTML = '<div class="wrap foot"><p>Camera video is processed in your browser. It is not uploaded or saved.</p>' +
    '<p>Research project. It recognizes selected FSL signs, not full conversation.</p></div>';

  const LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY".split("");
  const title = (c) => c ? c.charAt(0) + c.slice(1).toLowerCase() : "";
  // Signs come from the trained models (this browser or models/models.json). meta.json adds topics.
  const NUMWORD = /^(ZERO|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN)$/i;
  async function signs() {
    let pub = {}, m = null;
    try { const r = await fetch("models/models.json", { cache: "no-cache" }); if (r.ok) pub = (await r.json()).store || {}; } catch (e) {}
    try { m = await (await fetch("../data/seq/meta.json")).json(); } catch (e) {}
    const read = k => {
      try {
        const mine = localStorage.getItem(k), first = localStorage.getItem("fsl-published") ? pub[k] || mine : mine || pub[k];
        return JSON.parse(first || "null");
      } catch (e) { return null; }
    };
    const info = {};
    if (m) m.items.forEach(it => {
      const n = m.labels[it.label].split("|")[0], e = info[n] = info[n] || { clips: 0, category: "" };
      e.clips++; if (it.category) e.category = it.category; else if (it.source === "transactional") e.category = e.category || "Transactions";
    });
    const list = [], seen = {}, removed = read("fsl-removed") || {};
    const add = (model, name, type, category, note) => {
      if (/^\(?none\)?$/i.test(name) || NUMWORD.test(name) || removed[model + ":" + name] || seen[type + name]) return;
      seen[type + name] = 1;
      list.push({ name, type, category, note, clips: (model === "move" && info[name] && info[name].clips) || 0 });
    };
    (read("fsl-labels") || LETTERS).forEach(n => {
      if (/^\d+$/.test(n)) add("still", n, "number", "Numbers");
      else add("still", n, n.length === 1 ? "letter" : "word", n.length === 1 ? "Alphabet" : "Still signs");
      const d = { O: "0", V: "2", W: "6" }[n];
      if (d && !removed["still:" + n]) add("still", d, "number", "Numbers", "Same hand shape as the letter " + n + ". Set Mode to Numbers.");
    });
    (read("fsl-seq-labels") || (m ? m.labels : [])).map(l => l.split("|")[0]).sort((a, b) => a.localeCompare(b)).forEach(n =>
      add("move", n, /^\d+$/.test(n) ? "number" : /[ '\u2019]/.test(n) ? "phrase" : "word", title(info[n] && info[n].category) || "My signs"));
    return { list, ok: !!(m || read("fsl-seq-labels")) };
  }
  window.FSL = { signs };
})();

// Motion: follows the system "reduce motion" setting, plus an on/off switch
window.addEventListener("load", function () {
  var root = document.documentElement, os = matchMedia("(prefers-reduced-motion: reduce)").matches, saved = null;
  try { saved = localStorage.getItem("fsl-motion"); } catch (e) {}
  var on = saved ? saved === "on" : !os;
  var b = document.createElement("button"); b.type = "button"; b.className = "motionbtn"; document.body.appendChild(b);
  function set() { root.classList.toggle("motion", on); b.textContent = "Motion: " + (on ? "on" : "off") + (os && !saved ? " (system setting)" : ""); b.setAttribute("aria-pressed", on); }
  b.onclick = function () { on = !on; saved = on ? "on" : "off"; try { localStorage.setItem("fsl-motion", on ? "on" : "off"); } catch (e) {} set(); }; set();
  function play(el, frames, ms, delay) { if (on && el.animate) el.animate(frames, { duration: ms, delay: delay || 0, fill: "backwards", easing: "ease-out" }); }
  // Page Fade Transition (300 ms): rise in, fade out before leaving
  var main = document.querySelector("main");
  if (main) play(main, [{ opacity: 0, transform: "translateY(18px)" }, { opacity: 1, transform: "none" }], 300);
  var leaving;
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest("a[href]");
    if (!on || !main || !main.animate || !a || e.defaultPrevented || e.button || e.ctrlKey || e.metaKey || e.shiftKey || a.target || a.hasAttribute("download")) return;
    if (a.origin !== location.origin || a.pathname === location.pathname) return;
    e.preventDefault();
    leaving = main.animate([{ opacity: 1 }, { opacity: 0, transform: "translateY(-12px)" }], { duration: 200, fill: "forwards" });
    setTimeout(function () { location.href = a.href; }, 200);
  });
  window.addEventListener("pageshow", function () { if (leaving) leaving.cancel(); });
  // Scroll Reveal with stagger (500 ms, 80 ms)
  if (!document.getElementById("video")) {
    var io = new IntersectionObserver(function (list) { list.filter(function (x) { return x.isIntersecting; }).forEach(function (x, i) {
      play(x.target, [{ opacity: 0, transform: "translateY(48px) scale(.94)" }, { opacity: 1, transform: "none" }], 500, Math.min(i, 8) * 80); io.unobserve(x.target); }); }, { threshold: 0.15 });
    var find = function () { document.querySelectorAll("main .card, main .notice, .steps li, main section h2, #signs > *").forEach(function (el) { if (!el.dataset.seen) { el.dataset.seen = 1; io.observe(el); } }); };
    find();
    var grid = document.getElementById("signs"); if (grid) new MutationObserver(find).observe(grid, { childList: true });
  }
  // Status Chip Cross-fade (200 ms) and Text Entry Reveal (200 ms, 1 s teal highlight)
  function watch(id, fn) { var el = document.getElementById(id), last = el && el.textContent; if (el) new MutationObserver(function () { if (el.textContent !== last) { last = el.textContent; fn(el); } }).observe(el, { childList: true, characterData: true, subtree: true }); }
  watch("status", function (el) { play(el, [{ opacity: 0 }, { opacity: 1 }], 200); });
  watch("text", function (el) { play(el, [{ backgroundColor: "rgba(45,226,180,.3)" }, { backgroundColor: getComputedStyle(el).backgroundColor }], 1000); });
});
