/* Shared recordings (team). Needs online.js filled in and a PRIVATE Supabase bucket "recordings". */
(function () {
  const $ = i => document.getElementById(i), msg = () => $("msg");
  const round = (k, v) => typeof v === "number" ? Math.round(v * 1e4) / 1e4 : v;
  const plain = r => ({ label: r.label, f: Array.from(r.f) });
  const key = x => { let h = 2166136261; const s = JSON.stringify(x, round);
    for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return (h >>> 0).toString(36); };
  const J = (k, d) => { try { return JSON.parse(localStorage.getItem(k)) || d; } catch (e) { return d; } };
  const ask = q => new Promise((ok, no) => { q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error); });
  async function store(mode) {
    const q = indexedDB.open("fsl-own", 1);
    q.onupgradeneeded = () => q.result.createObjectStore("seq", { autoIncrement: true });
    return (await ask(q)).transaction("seq", mode).objectStore("seq");
  }
  const moving = async () => (await ask((await store("readonly")).getAll())).map(plain);

  let token = null;
  async function call(path, options = {}) {
    if (!SUPABASE_URL) throw new Error("Fill in js/online.js first.");
    if (!token) {
      const email = prompt("Team login email"), password = email && prompt("Team login password (shown as you type)");
      if (!password) throw new Error("Cancelled.");
      const r = await fetch(SUPABASE_URL + "/auth/v1/token?grant_type=password", { method: "POST",
        headers: { apikey: SUPABASE_KEY, "Content-Type": "application/json" }, body: JSON.stringify({ email, password }) });
      if (!r.ok) throw new Error("Login failed.");
      token = (await r.json()).access_token;
    }
    const r = await fetch(SUPABASE_URL + "/storage/v1/object/" + path, { ...options,
      headers: { apikey: SUPABASE_KEY, Authorization: "Bearer " + token, "Content-Type": "application/json", ...options.headers } });
    if (!r.ok) { token = null; throw new Error("Online storage said " + r.status + ": " + (await r.text()).slice(0, 120)); }
    return r.json();
  }

  // Upload only what was recorded here, never what was downloaded from others
  async function share() {
    const who = J("fsl-consent", null);
    if (!who || who.version !== 2) throw new Error("Give consent first (open 1. Record).");
    const others = new Set(J("fsl-others", []));
    const out = { id: who.id, still: J("fsl-samples", []).filter(x => !others.has(key(x))),
                  moving: (await moving()).filter(x => !others.has(key(x))) };
    if (!confirm("Upload " + out.still.length + " still and " + out.moving.length + " moving recordings as " + who.id + "?")) return;
    msg().textContent = "Uploading...";
    await call("recordings/" + who.id + ".json", { method: "POST", headers: { "x-upsert": "true" }, body: JSON.stringify(out, round) });
    msg().textContent = "Shared. Your recordings are online.";
  }

  // Replace earlier downloads with what is online now, so deletions reach everyone
  async function get() {
    msg().textContent = "Downloading...";
    const files = await call("list/recordings", { method: "POST", body: JSON.stringify({ prefix: "", limit: 1000 }) });
    const all = [];
    for (const f of files) if (f.name.endsWith(".json")) all.push(await call("authenticated/recordings/" + f.name));
    const old = new Set(J("fsl-others", [])), others = [];
    const mineStill = J("fsl-samples", []).filter(x => !old.has(key(x))), mineMove = (await moving()).filter(x => !old.has(key(x)));
    const merge = (mine, part) => {
      const seen = new Set(mine.map(key)), list = mine.slice();
      all.forEach(a => (a[part] || []).forEach(x => { const k = key(x); if (!seen.has(k)) { seen.add(k); others.push(k); list.push(x); } }));
      return list;
    };
    const still = merge(mineStill, "still"), move = merge(mineMove, "moving");
    try {
      localStorage.setItem("fsl-others", JSON.stringify(others));
      localStorage.setItem("fsl-samples", JSON.stringify(still, round));
    } catch (e) { localStorage.setItem("fsl-others", JSON.stringify([...old])); throw new Error("Browser storage is full. Nothing changed for still signs."); }
    const st = await store("readwrite"); st.clear();
    move.forEach(x => st.add({ label: x.label, f: Float32Array.from(x.f) }));
    msg().textContent = "Ready to train: " + still.length + " still and " + move.length + " moving recordings from " + files.length + " people.";
  }

  const bar = $("save") && $("save").parentNode;
  if (!bar) return;
  [["Share my recordings", share], ["Get everyone's recordings", get]].forEach(([text, fn]) => {
    const b = document.createElement("button"); b.type = "button"; b.className = "btn"; b.textContent = text;
    b.onclick = () => fn().catch(e => { msg().textContent = e.message; });
    bar.appendChild(b);
  });

  // New consent wording; anyone who agreed to the old one is asked again
  const box = $("consent"), li = box.querySelectorAll("li"), email = window.FSLOnline.email;
  li[1].innerHTML = "<b>A recording is not a video.</b> It is only numbers: positions of dots on your hand, plus the sign name.";
  li[2].innerHTML = "<b>Recordings are uploaded</b> with an anonymous Participant ID to the research team's private online database, when a team member presses Share. They are used to train the model, which may be published on our website.";
  li[3].innerHTML = "<b>Your rights:</b> taking part is voluntary. You can stop at any time, or ask us to delete your recordings and retrain the model by emailing <b></b> with your Participant ID.";
  li[3].querySelector("b:last-child").textContent = email;
  box.querySelector("#adult label").lastChild.textContent = " I have read and understood the notice above, and I voluntarily consent to participate and upload my sign recordings.";
  const c = J("fsl-consent", null);
  if (c && c.version !== 2) { localStorage.removeItem("fsl-consent"); $("who").hidden = true; document.querySelector('.step[data-s="0"]').click(); }
  $("agree").addEventListener("click", () => { const n = J("fsl-consent", null); if (n) { n.version = 2; localStorage.setItem("fsl-consent", JSON.stringify(n)); } });
})();
