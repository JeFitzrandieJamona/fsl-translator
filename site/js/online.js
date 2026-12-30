/* Shared online model (Supabase). Fill in these three lines. Empty URL = site works as before. */
const SUPABASE_URL = "";   // like https://abcd1234.supabase.co
const SUPABASE_KEY = "";   // "anon" or "publishable" key ONLY. Never the service_role or secret key.
const TEAM_EMAIL = "[Research Team Email]";

(function () {
  const file = name => SUPABASE_URL + "/storage/v1/object/" + name;
  const counts = j => ["fsl-labels", "fsl-seq-labels"].map(k => {
    try { return new Set(JSON.parse(j.store[k]).map(l => l.split("|")[0])).size; } catch (e) { return 0; }
  });
  const about = j => counts(j)[0] + " still, " + counts(j)[1] + " moving signs, made " + String(j.made).slice(0, 10);

  async function online() {
    if (!SUPABASE_URL) return null;
    try { const r = await fetch(file("public/models/models.json") + "?t=" + Date.now(), { cache: "no-store" }); return r.ok ? await r.json() : null; }
    catch (e) { return null; }
  }
  async function published() {
    const j = await online(); if (j) return j;
    try { const r = await fetch("models/models.json", { cache: "no-cache" }); return r.ok ? await r.json() : null; } catch (e) { return null; }
  }
  async function install(j) {
    for (const n in j.models) {
      const x = j.models[n], w = await (await fetch(x.weights)).arrayBuffer();
      const m = await tf.loadLayersModel(tf.io.fromMemory({ modelTopology: x.modelTopology, weightSpecs: x.weightSpecs, weightData: w }));
      await m.save("indexeddb://" + n);
    }
    for (const k in j.store) if (k !== "fsl-samples") localStorage.setItem(k, j.store[k]);
    localStorage.setItem("fsl-published", j.made);
  }
  async function publish(out, msg) {
    if (!SUPABASE_URL) { msg.textContent = "Online is not set up yet. Fill in js/online.js."; return; }
    if (!Object.keys(out.models).length) { msg.textContent = "No trained model in this browser. Nothing uploaded."; return; }
    const old = await online();
    if (!confirm("Replace the model everyone uses?\n\nOnline now: " + (old ? about(old) : "nothing") + "\nYours: " + about(out))) return;
    const email = prompt("Team login email"); if (!email) return;
    const password = prompt("Team login password (shown as you type)"); if (!password) return;
    msg.textContent = "Uploading...";
    const login = await fetch(SUPABASE_URL + "/auth/v1/token?grant_type=password", {
      method: "POST", headers: { apikey: SUPABASE_KEY, "Content-Type": "application/json" }, body: JSON.stringify({ email, password }) });
    if (!login.ok) throw new Error("Login failed. Check email and password.");
    const token = (await login.json()).access_token, body = JSON.stringify(out);
    // dated copy first (your undo), then the live file
    for (const name of ["models/history/" + out.made.replace(/[:.]/g, "-") + ".json", "models/models.json"]) {
      const r = await fetch(file(name), { method: "POST", body,
        headers: { apikey: SUPABASE_KEY, Authorization: "Bearer " + token, "Content-Type": "application/json", "x-upsert": "true" } });
      if (!r.ok) throw new Error("Upload refused (" + r.status + "). " + (await r.text()).slice(0, 150));
    }
    msg.textContent = "Published. Everyone gets it when they open the translator.";
  }
  async function getLatest(msg) {
    const j = await published();
    if (!j) { msg.textContent = "No shared model found."; return; }
    if (!confirm("Replace the models in THIS browser with the shared one?\n" + about(j) + "\nBack up first if you trained here.")) return;
    msg.textContent = "Downloading..."; await install(j); msg.textContent = "Done. This browser now has the shared model.";
  }
  window.FSLOnline = { published, publish, getLatest, email: TEAM_EMAIL };
})();
