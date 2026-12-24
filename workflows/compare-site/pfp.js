// The profile-picture chooser (pfp.html). Data: pfp/data.json, written by gen_pfp.py.
(async () => {
  "use strict";
  const $ = (id) => document.getElementById(id), root = $("pfp"), grid = $("p-grid"), dlg = $("p-dlg");
  let D;
  try { const r = await fetch("pfp/data.json", { cache: "no-cache" }); if (!r.ok) throw new Error(r.status); D = await r.json(); }
  catch (e) { $("p-count").textContent = "Could not load the pictures (" + e.message + "). Reload the page to try again."; return; }

  const store = { get(k, d) { try { return JSON.parse(localStorage.getItem("pfp:" + k)) ?? d; } catch { return d; } },
                  set(k, v) { try { localStorage.setItem("pfp:" + k, JSON.stringify(v)); } catch { /* private mode */ } } };
  const P = D.pics.map(([id, c, subject, s, m, hue, hex, prompt, v]) => ({
    id, c, subject, s, m, hue, hex, prompt, v, vibes: D.collections[c][2], idea: id.slice(0, -1),
    text: [subject, D.collections[c][1], D.collections[c][2].join(" "), ...D.styles[s], D.models[m]].join(" ").toLowerCase() }));
  const byId = new Map(P.map((p) => [p.id, p]));
  const thumb = (p) => `pfp/t/${p.id}.webp?${p.v}`, full = (p) => `pfp/512/${p.id}.jpg?${p.v}`;
  const favs = new Set(store.get("favs", []).filter((i) => byId.has(i)));
  const F = { vibe: "", col: "", style: "", model: "", hue: "", q: "", fav: false };
  const shuffled = (a) => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [a[i], a[j]] = [a[j], a[i]]; } return a; };
  let order = shuffled(P), view = [], shown = 0, cur = null;
  const cap = (s) => s[0].toUpperCase() + s.slice(1);
  const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };

  // ---- filters
  const count = (f) => { const m = new Map(); for (const p of P) for (const k of [].concat(f(p))) m.set(k, (m.get(k) || 0) + 1); return m; };
  const vibes = [...count((p) => p.vibes)].sort((a, b) => b[1] - a[1]);
  const FACE = { cute: "babyanimals", funny: "dogs", cool: "cyberpunk", serious: "pros", elegant: "dapper", kawaii: "snacks", anime: "heroes",
                 fantasy: "party", cozy: "mushrooms", retro: "retroanime", spooky: "gothic", minimal: "geo", surreal: "surreal", mysterious: "noir" };
  const pressed = (box, v) => box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === v)));
  for (const [v, n] of vibes) {
    const face = P.find((p) => D.collections[p.c][0] === FACE[v]) || P.find((p) => p.vibes.includes(v));
    const b = el("button", { type: "button", title: n + " pictures" }, el("img", { src: thumb(face), alt: "" }), v);
    b.dataset.v = v; b.onclick = () => { F.vibe = F.vibe === v ? "" : v; apply(); };
    $("p-vibes").append(b);
  }
  const option = (value, label) => el("option", { value, textContent: label });
  const nc = count((p) => p.c), ns = count((p) => p.s), nm = count((p) => p.m);
  $("p-col").append(option("", "All collections"), ...D.collections.map((c, i) => [c[1], i]).filter(([, i]) => nc.has(i))
    .sort((a, b) => a[0].localeCompare(b[0])).map(([l, i]) => option(i, `${l} (${nc.get(i)})`)));
  $("p-style").append(option("", "All art styles"));
  for (const fam of new Set(D.styles.map((s) => s[1]))) {
    const g = el("optgroup", { label: fam });
    g.append(option("f:" + fam, "All " + fam.toLowerCase()), ...D.styles.map((s, i) => [s, i]).filter(([s, i]) => s[1] === fam && ns.has(i)).map(([s, i]) => option(i, `${s[0]} (${ns.get(i)})`)));
    $("p-style").append(g);
  }
  $("p-model").append(option("", "All models"), ...D.models.map((m, i) => [m, i]).filter(([, i]) => nm.has(i)).map(([m, i]) => option(i, `${m} (${nm.get(i)})`)));
  const HUE = { red: "#d33", orange: "#f08a24", yellow: "#f4d03f", green: "#3fa66a", blue: "#3b7dd8", purple: "#8a5cd1", pink: "#f29ac0", brown: "#80532f", black: "#151515", grey: "#8c8c8c", white: "#f7f5ef" };
  for (const [h, c] of Object.entries(HUE)) {
    const b = el("button", { type: "button", title: cap(h) + " background" }); b.setAttribute("aria-label", cap(h) + " background");
    b.dataset.v = h; b.style.setProperty("--c", c); b.onclick = () => { F.hue = F.hue === h ? "" : h; apply(); }; $("p-hue").append(b);
  }
  for (const [id, k] of [["p-col", "col"], ["p-style", "style"], ["p-model", "model"]]) $(id).onchange = (e) => { F[k] = e.target.value; apply(); };
  let timer; $("p-q").oninput = (e) => { clearTimeout(timer); timer = setTimeout(() => { F.q = e.target.value.trim().toLowerCase(); apply(); }, 120); };
  $("p-favs").onclick = () => { F.fav = !F.fav; apply(); };
  $("p-clear").onclick = () => { Object.assign(F, { vibe: "", col: "", style: "", model: "", hue: "", q: "", fav: false }); $("p-q").value = ""; apply(); };
  $("p-shuffle").onclick = () => { order = shuffled(P); apply(); };

  function match(p) {
    if (F.fav && !favs.has(p.id)) return false;
    if (F.vibe && !p.vibes.includes(F.vibe)) return false;
    if (F.col !== "" && p.c !== +F.col) return false;
    if (F.model !== "" && p.m !== +F.model) return false;
    if (F.style !== "" && (F.style.startsWith("f:") ? D.styles[p.s][1] !== F.style.slice(2) : p.s !== +F.style)) return false;
    if (F.hue && p.hue !== F.hue) return false;
    return !F.q || F.q.split(/\s+/).every((w) => p.text.includes(w));
  }
  function apply() {
    view = order.filter(match); shown = 0; grid.replaceChildren();
    pressed($("p-vibes"), F.vibe); pressed($("p-hue"), F.hue);
    $("p-col").value = F.col; $("p-style").value = F.style; $("p-model").value = F.model;
    $("p-favs").setAttribute("aria-pressed", String(F.fav));
    $("p-count").textContent = view.length.toLocaleString() + (view.length === 1 ? " picture" : " pictures");
    $("p-clear").hidden = !Object.values(F).some(Boolean);
    $("p-empty").hidden = view.length > 0;
    $("p-empty").textContent = F.fav && !favs.size ? "Your shortlist is empty. Tap the heart on any picture to keep it here." : "Nothing matches all of those filters. Clear one and try again.";
    more();
  }

  // ---- grid, filled in as you scroll
  const heart = (b, on) => { b.textContent = on ? "♥" : "♡"; b.setAttribute("aria-pressed", String(on)); };
  function cell(p) {
    const open = el("button", { type: "button", title: cap(p.subject) }, el("img", { src: thumb(p), alt: p.subject + ", " + D.styles[p.s][0], loading: "lazy", decoding: "async", width: 160, height: 160 }));
    open.style.setProperty("--c", p.hex); open.onclick = () => show(p);
    const h = el("button", { type: "button", className: "p-heart" }); h.setAttribute("aria-label", "Shortlist: " + p.subject);
    heart(h, favs.has(p.id)); h.onclick = () => toggle(p);
    const c = el("div", { className: "p-cell" }, open, h); c.dataset.id = p.id; return c;
  }
  function more() {
    const next = view.slice(shown, shown + 240); if (!next.length) return;
    shown += next.length; grid.append(...next.map(cell));
    requestAnimationFrame(() => { if ($("p-more").getBoundingClientRect().top < innerHeight + 900) more(); });
  }
  new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) more(); }, { rootMargin: "900px" }).observe($("p-more"));

  function toggle(p) {
    favs.has(p.id) ? favs.delete(p.id) : favs.add(p.id); store.set("favs", [...favs]); favCount();
    const c = grid.querySelector(`[data-id="${p.id}"] .p-heart`); if (c) heart(c, favs.has(p.id));
    if (cur === p) favBtn();
    if (F.fav && !dlg.open) apply();
  }
  const favCount = () => { $("p-favs").querySelector("b").textContent = favs.size; };
  const favBtn = () => { const on = favs.has(cur.id); $("p-fav").textContent = on ? "♥ On your shortlist" : "♡ Add to shortlist"; $("p-fav").setAttribute("aria-pressed", String(on)); };

  // ---- one picture
  function show(p) {
    cur = p;
    $("p-img").src = full(p); $("p-img").alt = p.subject;
    $("p-name").textContent = cap(p.subject);
    $("p-meta").textContent = `${D.styles[p.s][0]} · ${D.collections[p.c][1]} · drawn by ${D.models[p.m]}`;
    $("p-prompt").textContent = p.prompt;
    $("p-dl").href = full(p); $("p-dl").download = p.subject.replace(/[^a-z0-9]+/gi, "-").slice(0, 48).replace(/-$/, "") + ".jpg";
    dlg.querySelectorAll(".p-a").forEach((i) => { i.src = thumb(p); });
    $("p-other").src = thumb(P[(P.indexOf(p) * 7 + 1301) % P.length]);
    $("p-sibs").replaceChildren(...P.filter((x) => x.idea === p.idea).map((x) => {
      const b = el("button", { type: "button", title: D.styles[x.s][0] + " · " + D.models[x.m], onclick: () => show(x) }, el("img", { src: thumb(x), alt: D.styles[x.s][0], className: "p-crop" }));
      b.setAttribute("aria-current", String(x === p)); return b;
    }));
    favBtn();
    const i = view.indexOf(p); $("p-prev").disabled = i <= 0; $("p-next").disabled = i < 0 || i >= view.length - 1;
    history.replaceState(null, "", "#" + p.id);
    if (!dlg.open) dlg.showModal();
  }
  const step = (d) => { const q = view[view.indexOf(cur) + d]; if (view.includes(cur) && q) show(q); };
  $("p-prev").onclick = () => step(-1); $("p-next").onclick = () => step(1); $("p-fav").onclick = () => toggle(cur);
  $("p-close").onclick = () => dlg.close(); dlg.onclick = (e) => { if (e.target === dlg) dlg.close(); };
  dlg.addEventListener("close", () => { cur = null; history.replaceState(null, "", location.pathname + location.search); if (F.fav) apply(); });
  dlg.addEventListener("keydown", (e) => { if (e.key === "ArrowLeft") step(-1); if (e.key === "ArrowRight") step(1); });
  $("p-lucky").onclick = () => { const a = view.length ? view : P; show(a[Math.random() * a.length | 0]); };

  // ---- crop and size
  const shape = (v) => { root.dataset.shape = v; pressed($("p-shape"), v); store.set("shape", v); };
  $("p-shape").querySelectorAll("button").forEach((b) => { b.onclick = () => shape(b.dataset.v); });
  const size = (v) => { root.style.setProperty("--sz", v + "px"); $("p-size").value = v; store.set("size", v); };
  $("p-size").oninput = (e) => size(e.target.value);
  shape(store.get("shape", "slack")); size(store.get("size", 112)); favCount(); apply();
  if (byId.has(location.hash.slice(1))) show(byId.get(location.hash.slice(1)));
})();
