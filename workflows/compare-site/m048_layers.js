// Interactive viewer for Ming-Image Design-Layer decompositions (ming.html).
//
// Each .lv element carries its case as JSON in data-case:
//   {name, specs: [layer text...], versions: {"0.2": {frames: [composite, layer1 (front) ... layerN (background)],
//    input, recomposite, w, h, coverage: [...], psnr: {re, model}}}}
// Views: stack (toggle / solo layers), exploded (layers fanned out in 3D), grid (every frame side by side),
// compare (input | recomposite of the toggled layers, with a split slider).
(() => {
  "use strict";
  const BGS = { checker: "lv-bg-checker", white: "lv-bg-white", black: "lv-bg-black" };

  function el(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") e.className = v; else if (k === "text") e.textContent = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
    }
    kids.flat().forEach((k) => k != null && e.append(k));
    return e;
  }

  function seg(name, opts, cur, onPick) {
    const box = el("div", { class: "lv-seg", role: "group", "aria-label": name });
    opts.forEach(([v, label]) => {
      const b = el("button", { type: "button", text: label, "aria-pressed": String(v === cur),
        onclick: () => { box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); onPick(v); } });
      box.append(b);
    });
    return el("span", { class: "lv-ctl" }, el("span", { class: "lv-lab", text: name }), box);
  }

  function setup(root) {
    const data = JSON.parse(root.dataset.case);
    const versions = Object.keys(data.versions);
    const st = { ver: versions[versions.length - 1], view: "stack", bg: "checker", on: null, solo: null };
    const stage = el("div", { class: "lv-stage" });
    const list = el("ol", { class: "lv-list" });
    const stats = el("p", { class: "lv-stats sub" });
    const bar = el("div", { class: "lv-bar" },
      versions.length > 1 ? seg("model", versions.map((v) => [v, "Ming " + v]), st.ver, (v) => { st.ver = v; st.on = null; render(); }) : null,
      seg("view", [["stack", "Stack"], ["exploded", "Exploded"], ["grid", "All frames"], ["compare", "Input ↔ layers"]], st.view,
        (v) => { st.view = v; render(); }),
      seg("backdrop", [["checker", "▦"], ["white", "white"], ["black", "black"]], st.bg, (v) => { st.bg = v; render(); }));
    root.append(bar, el("div", { class: "lv-main" }, stage, list), stats);

    function cur() { return data.versions[st.ver]; }

    function layerImg(src, i, n) {
      // i counts from the back (0 = background), so it is also the stacking order
      return el("img", { src, alt: i === 0 ? "background" : "", loading: "lazy", style: "z-index:" + i, "data-i": String(i) });
    }

    function render() {
      const v = cur();
      const n = v.frames.length - 1; // layers
      if (!st.on || st.on.length !== n) st.on = Array(n).fill(true);
      stage.className = "lv-stage " + BGS[st.bg] + " lv-" + st.view;
      stage.style.setProperty("--ar", v.w + " / " + v.h);
      stage.replaceChildren();
      if (st.view === "grid") {
        v.frames.forEach((src, i) => stage.append(el("figure", {},
          el("div", { class: "lv-tile", style: "aspect-ratio:" + v.w + "/" + v.h }, el("img", { src, alt: "", loading: "lazy" })),
          el("figcaption", { class: "sub", text: i === 0 ? "frame 0 · model's composite" : "layer " + i + (i === n ? " · background" : "") }))));
      } else if (st.view === "compare") {
        const wrap = el("div", { class: "lv-cmp", style: "aspect-ratio:" + v.w + "/" + v.h });
        const left = el("div", { class: "lv-cmp-a" }, el("img", { src: v.input, alt: "input" }));
        const right = el("div", { class: "lv-cmp-b" });
        for (let i = n; i >= 1; i--) if (st.on[i - 1]) right.append(layerImg(v.frames[i], n - i + 1, n + 1));
        const range = el("input", { type: "range", min: "0", max: "100", value: "50", "aria-label": "split position",
          oninput: (e) => wrap.style.setProperty("--split", e.target.value + "%") });
        wrap.append(right, left, el("div", { class: "lv-cmp-line" }),
          el("span", { class: "lv-tag lv-tag-a", text: "input" }), el("span", { class: "lv-tag lv-tag-b", text: "re-composite of the ticked layers" }));
        stage.append(wrap, range);
      } else {
        const pile = el("div", { class: "lv-pile", style: "aspect-ratio:" + v.w + "/" + v.h });
        for (let i = n; i >= 1; i--) {
          const k = i - 1;
          const vis = st.solo != null ? st.solo === k : st.on[k];
          const im = layerImg(v.frames[i], n - i, n);
          im.style.setProperty("--z", String(n - i));
          if (!vis) im.classList.add("off");
          if (st.solo != null && st.solo === k) im.classList.add("solo");
          pile.append(im);
        }
        pile.style.setProperty("--n", String(n));
        stage.append(pile);
      }
      list.replaceChildren(...v.frames.slice(1).map((src, k) => {
        const cb = el("input", { type: "checkbox", "aria-label": "show layer " + (k + 1),
          onchange: (e) => { st.on[k] = e.target.checked; render(); } });
        cb.checked = st.on[k];
        const li = el("li", { class: st.solo === k ? "solo" : "",
          onmouseenter: () => { if (st.view === "stack" || st.view === "exploded") { st.solo = k; paintSolo(); } },
          onmouseleave: () => { st.solo = null; paintSolo(); } },
          el("label", {}, cb, el("span", { class: "lv-thumb " + BGS[st.bg] }, el("img", { src, alt: "", loading: "lazy" })),
            el("span", { class: "lv-txt" }, el("b", { text: "Layer " + (k + 1) + " " }), (data.specs[k] || "").slice(0, 150),
              el("span", { class: "sub", text: " · covers " + (100 * v.coverage[k]).toFixed(1) + "%" }))));
        return li;
      }));
      stats.textContent = "Ming " + st.ver + " · " + n + " layers · " + v.w + "×" + v.h + " · " + v.time +
        " · re-composite of the layers vs the input: " + v.psnr.re.toFixed(1) + " dB PSNR · model's own composite frame vs input: " +
        v.psnr.model.toFixed(1) + " dB";
    }

    function paintSolo() {
      stage.querySelectorAll(".lv-pile img").forEach((im) => {
        const k = cur().frames.length - 1 - Number(im.dataset.i) - 1; // data-i counts from the back
        const on = st.solo != null ? true : st.on[k];
        im.classList.toggle("dim", st.solo != null && st.solo !== k);
        im.classList.toggle("solo", st.solo === k);
        im.classList.toggle("off", !on);
      });
      list.querySelectorAll("li").forEach((li, k) => li.classList.toggle("solo", st.solo === k));
    }

    render();
  }

  document.querySelectorAll(".lv[data-case]").forEach(setup);
})();
