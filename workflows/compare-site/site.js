// Full-size viewer for every comparison page on the site.
//
// A "row" is the set of alternatives rendered side by side (.grid or .trio).
// Clicking any image or video in a row opens it full size; the alternatives of
// that row can then be flipped through (arrows / number keys / the strip) or
// tiled across the screen together, with one control to play all videos in sync.
(() => {
  "use strict";
  const ROW_SEL = ".grid, .trio";
  const SKIP_SEL = ".inputs, .no-lightbox";

  // ------------------------------------------------------------------ rows
  function collectRows() {
    const rows = [];
    const seen = new Map();
    document.querySelectorAll("main img, main video").forEach((el) => {
      if (el.closest(SKIP_SEL) || el.closest("#lb")) return;
      const row = el.closest(ROW_SEL);
      if (!row) return;
      // only the innermost row that holds media directly counts
      if (!seen.has(row)) { seen.set(row, rows.length); rows.push({ el: row, items: [] }); }
      rows[seen.get(row)].items.push(itemFor(el));
    });
    return rows.filter((r) => r.items.length >= 1);
  }

  function text(el) { return el ? el.textContent.replace(/\s+/g, " ").trim() : ""; }

  function itemFor(el) {
    const box = el.closest(".col") || el.closest(".clip") || el.closest("figure") || el.parentElement;
    const h = box.querySelector("h3");
    const cap = box.querySelector("figcaption");
    const sub = box.querySelector(".sub");
    const li = [...box.querySelectorAll("ul li")].map(text).filter(Boolean);
    const a = el.closest("a");
    const isVideo = el.tagName === "VIDEO";
    let label = text(h) || (cap ? text(cap.querySelector("b")) || text(cap) : "") || el.alt || "";
    let detail = [sub && h ? text(sub) : "", ...(li.length ? li : cap && label !== text(cap) ? [text(cap)] : [])]
      .filter(Boolean).join(" · ");
    return {
      el, isVideo, label, detail,
      thumb: isVideo ? el.currentSrc || el.getAttribute("src") : el.currentSrc || el.getAttribute("src"),
      full: a && /\.(png|jpe?g|webp|mp4|webm)$/i.test(a.getAttribute("href") || "") ? a.getAttribute("href") : null,
      w: +el.getAttribute("width") || el.naturalWidth || el.videoWidth || 0,
      h: +el.getAttribute("height") || el.naturalHeight || el.videoHeight || 0,
    };
  }

  function rowTitle(row) {
    const sec = row.el.closest("section, .row");
    const own = row.el.parentElement && row.el.parentElement.querySelector(":scope > h3");
    const h = sec && (sec.querySelector("h2") || sec.querySelector("h3"));
    const parts = [];
    if (h) parts.push(text(h));
    if (own && own !== h) parts.push(text(own));
    return parts.join(" — ");
  }

  // ------------------------------------------------------------------ viewer DOM
  const lb = document.createElement("div");
  lb.id = "lb";
  lb.hidden = true;
  lb.innerHTML = `
    <div class="lb-bar">
      <div class="lb-title"></div>
      <div class="lb-tools">
        <button data-act="prevrow" title="Previous row (↑)">↑</button>
        <button data-act="nextrow" title="Next row (↓)">↓</button>
        <button data-act="tile" title="Tile all alternatives (T)">Tile</button>
        <button data-act="zoom" title="Fit / actual pixels (Z, or click the image)">1:1</button>
        <button data-act="play" title="Play all from the start (Space)">▶ Play all</button>
        <a class="lb-open" target="_blank" rel="noopener" title="Open the original file">Original</a>
        <button data-act="close" title="Close (Esc)">✕</button>
      </div>
    </div>
    <div class="lb-stage"></div>
    <div class="lb-strip"></div>`;
  document.body.appendChild(lb);
  const $ = (s) => lb.querySelector(s);
  const stage = $(".lb-stage"), strip = $(".lb-strip"), title = $(".lb-title");

  let rows = [], ri = 0, ii = 0, tiled = false, zoomed = false;
  try { tiled = localStorage.getItem("lb-tiled") === "1"; } catch (e) { /* storage blocked */ }

  const row = () => rows[ri];
  const hasVideo = () => row().items.some((it) => it.isVideo);

  function mediaEl(it, big) {
    if (it.isVideo) {
      const v = document.createElement("video");
      v.src = it.full || it.thumb;
      v.muted = true; v.loop = true; v.playsInline = true; v.controls = true; v.preload = "auto";
      return v;
    }
    const img = document.createElement("img");
    img.src = it.thumb;
    img.alt = it.label;
    img.decoding = "async";
    if (big && it.full && it.full !== it.thumb) {
      // show the web copy at once, swap to the full-resolution file when it arrives
      const hi = new Image();
      hi.onload = () => { if (img.isConnected) { img.src = it.full; img.classList.add("lb-hires"); } };
      hi.src = it.full;
    }
    return img;
  }

  function caption(it, n) {
    const c = document.createElement("div");
    c.className = "lb-cap";
    c.innerHTML = `<b><span class="lb-key">${n}</span>${esc(it.label)}</b>${it.detail ? `<span>${esc(it.detail)}</span>` : ""}`;
    return c;
  }

  function esc(s) { return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

  function render(keepView) {
    const r = row(), it = r.items[ii];
    const prev = stage.querySelector("video");
    const t = prev ? prev.currentTime : 0, wasPlaying = prev && !prev.paused;
    const scroll = keepView && zoomed ? [stage.scrollLeft / Math.max(1, stage.scrollWidth - stage.clientWidth),
      stage.scrollTop / Math.max(1, stage.scrollHeight - stage.clientHeight)] : null;
    title.textContent = `${rowTitle(r)}  ·  ${tiled ? r.items.length + " alternatives" : (ii + 1) + " / " + r.items.length}`;
    $('[data-act="tile"]').classList.toggle("on", tiled);
    $('[data-act="zoom"]').classList.toggle("on", zoomed);
    $('[data-act="zoom"]').hidden = tiled;
    $('[data-act="play"]').hidden = !hasVideo();
    $('[data-act="prevrow"]').disabled = ri === 0;
    $('[data-act="nextrow"]').disabled = ri === rows.length - 1;
    const open = $(".lb-open");
    open.hidden = tiled;
    open.href = it.full || it.thumb;
    stage.className = "lb-stage" + (tiled ? " tiled" : "") + (zoomed && !tiled ? " zoomed" : "");
    stage.replaceChildren();

    if (tiled) {
      r.items.forEach((x, k) => {
        const cell = document.createElement("figure");
        cell.className = "lb-cell" + (k === ii ? " cur" : "");
        cell.appendChild(mediaEl(x, false));
        cell.appendChild(caption(x, k + 1));
        cell.addEventListener("click", (e) => {
          if (x.isVideo && e.target.tagName === "VIDEO") return;
          ii = k; tiled = false; saveTile(); render();
        });
        stage.appendChild(cell);
      });
      layoutTiles();
    } else {
      const cell = document.createElement("figure");
      cell.className = "lb-cell single";
      const m = mediaEl(it, true);
      cell.appendChild(m);
      cell.appendChild(caption(it, ii + 1));
      stage.appendChild(cell);
      if (it.isVideo) {
        m.addEventListener("loadedmetadata", () => {
          m.currentTime = Math.min(t, m.duration || t);
          if (wasPlaying) m.play().catch(() => {});
        }, { once: true });
      } else {
        m.addEventListener("click", () => { zoomed = !zoomed; render(true); });
        if (scroll) {
          const apply = () => {
            stage.scrollLeft = scroll[0] * (stage.scrollWidth - stage.clientWidth);
            stage.scrollTop = scroll[1] * (stage.scrollHeight - stage.clientHeight);
          };
          if (m.complete) apply(); else m.addEventListener("load", apply, { once: true });
        }
      }
    }

    strip.replaceChildren(...r.items.map((x, k) => {
      const b = document.createElement("button");
      b.className = "lb-chip" + (!tiled && k === ii ? " cur" : "");
      b.innerHTML = `<span class="lb-key">${k + 1}</span>${esc(x.label || "#" + (k + 1))}`;
      b.addEventListener("click", () => { ii = k; if (tiled) { tiled = false; saveTile(); } render(true); });
      return b;
    }));
    preload();
  }

  function preload() {
    const r = row();
    [ii - 1, ii + 1].forEach((k) => {
      const x = r.items[(k + r.items.length) % r.items.length];
      if (x && !x.isVideo) { const im = new Image(); im.src = x.thumb; }
    });
  }

  function layoutTiles() {
    const items = row().items, n = items.length;
    const W = stage.clientWidth - 16, H = stage.clientHeight - 16;
    const first = items[0];
    const ar = first.w && first.h ? first.w / first.h : 16 / 9;
    const capH = 44, gap = 8;
    let best = { cols: 1, size: 0 };
    for (let cols = 1; cols <= n; cols++) {
      const rowsN = Math.ceil(n / cols);
      const cw = (W - gap * (cols - 1)) / cols;
      const ch = (H - gap * (rowsN - 1)) / rowsN - capH;
      const w = Math.min(cw, ch * ar);
      if (w > best.size) best = { cols, size: w };
    }
    stage.style.setProperty("--tile-cols", best.cols);
    stage.style.setProperty("--tile-w", Math.floor(best.size) + "px");
  }

  function saveTile() { try { localStorage.setItem("lb-tiled", tiled ? "1" : "0"); } catch (e) { /* ignore */ } }

  function playAll() {
    const vs = [...stage.querySelectorAll("video")];
    if (!vs.length) return;
    const playing = vs.some((v) => !v.paused);
    vs.forEach((v) => { v.pause(); if (!playing) v.currentTime = 0; });
    if (!playing) Promise.all(vs.map((v) => v.play().catch(() => {})));
    $('[data-act="play"]').textContent = playing ? "▶ Play all" : "❚❚ Pause";
  }

  function open(r, i) {
    ri = r; ii = i; zoomed = false;
    lb.hidden = false;
    document.documentElement.classList.add("lb-open-doc");
    document.querySelectorAll("main video").forEach((v) => v.pause());
    render();
  }

  function close() {
    lb.hidden = true;
    stage.replaceChildren();
    document.documentElement.classList.remove("lb-open-doc");
  }

  function step(d) { const n = row().items.length; ii = (ii + d + n) % n; render(true); }
  function stepRow(d) {
    const nr = ri + d;
    if (nr < 0 || nr >= rows.length) return;
    ri = nr; ii = Math.min(ii, row().items.length - 1); zoomed = false; render();
    row().el.scrollIntoView({ block: "center" });
  }

  lb.addEventListener("click", (e) => {
    const b = e.target.closest("[data-act]");
    if (b) {
      const a = b.dataset.act;
      if (a === "close") close();
      else if (a === "tile") { tiled = !tiled; saveTile(); render(); }
      else if (a === "zoom") { zoomed = !zoomed; render(true); }
      else if (a === "play") playAll();
      else if (a === "prevrow") stepRow(-1);
      else if (a === "nextrow") stepRow(1);
      return;
    }
    if (e.target === stage) close();
  });

  document.addEventListener("keydown", (e) => {
    if (lb.hidden || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    if (k === "Escape") close();
    else if (k === "ArrowRight" || k === "l") { if (!tiled) step(1); }
    else if (k === "ArrowLeft" || k === "h") { if (!tiled) step(-1); }
    else if (k === "ArrowDown" || k === "j") stepRow(1);
    else if (k === "ArrowUp" || k === "k") stepRow(-1);
    else if (k === "t" || k === "T") { tiled = !tiled; saveTile(); render(); }
    else if ((k === "z" || k === "Z") && !tiled) { zoomed = !zoomed; render(true); }
    else if (k === " ") { if (hasVideo()) playAll(); else return; }
    else if (/^[1-9]$/.test(k) && +k <= row().items.length) { ii = +k - 1; if (tiled) { tiled = false; saveTile(); } render(true); }
    else return;
    e.preventDefault();
  });

  window.addEventListener("resize", () => { if (!lb.hidden && tiled) layoutTiles(); });

  // ------------------------------------------------------------------ hook up the page
  function init() {
    rows = collectRows();
    rows.forEach((r, ri_) => r.items.forEach((it, i_) => {
      const el = it.el;
      el.classList.add("lb-able");
      const a = el.closest("a");
      const target = a || el;
      target.addEventListener("click", (e) => {
        if (it.isVideo) {
          // leave the native control bar usable
          const rect = el.getBoundingClientRect();
          if (e.clientY > rect.bottom - 48) return;
        }
        e.preventDefault();
        open(ri_, i_);
      });
      // explicit expand affordance (videos especially), pinned to the media's corner
      const box = document.createElement("span");
      box.className = "lb-wrap";
      target.parentNode.insertBefore(box, target);
      box.appendChild(target);
      const x = document.createElement("button");
      x.className = "lb-expand";
      x.type = "button";
      x.title = "View full size and compare";
      x.textContent = "⤢";
      x.addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); open(ri_, i_); });
      box.appendChild(x);
    }));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
