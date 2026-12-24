/* Comfy Tatami material viewer (tatami.html). Plain WebGL 1, no library.
   Renders one material's maps on a tilted plane or a sphere, ray-traced in the fragment
   shader: GGX specular with the roughness map, Lambert diffuse with the basecolor map,
   the normal map in tangent space, parallax from the height map and AO on the ambient term.
   Materials come from <script type="application/json" id="tat-data">. */
(function () {
  "use strict";
  const data = JSON.parse(document.getElementById("tat-data").textContent);
  const root = document.getElementById("tat-viewer");
  if (!root || !data.materials.length) return;
  const canvas = root.querySelector("canvas");
  const gl = canvas.getContext("webgl", { antialias: false, preserveDrawingBuffer: false });
  if (!gl) { root.querySelector(".tv-msg").textContent = "WebGL is not available in this browser."; return; }

  const VS = "attribute vec2 p; varying vec2 v; void main(){ v = p; gl_Position = vec4(p, 0.0, 1.0); }";
  const FS = `
precision highp float;
varying vec2 v;
uniform sampler2D tBase, tNorm, tHeight, tRough, tAO, tInput;
uniform vec2 uRes;
uniform int uShape;        // 0 plane, 1 sphere
uniform int uShow;         // 0 lit, 1 input, 2 basecolor, 3 normal, 4 height, 5 roughness, 6 ao
uniform float uTile, uYaw, uPitch, uZoom, uHScale, uFlipY, uExposure;
uniform vec3 uLight;
uniform float uUseN, uUseAO, uUseR, uUseP;
const float PI = 3.14159265;
vec3 toLin(vec3 c){ return pow(c, vec3(2.2)); }
float hgt(vec2 uv){ return texture2D(tHeight, uv).r; }
vec2 parallax(vec2 uv, vec3 vT){
  // steep parallax, 16 layers: walk down the height field along the view ray
  if (uUseP < 0.5 || uHScale <= 0.0) return uv;
  float n = 16.0, layer = 1.0 / n, d = 0.0;
  vec2 dUV = -vT.xy / max(vT.z, 0.15) * uHScale * 0.06 / n;
  vec2 cur = uv; float h = 1.0 - hgt(cur);
  for (int i = 0; i < 16; i++) { if (d >= h) break; cur += dUV; d += layer; h = 1.0 - hgt(cur); }
  return cur;
}
vec3 shade(vec2 uv, vec3 N0, vec3 T, vec3 B, vec3 V, vec3 L){
  vec3 vT = vec3(dot(V, T), dot(V, B), dot(V, N0));
  uv = parallax(uv, vT);
  vec3 nm = texture2D(tNorm, uv).rgb * 2.0 - 1.0; nm.y *= uFlipY;
  vec3 N = uUseN > 0.5 ? normalize(T * nm.x + B * nm.y + N0 * max(nm.z, 0.05)) : N0;
  vec3 base = toLin(texture2D(tBase, uv).rgb);
  if (uShow == 1) return toLin(texture2D(tInput, uv).rgb);
  if (uShow == 2) return base;
  if (uShow == 3) return toLin(texture2D(tNorm, uv).rgb);
  if (uShow == 4) return toLin(vec3(hgt(uv)));
  if (uShow == 5) return toLin(texture2D(tRough, uv).rrr);
  if (uShow == 6) return toLin(texture2D(tAO, uv).rrr);
  float r = uUseR > 0.5 ? clamp(texture2D(tRough, uv).r, 0.04, 1.0) : 0.6;
  float ao = uUseAO > 0.5 ? texture2D(tAO, uv).r : 1.0;
  vec3 H = normalize(L + V);
  float NL = max(dot(N, L), 0.0), NV = max(dot(N, V), 1e-3), NH = max(dot(N, H), 0.0), VH = max(dot(V, H), 0.0);
  float a = r * r, a2 = a * a, dd = NH * NH * (a2 - 1.0) + 1.0;
  float D = a2 / (PI * dd * dd);
  float k = (r + 1.0) * (r + 1.0) / 8.0;
  float G = (NL / (NL * (1.0 - k) + k)) * (NV / (NV * (1.0 - k) + k));
  float F = 0.04 + 0.96 * pow(1.0 - VH, 5.0);
  vec3 spec = vec3(D * G * F / max(4.0 * NL * NV, 1e-3));
  vec3 diff = base * (1.0 - F) / PI;
  vec3 amb = base * 0.22 * ao + vec3(0.03) * ao;
  return (diff + spec) * NL * 3.2 + amb;
}
void main(){
  vec2 q = v * vec2(uRes.x / uRes.y, 1.0);
  // camera orbiting the origin
  float cy = cos(uYaw), sy = sin(uYaw), cp = cos(uPitch), sp = sin(uPitch);
  vec3 ro = vec3(cy * cp, sy * cp, sp) * 3.2;
  vec3 fw = normalize(-ro), rt = normalize(cross(fw, vec3(0.0, 0.0, 1.0))), up = cross(rt, fw);
  vec3 rd = normalize(fw * 1.9 * uZoom + rt * q.x + up * q.y);
  vec3 col = vec3(0.0); float alpha = 1.0;
  if (uShape == 0) {
    float t = -ro.z / rd.z;
    if (rd.z >= 0.0 || t < 0.0) { gl_FragColor = vec4(0.0); return; }
    vec3 hp = ro + rd * t;
    if (max(abs(hp.x), abs(hp.y)) > 1.25) { gl_FragColor = vec4(0.0); return; }
    vec2 uv = (hp.xy / 2.5 + 0.5) * uTile; uv.y = uTile - uv.y;
    col = shade(uv, vec3(0.0, 0.0, 1.0), vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), -rd, normalize(uLight));
  } else {
    float b = dot(ro, rd), c = dot(ro, ro) - 1.0, h = b * b - c;
    if (h < 0.0) { gl_FragColor = vec4(0.0); return; }
    vec3 p = ro + rd * (-b - sqrt(h)), n = normalize(p);
    vec2 uv = vec2(atan(n.y, n.x) / (2.0 * PI) + 0.5, acos(clamp(n.z, -1.0, 1.0)) / PI) * vec2(2.0, 1.0) * uTile;
    vec3 T = normalize(vec3(-n.y, n.x, 0.0) + 1e-5), B = cross(n, T);
    col = shade(uv, n, T, -B, -rd, normalize(uLight));
  }
  if (uShow == 0) col = vec3(1.0) - exp(-col * uExposure);
  gl_FragColor = vec4(pow(col, vec3(1.0 / 2.2)), alpha);
}`;

  function sh(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog); gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const U = {};
  ["tBase", "tNorm", "tHeight", "tRough", "tAO", "tInput", "uRes", "uShape", "uShow", "uTile", "uYaw", "uPitch", "uZoom",
   "uHScale", "uFlipY", "uExposure", "uLight", "uUseN", "uUseAO", "uUseR", "uUseP"].forEach(n => U[n] = gl.getUniformLocation(prog, n));
  const SLOTS = ["basecolor", "normal", "height", "roughness", "ao", "input"];
  const UN = ["tBase", "tNorm", "tHeight", "tRough", "tAO", "tInput"];
  SLOTS.forEach((s, i) => gl.uniform1i(U[UN[i]], i));

  // power-of-two textures (the site serves 1024² maps) so REPEAT and mipmaps work in WebGL 1
  const cache = {};
  function tex(url) {
    if (cache[url]) return cache[url];
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 255, 255]));
    const p = new Promise((res, rej) => {
      const im = new Image();
      im.onload = () => {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, im);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
        res(t);
      };
      im.onerror = rej;
      im.src = url;
    });
    cache[url] = { t, p };
    return cache[url];
  }

  const st = { mat: 0, shape: 0, show: 0, tile: 1, yaw: -1.2, pitch: 0.85, zoom: 1.0, hscale: 1.0, flipY: data.flipY,
               exposure: 1.0, useN: 1, useAO: 1, useR: 1, useP: 1, lightAz: 0.6, lightEl: 0.55, orbit: true, dirty: true };
  let bound = [];
  async function select(i) {
    st.mat = i;
    const m = data.materials[i];
    const ts = SLOTS.map(s => tex(m.maps[s] || m.maps.basecolor));
    root.querySelector(".tv-msg").textContent = "loading " + m.label + "…";
    await Promise.all(ts.map(x => x.p)).catch(() => {});
    if (st.mat !== i) return;
    bound = ts.map(x => x.t);
    root.querySelector(".tv-msg").textContent = "";
    root.querySelectorAll(".tv-mats button").forEach((b, j) => b.setAttribute("aria-pressed", String(j === i)));
    root.querySelector(".tv-title").textContent = m.label;
    root.querySelector(".tv-sub").innerHTML = m.sub || "";
    if (!m.tiles && st.tile > 1) { st.tile = 1; sync(); }
    st.dirty = true;
    // warm the neighbours
    [i + 1, i - 1].forEach(j => { const n = data.materials[(j + data.materials.length) % data.materials.length];
      SLOTS.forEach(s => n.maps[s] && tex(n.maps[s])); });
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; st.dirty = true; }
  }
  let last = performance.now();
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.1); last = now;
    if (st.orbit && !document.hidden) { st.lightAz += dt * 0.6; st.dirty = true; }
    resize();
    if (st.dirty && bound.length) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      bound.forEach((t, k) => { gl.activeTexture(gl.TEXTURE0 + k); gl.bindTexture(gl.TEXTURE_2D, t); });
      gl.uniform2f(U.uRes, canvas.width, canvas.height);
      gl.uniform1i(U.uShape, st.shape); gl.uniform1i(U.uShow, st.show);
      gl.uniform1f(U.uTile, st.tile); gl.uniform1f(U.uYaw, st.yaw); gl.uniform1f(U.uPitch, st.pitch);
      gl.uniform1f(U.uZoom, st.zoom); gl.uniform1f(U.uHScale, st.hscale); gl.uniform1f(U.uFlipY, st.flipY);
      gl.uniform1f(U.uExposure, st.exposure);
      gl.uniform1f(U.uUseN, st.useN); gl.uniform1f(U.uUseAO, st.useAO); gl.uniform1f(U.uUseR, st.useR); gl.uniform1f(U.uUseP, st.useP);
      const ce = Math.cos(st.lightEl);
      gl.uniform3f(U.uLight, Math.cos(st.lightAz) * ce, Math.sin(st.lightAz) * ce, Math.sin(st.lightEl));
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      st.dirty = false;
    }
    requestAnimationFrame(frame);
  }

  // camera: drag to orbit, wheel / pinch to zoom; shift-drag (or the light slider) moves the light
  let drag = null;
  canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, light: e.shiftKey }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => {
    if (!drag) return;
    const dx = (e.clientX - drag.x) / canvas.clientWidth, dy = (e.clientY - drag.y) / canvas.clientHeight;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.light) { st.lightAz -= dx * 6; st.lightEl = Math.min(1.5, Math.max(0.05, st.lightEl + dy * 3)); st.orbit = false; sync(); }
    else { st.yaw -= dx * 4; st.pitch = Math.min(1.55, Math.max(0.12, st.pitch + dy * 3)); }
    st.dirty = true;
  });
  canvas.addEventListener("pointerup", () => drag = null);
  canvas.addEventListener("wheel", e => { e.preventDefault(); st.zoom = Math.min(4, Math.max(0.6, st.zoom * Math.exp(-e.deltaY * 0.0015))); st.dirty = true; }, { passive: false });

  // controls
  function seg(name, opts, get, set) {
    const w = root.querySelector('[data-ctl="' + name + '"]');
    opts.forEach(([val, label]) => {
      const b = document.createElement("button"); b.type = "button"; b.textContent = label; b.dataset.v = val;
      b.addEventListener("click", () => { set(val); sync(); st.dirty = true; });
      w.appendChild(b);
    });
    return () => w.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(String(get()) === b.dataset.v)));
  }
  const syncs = [
    seg("shape", [["0", "Plane"], ["1", "Sphere"]], () => st.shape, v => st.shape = +v),
    seg("show", [["0", "Lit"], ["1", "Input"], ["2", "Basecolor"], ["3", "Normal"], ["4", "Height"], ["5", "Roughness"], ["6", "AO"]],
        () => st.show, v => st.show = +v),
    seg("tile", [["1", "1×"], ["2", "2×"], ["3", "3×"]], () => st.tile, v => st.tile = +v),
  ];
  const checks = { useN: "Normal", useP: "Height (parallax)", useR: "Roughness", useAO: "AO", orbit: "Orbit light" };
  const cw = root.querySelector('[data-ctl="maps"]');
  Object.entries(checks).forEach(([k, label]) => {
    const l = document.createElement("label"), c = document.createElement("input");
    c.type = "checkbox"; c.checked = !!st[k];
    c.addEventListener("change", () => { st[k] = k === "orbit" ? c.checked : (c.checked ? 1 : 0); st.dirty = true; });
    l.appendChild(c); l.append(" " + label); cw.appendChild(l);
    syncs.push(() => { c.checked = !!st[k]; });
  });
  function slider(name, get, set) {
    const r = root.querySelector('[data-ctl="' + name + '"]');
    r.addEventListener("input", () => { set(+r.value); st.dirty = true; if (name === "light") st.orbit = false; sync(); });
    syncs.push(() => { r.value = get(); });
  }
  slider("hscale", () => st.hscale, v => st.hscale = v);
  slider("light", () => st.lightEl, v => st.lightEl = v);
  slider("exposure", () => st.exposure, v => st.exposure = v);
  function sync() { syncs.forEach(f => f()); }

  const mats = root.querySelector(".tv-mats");
  data.materials.forEach((m, i) => {
    const b = document.createElement("button"); b.type = "button"; b.title = m.label;
    b.innerHTML = '<img alt="" loading="lazy" src="' + m.thumb + '"><span>' + m.label + "</span>";
    b.addEventListener("click", () => select(i));
    mats.appendChild(b);
  });
  // deep link: tatami.html#view=<id> from the material sections
  function fromHash() {
    const m = /view=([\w-]+)/.exec(location.hash);
    if (!m) return false;
    const i = data.materials.findIndex(x => x.id === m[1]);
    if (i >= 0) { select(i); root.scrollIntoView({ behavior: "smooth", block: "start" }); return true; }
    return false;
  }
  window.addEventListener("hashchange", fromHash);
  sync();
  if (!fromHash()) select(0);
  requestAnimationFrame(frame);
})();
