#!/usr/bin/env python3
"""Generic UI-format -> API-format flattener for ComfyUI subgraph workflows.

Written for the LTX-2.5 IC-LoRA templates, which are 6-10 nested subgraphs deep and
far too large to hand-flatten the way workflows/ltx-2.5/build_workflow.py does for
T2V/I2V.

Pipeline:
  1. inline   -- recursively splice `definitions.subgraphs` into one flat UI graph.
  2. widgets  -- map each node's positional `widgets_values` onto named inputs using
                 /object_info (handles COMFY_DYNAMICCOMBO_V3 and control_after_generate).
                 THE TRAP: where a node input has a `widget` key AND a non-null link,
                 the widget value is a DEAD placeholder and the link wins.
  3. fold     -- constant-fold the pure control-flow nodes (Primitive*, Reroute,
                 ComfySwitchNode, ComfyNotNode, StringContains, ComfyMathExpression,
                 LTXFloatToInt) so unused branches -- notably the GemmaAPITextEncode
                 cloud path -- are pruned out of the graph entirely.
  4. prune    -- keep only nodes reachable from output nodes (SaveVideo/SaveImage...).
  5. emit     -- {id: {class_type, inputs}}.
"""
import json
import math
import os
import re
import sys

from lanes import lane

HERE = os.path.dirname(os.path.abspath(__file__))
OBJECT_INFO = os.path.join(HERE, "object_info.json")

# Frontend-only or display-only nodes: never emitted.
DROP_TYPES = {"MarkdownNote", "Note", "PreviewAny", "PreviewImage", "PreviewAudio"}
# Nodes we resolve at build time rather than emitting.
FOLD_TYPES = {
    "Reroute", "PrimitiveInt", "PrimitiveFloat", "PrimitiveString",
    "PrimitiveStringMultiline", "PrimitiveBoolean", "ComfySwitchNode",
    "ComfyNotNode", "StringContains", "ComfyMathExpression", "LTXFloatToInt",
}
OUTPUT_TYPES = {"SaveVideo", "SaveImage", "SaveAudio", "SaveWEBM", "SaveAnimatedWEBP"}

WIDGET_SCALARS = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


class Const:
    """A build-time-known value."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __repr__(self):
        return "Const(%r)" % (self.v,)


class Ref:
    """A runtime link: output `slot` of emitted node `nid`."""
    __slots__ = ("nid", "slot")

    def __init__(self, nid, slot):
        self.nid, self.slot = nid, slot

    def as_link(self):
        return [str(self.nid), self.slot]

    def __repr__(self):
        return "Ref(%s,%d)" % (self.nid, self.slot)


# --------------------------------------------------------------------------- object_info

_OI = None


def oi():
    """The server's node schema.

    Cached in object_info.json beside this file (~5 MB, deliberately not committed
    since it is a property of the running server, not of the repo). If the cache is
    absent it is fetched from $COMFY and written, so a fresh checkout works with no
    manual step as long as ComfyUI is up.
    """
    global _OI
    if _OI is None:
        if not os.path.exists(OBJECT_INFO):
            import urllib.request
            url = lane()[0] + "/object_info"
            sys.stderr.write("fetching %s -> %s\n" % (url, OBJECT_INFO))
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            open(OBJECT_INFO, "wb").write(data)
        _OI = json.load(open(OBJECT_INFO))
    return _OI


def _is_widget(typ, opts):
    if opts.get("forceInput") or opts.get("force_input"):
        return False
    if isinstance(typ, list):
        return True
    if not isinstance(typ, str):
        return False
    # A comma union of scalars ("FLOAT,INT") is still a widget and still consumes a
    # widgets_values slot; a union of tensor types ("IMAGE,MASK") is a socket.
    parts = [p.strip() for p in typ.split(",")]
    return bool(parts) and all(p in WIDGET_SCALARS for p in parts)


def widget_plan(class_type):
    """Ordered plan of what `widgets_values` positions mean for this class.

    Returns a list of steps; each is one of
      ("w", name, opts)          -- one positional value -> inputs[name]
      ("dyn", name, opts)        -- one value = option key, then that option's sub-widgets
    """
    d = oi().get(class_type)
    if d is None:
        return None
    spec = d["input"]
    order = list(d.get("input_order", {}).get("required", []))
    order += list(d.get("input_order", {}).get("optional", []))
    plan = []
    for name in order:
        s = spec.get("required", {}).get(name) or spec.get("optional", {}).get(name)
        if s is None:
            continue
        typ = s[0]
        opts = s[1] if len(s) > 1 else {}
        if not isinstance(opts, dict):
            opts = {}
        if typ == "COMFY_DYNAMICCOMBO_V3":
            plan.append(("dyn", name, opts))
        elif _is_widget(typ, opts):
            plan.append(("w", name, opts))
    return plan


def _dyn_sub_plan(opts, key):
    """Sub-widget names for the selected option of a dynamic combo."""
    for o in opts.get("options", []):
        if o.get("key") != key:
            continue
        sub = o.get("inputs", {})
        out = []
        for sname in list(sub.get("required", {})) + list(sub.get("optional", {})):
            ss = sub.get("required", {}).get(sname) or sub.get("optional", {}).get(sname)
            st = ss[0]
            sopts = ss[1] if len(ss) > 1 else {}
            if not isinstance(sopts, dict):
                sopts = {}
            if _is_widget(st, sopts):
                out.append((sname, sopts))
        return out
    return []


WIDGET_MISMATCH = []


def map_widgets(class_type, widgets_values):
    """positional widgets_values -> {input_name: value}. Best effort, never raises."""
    vals = list(widgets_values or [])
    plan = widget_plan(class_type)
    if plan is None:
        return {}
    out, i = {}, 0
    for step in plan:
        kind, name, opts = step
        if i >= len(vals):
            break
        if kind == "dyn":
            key = vals[i]
            i += 1
            out[name] = key
            for sname, sopts in _dyn_sub_plan(opts, key):
                if i >= len(vals):
                    break
                out["%s.%s" % (name, sname)] = vals[i]
                i += 1
                if sopts.get("control_after_generate"):
                    i += 1
        else:
            out[name] = vals[i]
            i += 1
            # a seed-style widget stores an extra "fixed"/"randomize" control value
            if opts.get("control_after_generate"):
                i += 1
    # A leftover or short read means the plan disagrees with what the frontend
    # stored -- every value after that point is suspect. Surfaced, never silent.
    if i != len(vals):
        WIDGET_MISMATCH.append((class_type, len(vals), i, list(out)))
    return out


# --------------------------------------------------------------------------- inlining

def _sg_widget_inputs(sgdef):
    """Which of a subgraph def's boundary inputs are widget-promoted, in order."""
    out = []
    for inp in sgdef.get("inputs", []):
        if _is_widget(inp.get("type"), {}):
            out.append(inp["name"])
    return out


class Inliner:
    """Splices subgraph definitions into a single flat UI-level graph."""

    def __init__(self, wf):
        self.wf = wf
        self.subgraphs = {s["id"]: s for s in wf.get("definitions", {}).get("subgraphs", [])}
        self.nodes = {}      # uid -> node dict (with 'uid', 'class_type', 'path')
        self.sg_out = {}     # (prefix, instance_id, slot) -> raw producer
        self._n = 0

    def _uid(self):
        self._n += 1
        return self._n

    def run(self):
        self._inline(self.wf["nodes"], self.wf.get("links", []), prefix="",
                     boundary_in=None, boundary_out=None)
        # Global dereference: subgraph instances may be wired to each other across
        # scopes, so ("sg_out", ...) placeholders can only be resolved once every
        # scope has been inlined.
        for n in self.nodes.values():
            n["links"] = {k: self.deref(v) for k, v in n.get("links", {}).items()}
            n["links"] = {k: v for k, v in n["links"].items() if v is not None}
        return self.nodes, self.sg_out

    def deref(self, prod, _depth=0):
        while prod is not None and prod[0] == "sg_out":
            if _depth > 100:
                return None
            prod = self.sg_out.get(prod[1])
            _depth += 1
        return prod

    def _inline(self, nodes, links, prefix, boundary_in, boundary_out):
        """boundary_in: {slot_index: source} for -10; boundary_out: dict filled with
        {slot_index: (uid, slot)} produced at -20."""
        byid = {n["id"]: n for n in nodes}
        uid_of = {}
        # link index: target -> source
        srcs = {}
        for l in links:
            if isinstance(l, list):  # legacy array form
                lid, oid, oslot, tid, tslot = l[0], l[1], l[2], l[3], l[4]
            else:
                oid, oslot, tid, tslot = l["origin_id"], l["origin_slot"], l["target_id"], l["target_slot"]
            srcs[(tid, tslot)] = (oid, oslot)

        # first pass: allocate uids for real (non-subgraph) nodes
        for n in nodes:
            t = n["type"]
            if t in self.subgraphs or t in DROP_TYPES:
                continue
            u = self._uid()
            uid_of[n["id"]] = u
            self.nodes[u] = {
                "uid": u, "class_type": t, "path": prefix + str(n["id"]),
                "raw": n,
            }

        # resolve a (node_id, slot) reference in THIS scope to a global producer
        def resolve_out(oid, oslot):
            if oid == -10:  # subgraph boundary input
                return boundary_in.get(oslot) if boundary_in else None
            n = byid.get(oid)
            if n is None:
                return None
            t = n["type"]
            if t in self.subgraphs:
                return ("sg_out", (prefix, oid, oslot))
            if t in DROP_TYPES:
                return None
            return ("node", (uid_of[n["id"]], oslot))

        # ---- inline nested subgraph instances ----
        def instance_inputs(n, sgdef):
            """Build boundary_in for a subgraph instance: slot -> producer/const."""
            bi = {}
            wnames = _sg_widget_inputs(sgdef)
            wvals = list(n.get("widgets_values") or [])
            wmap = dict(zip(wnames, wvals))
            # the instance's own inputs list tells us what is actually linked
            linked = {}
            for idx, inp in enumerate(n.get("inputs", []) or []):
                if inp.get("link") is not None:
                    linked[inp.get("name")] = True
            for slot, binp in enumerate(sgdef.get("inputs", [])):
                name = binp["name"]
                s = srcs.get((n["id"], slot))
                if s is not None:
                    bi[slot] = resolve_out(*s)
                elif name in wmap:
                    bi[slot] = ("const", wmap[name])
                else:
                    bi[slot] = None
            return bi

        for n in nodes:
            if n["type"] not in self.subgraphs:
                continue
            sgdef = self.subgraphs[n["type"]]
            bi = instance_inputs(n, sgdef)
            bo = {}
            self._inline(sgdef.get("nodes", []), sgdef.get("links", []),
                         prefix=prefix + str(n["id"]) + "/", boundary_in=bi, boundary_out=bo)
            for slot, prod in bo.items():
                self.sg_out[(prefix, n["id"], slot)] = prod

        # ---- wire real nodes ----
        for n in nodes:
            t = n["type"]
            if t in self.subgraphs or t in DROP_TYPES:
                continue
            u = uid_of[n["id"]]
            wmap = map_widgets(t, n.get("widgets_values")) if t not in ("Reroute",) else {}
            ins = {}
            # named socket / widget-input links, in the node's declared input order
            for slot, inp in enumerate(n.get("inputs", []) or []):
                name = inp.get("name")
                s = srcs.get((n["id"], slot))
                if s is None:
                    continue
                ins[name] = resolve_out(*s)   # link WINS over widgets_values (the trap)
                wmap.pop(name, None)
            self.nodes[u]["links"] = ins
            self.nodes[u]["widgets"] = wmap
            self.nodes[u]["slotnames"] = [i.get("name") for i in (n.get("inputs") or [])]

        # ---- record boundary outputs of this scope ----
        if boundary_out is not None:
            for l in links:
                if isinstance(l, list):
                    oid, oslot, tid, tslot = l[1], l[2], l[3], l[4]
                else:
                    oid, oslot, tid, tslot = l["origin_id"], l["origin_slot"], l["target_id"], l["target_slot"]
                if tid == -20:
                    boundary_out[tslot] = resolve_out(oid, oslot)


# --------------------------------------------------------------------------- folding

def _num(v):
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def eval_expr(expr, values):
    """ComfyMathExpression: a/b/c... named scalars, python-ish arithmetic."""
    env = {"floor": math.floor, "ceil": math.ceil, "round": round, "min": min,
           "max": max, "abs": abs, "int": int, "float": float, "sqrt": math.sqrt,
           "pow": pow, "log": math.log, "exp": math.exp}
    env.update(values)
    e = expr.strip()
    e = re.sub(r"\btrue\b", "True", e)
    e = re.sub(r"\bfalse\b", "False", e)
    return eval(e, {"__builtins__": {}}, env)  # noqa: S307 - build-time, local template


class Folder:
    def __init__(self, nodes, overrides=None):
        self.nodes = nodes
        self.overrides = overrides or {}
        self.cache = {}
        self.emitted = {}
        self.notes = []

    def value(self, prod):
        """prod -> Const | Ref | None"""
        if prod is None:
            return None
        kind, payload = prod
        if kind == "const":
            return Const(payload)
        uid, slot = payload
        n = self.nodes[uid]
        ct = n["class_type"]
        if ct in FOLD_TYPES:
            return self._fold(uid, slot)
        self.emit(uid)
        return Ref(uid, slot)

    def _in(self, n, name):
        """Named input of node n as Const/Ref/None."""
        if name in n.get("links", {}):
            return self.value(n["links"][name])
        if name in n.get("widgets", {}):
            return Const(n["widgets"][name])
        return None

    def _fold(self, uid, slot):
        key = (uid, slot)
        if key in self.cache:
            return self.cache[key]
        self.cache[key] = None  # cycle guard
        n = self.nodes[uid]
        ct = n["class_type"]
        r = None
        if ct == "Reroute":
            links = list(n.get("links", {}).values())
            r = self.value(links[0]) if links else None
        elif ct.startswith("Primitive"):
            v = self._in(n, "value")
            r = v
        elif ct == "ComfySwitchNode":
            sw = self._in(n, "switch")
            if isinstance(sw, Const):
                r = self._in(n, "on_true" if bool(sw.v) else "on_false")
            else:
                self.notes.append("uid %s: ComfySwitchNode switch is not build-time "
                                  "constant; kept as a live node" % uid)
                self.emit(uid)
                r = Ref(uid, slot)
        elif ct == "ComfyNotNode":
            v = self._in(n, "value")
            r = Const(not bool(v.v)) if isinstance(v, Const) else None
        elif ct == "StringContains":
            s, sub = self._in(n, "string"), self._in(n, "substring")
            cs = self._in(n, "case_sensitive")
            if isinstance(s, Const) and isinstance(sub, Const):
                a, b = str(s.v), str(sub.v)
                if not (isinstance(cs, Const) and cs.v):
                    a, b = a.lower(), b.lower()
                r = Const(b in a)
        elif ct == "LTXFloatToInt":
            a = self._in(n, "a")
            r = Const(int(_num(a.v))) if isinstance(a, Const) else None
        elif ct == "ComfyMathExpression":
            expr = self._in(n, "expression")
            names = "abcdefghijklmnopqrstuvwxyz"
            vals, ok = {}, isinstance(expr, Const)
            for i, nm in enumerate(names):
                got = None
                for cand in (nm, "values.%s" % nm, "value%s" % ("" if i == 0 else "_%d" % i)):
                    if cand in n.get("links", {}) or cand in n.get("widgets", {}):
                        got = self._in(n, cand)
                        break
                if got is None:
                    continue
                if not isinstance(got, Const):
                    ok = False
                    break
                vals[nm] = _num(got.v)
            if ok:
                try:
                    out = eval_expr(str(expr.v), vals)
                    r = Const([float(out), int(out), bool(out)][slot] if slot < 3 else out)
                except Exception as e:                      # pragma: no cover
                    self.notes.append("uid %s: expression %r failed: %s" % (uid, expr.v, e))
        if r is None and ct in FOLD_TYPES and ct != "ComfySwitchNode":
            # Not constant-foldable (an input is only known at runtime, e.g. a frame
            # count derived from GetVideoComponents). These are all real backend
            # nodes, so emit rather than drop -- dropping would silently delete a
            # required input.
            self.notes.append("uid %s (%s) depends on runtime values; emitted live"
                              % (uid, ct))
            self.emit(uid)
            r = Ref(uid, slot)
        self.cache[key] = r
        return r

    def emit(self, uid):
        if uid in self.emitted:
            return
        n = self.nodes[uid]
        self.emitted[uid] = {"class_type": n["class_type"], "inputs": {}}
        ins = {}
        for name, prod in n.get("links", {}).items():
            v = self.value(prod)
            if isinstance(v, Ref):
                ins[name] = v.as_link()
            elif isinstance(v, Const):
                ins[name] = v.v
        for name, v in n.get("widgets", {}).items():
            ins.setdefault(name, v)
        ov = self.overrides.get(n["path"]) or self.overrides.get(str(uid))
        if ov:
            ins.update(ov)
        self.emitted[uid]["inputs"] = ins


def flatten(wf, overrides=None, roots=None):
    nodes, _ = Inliner(wf).run()
    f = Folder(nodes, overrides)
    root_uids = [u for u, n in nodes.items()
                 if n["class_type"] in (roots or OUTPUT_TYPES)]
    for u in root_uids:
        f.emit(u)
    graph = {}
    for uid, node in f.emitted.items():
        graph[str(uid)] = node
    return graph, nodes, f.notes
