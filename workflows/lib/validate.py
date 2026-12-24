#!/usr/bin/env python3
"""Static validator for API-format ComfyUI prompts. Never submits anything.

Catches, against the LIVE /object_info of the running server:

  1. class_type exists          -- every node's class is registered.
  2. links are well formed      -- ["<node_id>", <slot>]; target node exists; slot is
                                   within that class's declared output count.
  3. link types match           -- producer output type vs consumer declared input
                                   type, including "A,B" unions, "*", and
                                   COMFY_MATCHTYPE_V3 templates.
  4. required inputs present    -- after expanding COMFY_DYNAMICCOMBO_V3 options and
                                   COMFY_AUTOGROW_V3 names exactly the way
                                   comfy_api/latest/_io.py:parse_class_inputs does,
                                   so `resize_type.shorter_size` / `values.a` are
                                   checked as the real required inputs they are.
  5. literal types plausible    -- INT/FLOAT/STRING/BOOLEAN literals are the right
                                   Python type, and numeric values are within
                                   declared min/max.
  6. COMBO values are legal     -- every combo literal is in the server's option
                                   list. This is what actually proves a model file
                                   exists AND is in the right category: `lora_name`
                                   options come from models/loras, `model_name` for
                                   the LTX upscaler from models/latent_upscale_models,
                                   LoadVideo.file from input/, and so on.
  7. no unknown inputs          -- an input name the class does not declare is
                                   usually a mis-mapped widget.
  8. graph is acyclic and has at least one output node.

What it CANNOT check, and where the real risk therefore is: anything decided at
runtime. Frame counts read off a source video (GetImageSize.batch_size) are never
seen here, so the `length % 8 == 1` grid, the 1000-frame cap, mask/source frame
alignment, and VRAM/host-RAM headroom are all outside its reach.
"""
import argparse
import json
import os
import sys
import urllib.request

from lanes import lane

HERE = os.path.dirname(os.path.abspath(__file__))
WIDGET_SCALARS = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
INPUT_FILE_NODES = {"LoadImage", "LoadImageMask", "LoadVideo", "LoadAudio"}
PY = {"INT": int, "FLOAT": (int, float), "STRING": str, "BOOLEAN": bool}


def load_object_info(url=None, path=None):
    if url:
        with urllib.request.urlopen(url.rstrip("/") + "/object_info", timeout=60) as r:
            return json.load(r)
    return json.load(open(path or os.path.join(HERE, "object_info.json")))


# ----------------------------------------------------------------- schema expansion

def expand(spec, live):
    """Mirror of parse_class_inputs: -> ({name: (type, opts, required)}).

    `live` is the node's actual inputs dict; dynamic inputs only materialise the
    branch the live values select, exactly as the server does.
    """
    out = {}

    def walk(d, prefix, required_ctx):
        for kind in ("required", "optional"):
            for name, val in (d.get(kind) or {}).items():
                req = required_ctx and kind == "required"
                typ = val[0]
                opts = val[1] if len(val) > 1 and isinstance(val[1], dict) else {}
                full = ".".join(prefix + [name])
                if typ == "COMFY_DYNAMICCOMBO_V3":
                    out[full] = (typ, opts, req)
                    key = live.get(full)
                    for o in opts.get("options", []):
                        if o.get("key") == key:
                            walk(o.get("inputs", {}), prefix + [name], req)
                            break
                elif typ == "COMFY_AUTOGROW_V3":
                    tpl = opts.get("template", {})
                    names = tpl.get("names") or [
                        "%s%d" % (tpl.get("prefix", ""), i) for i in range(tpl.get("max", 0))]
                    mn = tpl.get("min", 1)
                    inner = tpl.get("input", {})
                    ikind = "required" if inner.get("required") else "optional"
                    ival = list((inner.get(ikind) or {}).values())
                    ival = ival[0] if ival else ("*", {})
                    for i, nm in enumerate(names):
                        out[".".join(prefix + [name, nm])] = (
                            ival[0], ival[1] if len(ival) > 1 else {},
                            req and i < mn and ikind == "required")
                else:
                    out[full] = (typ, opts, req)

    walk(spec, [], True)
    return out


def types_of(typ):
    if isinstance(typ, list):
        return {"COMBO"}
    if not isinstance(typ, str):
        return {"*"}
    return {p.strip() for p in typ.split(",")}


def compatible(produced, declared, opts):
    """Is a link producing `produced` acceptable on an input declared `declared`?

    Limitation: match-type resolution is NOT simulated. A node whose output type is
    itself COMFY_MATCHTYPE_V3 (Resize -> Resize chains) is accepted against any
    input, so a genuinely mismatched match-type chain would slip through.
    """
    if "COMFY_MATCHTYPE_V3" in types_of(produced):
        return True
    if declared == "COMFY_MATCHTYPE_V3":
        allowed = (opts.get("template") or {}).get("allowed_types", "*")
        if allowed in ("*", "", None):
            return True
        return bool(types_of(produced) & types_of(allowed)) or "*" in types_of(produced)
    d, p = types_of(declared), types_of(produced)
    if "*" in d or "*" in p:
        return True
    if "COMFY_MATCHTYPE_V3" in p:      # producer is itself polymorphic
        return True
    if d & p:
        return True
    # a COMBO socket accepts a string; numeric widgets accept each other
    if d <= WIDGET_SCALARS and p <= WIDGET_SCALARS:
        return bool(d & p) or (d | p) <= {"INT", "FLOAT", "COMBO", "STRING", "BOOLEAN"}
    return False


# ------------------------------------------------------------------------ validation

def validate(graph, oi):
    errs, warns = [], []

    def E(nid, msg):
        errs.append("node %s (%s): %s" % (nid, graph[nid]["class_type"], msg))

    def W(nid, msg):
        warns.append("node %s (%s): %s" % (nid, graph[nid]["class_type"], msg))

    for nid, node in graph.items():
        if not isinstance(node, dict) or "class_type" not in node:
            errs.append("node %s: malformed" % nid)
            continue
        if node["class_type"] not in oi:
            errs.append("node %s: class_type %r is not registered on this server"
                        % (nid, node["class_type"]))

    # --- 2/3: links ---
    for nid, node in graph.items():
        if node.get("class_type") not in oi:
            continue
        for name, v in node.get("inputs", {}).items():
            if not (isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)):
                continue
            src, slot = v
            if src not in graph:
                E(nid, "input %r links to node %r which does not exist" % (name, src))
                continue
            sct = graph[src].get("class_type")
            if sct not in oi:
                continue
            outs = oi[sct]["output"]
            if not isinstance(slot, int) or slot < 0 or slot >= len(outs):
                E(nid, "input %r links to %s.%s but %s has %d outputs"
                  % (name, src, slot, sct, len(outs)))

    # --- 4/5/6/7: inputs against the expanded schema ---
    for nid, node in graph.items():
        ct = node.get("class_type")
        if ct not in oi:
            continue
        live = node.get("inputs", {})
        schema = expand(oi[ct]["input"], live)
        # Pre-nesting spelling of a dynamic combo's sub-input (SaveVideo `codec` for
        # `format.codec`): the server still accepts it, so it is a warning, not an error.
        flat = {}
        for name in schema:
            leaf = name.rsplit(".", 1)[-1]
            if "." in name and name not in live and leaf in live and leaf not in schema:
                flat[leaf] = name
        for name, (typ, opts, req) in schema.items():
            if req and name not in live:
                if name in flat.values():
                    W(nid, "input %r given in the old flat form %r" % (name, name.rsplit(".", 1)[-1]))
                elif "." in name and typ == "COMFY_DYNAMICCOMBO_V3":
                    # A nested dynamic combo left unset takes its default on the server.
                    W(nid, "input %r unset: the server uses its default" % name)
                else:
                    E(nid, "missing required input %r (%s)" % (name, typ))
        for name, v in live.items():
            if name in flat:
                continue
            if name not in schema:
                E(nid, "unknown input %r -- not declared by %s" % (name, ct))
                continue
            typ, opts, _ = schema[name]
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                src, slot = v
                if src in graph and graph[src].get("class_type") in oi:
                    sct = graph[src]["class_type"]
                    outs = oi[sct]["output"]
                    if isinstance(slot, int) and 0 <= slot < len(outs):
                        if not compatible(outs[slot], typ, opts):
                            E(nid, "input %r declared %s but %s.%s produces %s"
                              % (name, typ, src, slot, outs[slot]))
                continue
            # literal
            if isinstance(typ, list) or typ == "COMBO":
                options = typ if isinstance(typ, list) else opts.get("options", [])
                if not options:
                    # An empty option list means the server found no candidates at
                    # all (e.g. nothing in ComfyUI/input yet). Never pass silently.
                    W(nid, "input %r = %r cannot be checked: the server offers no "
                           "options for this combo" % (name, v))
                elif v not in options and ct in INPUT_FILE_NODES and isinstance(v, str) and "/" in v:
                    # Files uploaded into a subfolder of input/ are not in the option
                    # list; the node's own server-side check accepts them.
                    W(nid, "input %r = %r is in a subfolder of input/: not checked here" % (name, v))
                elif v not in options:
                    shown = options if len(options) <= 8 else options[:8] + ["..."]
                    E(nid, "input %r = %r is not one of %s" % (name, v, shown))
            elif typ == "COMFY_DYNAMICCOMBO_V3":
                keys = [o.get("key") for o in opts.get("options", [])]
                if v not in keys:
                    E(nid, "input %r = %r is not a valid option key %s" % (name, v, keys))
            elif typ in PY:
                if typ == "BOOLEAN" and not isinstance(v, bool):
                    E(nid, "input %r = %r should be a bool" % (name, v))
                elif typ != "BOOLEAN" and (isinstance(v, bool)
                                           or not isinstance(v, PY[typ])):
                    E(nid, "input %r = %r should be %s" % (name, v, typ))
                elif typ in ("INT", "FLOAT"):
                    lo, hi = opts.get("min"), opts.get("max")
                    if lo is not None and v < lo:
                        E(nid, "input %r = %r below min %r" % (name, v, lo))
                    if hi is not None and v > hi:
                        E(nid, "input %r = %r above max %r" % (name, v, hi))
            elif types_of(typ) <= WIDGET_SCALARS:
                pass
            else:
                W(nid, "input %r expects a %s link but got the literal %r"
                  % (name, typ, v))

    # --- 8: outputs + acyclicity ---
    outputs = [nid for nid, n in graph.items()
               if oi.get(n.get("class_type"), {}).get("output_node")]
    if not outputs:
        errs.append("graph has no output node -- nothing would execute")

    colour = {}

    def visit(nid, stack):
        if colour.get(nid) == 2:
            return
        if colour.get(nid) == 1:
            errs.append("cycle: %s" % " -> ".join(stack + [nid]))
            return
        colour[nid] = 1
        for v in graph[nid].get("inputs", {}).values():
            if isinstance(v, list) and len(v) == 2 and v[0] in graph:
                visit(v[0], stack + [nid])
        colour[nid] = 2

    for nid in list(graph):
        visit(nid, [])

    return errs, warns, outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--server", default=None,
                   help="server to fetch /object_info from (default: lane $LANE, see lanes.py)")
    p.add_argument("--cache", default=None)
    a = p.parse_args()
    oi = load_object_info(None if a.cache else (a.server or lane()[0]), a.cache)

    bad = 0
    for f in a.files:
        graph = json.load(open(f))
        if "prompt" in graph and "class_type" not in next(iter(graph.values()), {}):
            graph = graph["prompt"]
        errs, warns, outs = validate(graph, oi)
        name = os.path.basename(f)
        if errs:
            bad += 1
            print("FAIL %s (%d nodes, %d output nodes)" % (name, len(graph), len(outs)))
            for e in errs:
                print("   ERROR %s" % e)
        else:
            print("ok   %s (%d nodes, %d output nodes)" % (name, len(graph), len(outs)))
        for w in warns:
            print("   warn  %s" % w)
    print("\n%d/%d statically valid (unverified at runtime)"
          % (len(a.files) - bad, len(a.files)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
