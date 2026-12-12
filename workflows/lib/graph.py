"""Helpers for writing API-format graphs by hand.

    g = G()
    img = g.add("LoadImage", image="still.png")
    g.add("SaveImage", images=L(img), filename_prefix="out")
    wf = finalize(g)      # fills every input left unset from the server's /object_info defaults

Builders only state what a template changes; finalize() fills in the rest, so
graphs track the running ComfyUI version.
"""
import json
import urllib.request

from lanes import lane


class G(dict):
    """{id: {class_type, inputs}} with an add() that returns the new id."""

    def add(self, cls, **inputs):
        nid = str(len(self) + 1)
        self[nid] = {"class_type": cls, "inputs": inputs}
        return nid


def L(nid, slot=0):
    return [nid, slot]


_OI = {}


def object_info(server=None):
    server = server or lane()[0]
    if server not in _OI:
        with urllib.request.urlopen(server + "/object_info", timeout=120) as r:
            _OI[server] = json.load(r)
    return _OI[server]


SCALARS = {"INT", "FLOAT", "STRING", "BOOLEAN", "COLOR"}


def _fill(inputs, spec, prefix=""):
    for name, v in spec.items():
        key = prefix + name
        typ = v[0] if isinstance(v, list) else v
        opts = v[1] if isinstance(v, list) and len(v) > 1 else {}
        if typ == "COMFY_DYNAMICCOMBO_V3":
            options = opts["options"]
            chosen = inputs.setdefault(key, options[0]["key"])
            sub = next(o for o in options if o["key"] == chosen)["inputs"].get("required", {})
            _fill(inputs, sub, key + ".")
        elif key in inputs:
            continue
        elif isinstance(typ, list):  # legacy combo
            inputs[key] = opts.get("default", typ[0]) if typ else None
        elif typ == "COMBO":
            inputs[key] = opts.get("default", (opts.get("options") or [None])[0])
        elif typ in SCALARS and "default" in opts:
            inputs[key] = opts["default"]


def finalize(g, server=None):
    oi = object_info(server)
    for n in g.values():
        _fill(n["inputs"], oi[n["class_type"]]["input"].get("required", {}))
    return dict(g)
