"""Jobs: graphs that may consume earlier jobs' outputs, run in order, with resumable results.

A Job is a key, a build(ctx) -> API graph function, and the keys of the jobs whose
outputs it uses. Inside build, the Ctx resolves inputs:

    ctx.up("assets/still.png")     upload a file (relative paths: the suite's input dir)
    ctx.dep("ideo/int8_mp/poster") upload an earlier job's output, by job key
    ctx.text("ideo/int8_mp/poster")  an earlier job's PreviewAny text

A dependency resolves to its checked-in copy when the job lists one in
`assets={key: path}` -- so a consumer can be reproduced on its own, with a fixed
input, without first regenerating it -- and otherwise to the producer's recorded
output. regen=True ignores the copies: producers must have run successfully.

Results (a dict job key -> comfy_client result + the job's metadata) are written
after every job, so a rerun skips what has already succeeded and resumes.

Suites live in workflows/<family>/suites.py as SUITES = {name: fn -> [Job]};
`workflows/run.py --list` shows them all.
"""
import glob
import importlib.util
import json
import os
import re
import time

from lanes import REPO, RESULTS, WORKFLOWS


def load(family, name="build_workflow"):
    """Import workflows/<family>/<name>.py (directory names are not importable package names)."""
    path = os.path.join(WORKFLOWS, family, name + ".py")
    mod_name = "%s__%s" % (re.sub(r"\W", "_", family), name)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Job:
    def __init__(self, key, build, deps=(), assets=None, **meta):
        self.key, self.build, self.deps, self.meta = key, build, list(deps), meta
        self.assets = {k: v if os.path.isabs(v) else os.path.join(REPO, v) for k, v in (assets or {}).items()}


class Ctx:
    """Resolves a job's inputs: host files are uploaded once per server."""

    def __init__(self, comfy, results, inputs=None, subfolder="m048", regen=False):
        self.c, self.results, self.inputs, self.sub, self.regen = comfy, results, inputs, subfolder, regen
        self.job = None
        self._up = {}

    def up(self, path, sub=None):
        if not os.path.isabs(path):
            path = os.path.join(self.inputs or REPO, path)
        if path not in self._up:
            self._up[path] = self.c.upload(path, subfolder=sub or self.sub)
        return self._up[path]

    def out(self, key, match=None, i=0):
        """Host path of the checked-in copy of an earlier job's output, or of the output itself
        (optionally the i-th whose name matches `match`)."""
        asset = self.job.assets.get(key) if self.job and not self.regen else None
        if asset and os.path.exists(asset):
            return asset
        r = self.results.get(key)
        if r and r.get("status") == "success":
            outs = [o for o in r["outputs"] if match is None or re.search(match, os.path.basename(o))]
            return outs[i]
        raise KeyError("dependency %s has not run successfully" % key)

    def dep(self, key, match=None, i=0):
        return self.up(self.out(key, match, i))

    up_out = dep

    def text(self, key):
        """The first PreviewAny text of an earlier job (e.g. a sampled Ideogram caption)."""
        for o in self.results[key].get("node_outputs", {}).values():
            if "text" in o:
                return o["text"][0]
        return None

    def satisfied(self, job):
        """Dependencies of `job` that can't be resolved yet."""
        missing = []
        for d in job.deps:
            if self.results.get(d, {}).get("status") == "success":
                continue
            if not self.regen and os.path.exists(job.assets.get(d, "")):
                continue
            missing.append(d)
        return missing


# --------------------------------------------------------------------------- suite registry
def suite_modules():
    """{family: suites module} for every workflows/<family>/suites.py."""
    mods = {}
    for f in sorted(glob.glob(os.path.join(WORKFLOWS, "*", "suites.py"))):
        family = os.path.basename(os.path.dirname(f))
        mods[family] = load(family, "suites")
    return mods


def all_suites():
    """{suite name: fn -> [Job]} across every family."""
    out = {}
    for family, mod in suite_modules().items():
        for name, fn in mod.SUITES.items():
            if name in out:
                raise ValueError("suite %r defined twice (%s)" % (name, family))
            out[name] = fn
    return out


def results_dir(name="m048"):
    return os.path.join(RESULTS, name)


def load_results(d):
    """Every job record in the results files of directory d (other JSON there, such as
    derived metrics keyed by job, is skipped)."""
    allr = {}
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                data = json.load(open(os.path.join(d, f)))
                if isinstance(data, dict):
                    allr.update({k: v for k, v in data.items() if isinstance(v, dict) and "status" in v})
    return allr


# --------------------------------------------------------------------------- runner
def run_jobs(comfy, jobs, results_file, lane_no, inputs=None, subfolder="m048", only=None, force=False,
             cold=False, regen=False, context_dir=None, on_result=None):
    """Run `jobs` in order against `comfy`, recording into results_file. Returns the results dict.

    context_dir: directory of results files whose jobs may be dependencies (default: results_file's)."""
    context_dir = context_dir or os.path.dirname(results_file)
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    mine = json.load(open(results_file)) if os.path.exists(results_file) else {}
    ctx = Ctx(comfy, {}, inputs=inputs, subfolder=subfolder, regen=regen)
    for j in jobs:
        if only and not re.search(only, j.key):
            continue
        if not force and mine.get(j.key, {}).get("status") == "success":
            continue
        ctx.results = {**load_results(context_dir), **mine}
        ctx.job = j
        missing = ctx.satisfied(j)
        if missing:
            print("%-40s skipped: needs %s" % (j.key, ", ".join(missing)), flush=True)
            continue
        try:
            wf = j.build(ctx)
        except Exception as e:  # a builder error is a result too
            mine[j.key] = {"status": "build_error", "error": repr(e), **j.meta}
            json.dump(mine, open(results_file, "w"), indent=1)
            print("%-40s build error: %r" % (j.key, e), flush=True)
            continue
        if cold or j.meta.get("cold"):
            comfy.free()
            time.sleep(2)
        r = comfy.run(wf, timeout=4 * 3600)
        r.update(j.meta, lane=lane_no, server=comfy.url.rsplit(":", 1)[-1],
                 finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        mine[j.key] = r
        json.dump(mine, open(results_file, "w"), indent=1)
        print("%-40s %-8s %8s s  %6s MiB  %s" % (j.key, r["status"], r["exec_s"], r["peak_vram_mib"],
                                               " ".join(os.path.basename(o) for o in r["outputs"][:4])), flush=True)
        if r["status"] != "success":
            print(json.dumps(r.get("error")), r.get("traceback", "")[-1500:], flush=True)
        if on_result:
            on_result(j, r)
    return mine
