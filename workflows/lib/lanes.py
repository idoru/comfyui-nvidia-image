"""Host settings for the workflow scripts: the Python twin of scripts/lane.sh.

Loads <repo>/.env (see .env.example) without overriding the environment, then
resolves one ComfyUI lane:

    from lanes import lane
    url, host_out, gpu_index = lane()      # $LANE, default 0
    url, host_out, gpu_index = lane(1)

Lane 0 is `comfyui` on :8188, lane 1 `comfyui-1` on :8189 (compose.yaml).
COMFY, HOST_OUT and GPU_INDEX in the environment still override, so a server on
another machine works too.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKFLOWS = os.path.join(REPO, "workflows")


def _load_env():
    path = os.path.join(REPO, ".env")
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_env()


def repo_path(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def repo_rel(p):
    """p relative to the repo when it is inside it, else unchanged. For paths recorded in
    files that are committed, so they hold no host-specific prefix; repo_path() undoes it."""
    r = os.path.relpath(os.path.abspath(p), REPO)
    return p if r == ".." or r.startswith(".." + os.sep) else r


def path_recorder(json_arg):
    """How a bench records output paths in its --json file: in the same form as the --json
    path itself. Absolute --json -> absolute paths, as given; the default (a file committed
    next to the script) or a relative --json -> repo-relative paths. Scripts in this repo
    never pass an absolute --json, so committed results stay free of host paths."""
    return (lambda p: p) if json_arg and os.path.isabs(json_arg) else repo_rel


def lane(n=None, env=True):
    """(url, host output dir, host GPU index) of lane n (default $LANE or 0).

    env=False ignores COMFY / HOST_OUT / GPU_INDEX, for scripts that address
    both lanes at once."""
    e = os.environ if env else {}
    n = int(os.environ.get("LANE", 0) if n is None else n)
    if n == 0:
        url, out, gpu = "http://127.0.0.1:8188", os.environ.get("COMFY_OUTPUT_DIR", "output"), \
            os.environ.get("COMFY_GPU", "0")
    elif n == 1:
        url, out, gpu = "http://127.0.0.1:8189", os.environ.get("COMFY_OUTPUT_DIR_1", "output-1"), \
            os.environ.get("COMFY_GPU_1", "1")
    else:
        raise ValueError("lane must be 0 or 1, not %r" % n)
    return (e.get("COMFY", url).rstrip("/"), repo_path(e.get("HOST_OUT", out)),
            int(e.get("GPU_INDEX", gpu)))


# Where results of the benches and the smoke run accumulate (host side).
OUTPUT = lane(0, env=False)[1]
RESULTS = os.path.join(OUTPUT, "newmodels")
