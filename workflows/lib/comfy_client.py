#!/usr/bin/env python3
"""Minimal headless ComfyUI client for benchmarking API-format workflows.

    from comfy_client import Comfy
    c = Comfy()                      # lane $LANE (default 0, :8188); see lanes.py
    name = c.upload("still.png")     # -> filename to put in LoadImage/LoadVideo
    r = c.run(workflow_dict)         # blocks until done
    r["exec_s"], r["wall_s"], r["peak_vram_mib"], r["outputs"]

`exec_s` comes from the server's own execution_start/execution_success
timestamps, so it excludes queueing and polling latency. `peak_vram_mib` is
sampled from nvidia-smi for the whole GPU the lane runs on (GPU_INDEX, default
the lane's COMFY_GPU from .env), so it includes memory held by other processes
on that card; `base_vram_mib` is the reading just before submission.

`outputs` are HOST paths (HOST_OUT, default the lane's output bind mount).
"""
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid

from lanes import lane


def _gpu_mem(index):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             "-i", str(index)], capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out)
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None


class Comfy:
    def __init__(self, url=None, host_out=None, gpu_index=None, lane_no=None):
        d_url, d_out, d_gpu = lane(lane_no, env=lane_no is None)
        self.url = (url or d_url).rstrip("/")
        self.host_out = host_out or d_out
        self.gpu_index = int(gpu_index if gpu_index is not None else d_gpu)
        self.client_id = "bench-" + uuid.uuid4().hex[:8]

    # -- HTTP helpers -----------------------------------------------------
    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=60) as r:
            return json.load(r)

    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
                return json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as e:
            raise RuntimeError("POST %s failed %s:\n%s" % (path, e.code, e.read().decode()[:6000]))

    def upload(self, path, subfolder=""):
        """Upload an image/video/audio file to ComfyUI's input dir; returns its name."""
        boundary = uuid.uuid4().hex
        name = os.path.basename(path)
        parts = []
        for k, v in (("overwrite", "true"), ("subfolder", subfolder)):
            parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                          % (boundary, k, v)).encode())
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"image\"; filename=\"%s\"\r\n"
                      "Content-Type: application/octet-stream\r\n\r\n" % (boundary, name)).encode())
        body = b"".join(parts) + open(path, "rb").read() + ("\r\n--%s--\r\n" % boundary).encode()
        req = urllib.request.Request(self.url + "/upload/image", data=body,
                                     headers={"Content-Type": "multipart/form-data; boundary=" + boundary})
        with urllib.request.urlopen(req, timeout=300) as r:
            res = json.load(r)
        return (res.get("subfolder") + "/" if res.get("subfolder") else "") + res["name"]

    def free(self, unload_models=True):
        """Ask ComfyUI to unload models / free memory (for cold-start measurements)."""
        self._post("/free", {"unload_models": unload_models, "free_memory": True})

    # -- run ------------------------------------------------------------------
    def run(self, wf, timeout=7200, poll=0.5):
        base = _gpu_mem(self.gpu_index)
        peak = [base or 0]
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                m = _gpu_mem(self.gpu_index)
                if m is not None and m > peak[0]:
                    peak[0] = m
                stop.wait(0.5)

        t = threading.Thread(target=sample, daemon=True)
        t.start()
        t0 = time.time()
        try:
            pid = self._post("/prompt", {"prompt": wf, "client_id": self.client_id})["prompt_id"]
            hist = None
            while time.time() - t0 < timeout:
                h = self._get("/history/" + pid)
                if h:
                    hist = h[pid]
                    break
                time.sleep(poll)
        finally:
            stop.set()
            t.join()
        wall = time.time() - t0
        if hist is None:
            raise TimeoutError("prompt %s did not finish in %ss" % (pid, timeout))

        st = hist["status"]
        msgs = {m[0]: m[1] for m in st.get("messages", [])}
        exec_s = None
        if "execution_start" in msgs and "execution_success" in msgs:
            exec_s = (msgs["execution_success"]["timestamp"] - msgs["execution_start"]["timestamp"]) / 1000.0
        outputs = []
        for node in hist.get("outputs", {}).values():
            for key in ("images", "videos", "gifs", "audio", "3d"):
                for f in node.get(key, []) or []:
                    if isinstance(f, dict) and "filename" in f and f.get("type", "output") == "output":
                        outputs.append(os.path.join(self.host_out, f.get("subfolder", ""), f["filename"]))
        res = {"prompt_id": pid, "status": st["status_str"], "exec_s": exec_s,
               "wall_s": round(wall, 2), "peak_vram_mib": peak[0], "base_vram_mib": base,
               "outputs": outputs, "cached_nodes": msgs.get("execution_cached", {}).get("nodes", []),
               "node_outputs": hist.get("outputs", {})}
        if st["status_str"] != "success":
            err = msgs.get("execution_error") or msgs.get("execution_interrupted") or {}
            res["error"] = {k: err.get(k) for k in ("node_id", "node_type", "exception_type",
                                                    "exception_message")}
            res["traceback"] = "".join(err.get("traceback", []))[-3000:]
        return res


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Submit an API-format workflow JSON and wait")
    p.add_argument("workflow")
    a = p.parse_args()
    print(json.dumps(Comfy().run(json.load(open(a.workflow))), indent=2))
