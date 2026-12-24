#!/usr/bin/env python3
"""Run an experiment suite: the job lists in workflows/<family>/suites.py.

    python3 workflows/run.py --list
    python3 workflows/run.py ideogram [--lane 1] [--only REGEX] [--force] [--regen]

A job may use an earlier job's output (an Ideogram still as a BiRefNet / PAN2 /
Wan-Animate input, an edit chain, a clay render for Direct3D-V3), resolved by job
key from the results files of every suite, so run producers first: `ideogram`
before `birefnet`, `layers`, `pan2`, `wan` and `direct3d`; `ming` before `layers`.
Results go to <output>/newmodels/m048/<suite>.json after every job, so a rerun
resumes. Third-party inputs are fetched on first use (lib/fetch_assets.py).

For a quick end-to-end check of a setup, use smoke.py instead: one job per workflow.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from comfy_client import Comfy  # noqa: E402
from fetch_assets import fetch  # noqa: E402
import jobs  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("suite", nargs="?")
    p.add_argument("--lane", type=int, choices=(0, 1), default=None, help="default $LANE or 0")
    p.add_argument("--server", choices=("8188", "8189"), help=argparse.SUPPRESS)  # old spelling of --lane
    p.add_argument("--only", help="regex on job keys")
    p.add_argument("--force", action="store_true", help="rerun jobs that already succeeded")
    p.add_argument("--cold", action="store_true", help="POST /free before every job")
    p.add_argument("--regen", action="store_true",
                   help="ignore checked-in copies of dependencies: their producers must have run")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    mods = jobs.suite_modules()
    owner = {name: fam for fam, m in mods.items() for name in m.SUITES}
    if a.list or not a.suite:
        for name, fam in owner.items():
            js = mods[fam].SUITES[name]()
            print("%-10s %-14s %3d jobs: %s" % (name, fam, len(js),
                                                " ".join(j.key for j in js[:5]) + (" ..." if len(js) > 5 else "")))
        return
    if a.suite not in owner:
        p.error("unknown suite %r (see --list)" % a.suite)
    lane_no = a.lane if a.lane is not None else ({"8188": 0, "8189": 1}[a.server] if a.server else None)
    fam = owner[a.suite]
    fetch([fam], quiet=False)
    c = Comfy(lane_no=lane_no)
    res = jobs.results_dir("m048")
    jobs.run_jobs(c, mods[fam].SUITES[a.suite](), os.path.join(res, a.suite + ".json"),
                  lane_no if lane_no is not None else int(os.environ.get("LANE", 0)),
                  inputs=getattr(mods[fam], "INPUTS", None), only=a.only, force=a.force, cold=a.cold,
                  regen=a.regen)


if __name__ == "__main__":
    main()
