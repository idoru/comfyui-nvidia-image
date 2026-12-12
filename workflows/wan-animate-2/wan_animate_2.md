# Wan-Animate-2 14B — character + driving video → motion transfer (native)

`build_workflow.py` builds the graph (`wan_animate2()`) from the `video_wan_animate2` template in `tpl/`,
flattened by `../lib/flatten.py` with its segment loop kept live so the whole driving video is animated.
`suites.py` runs the two official template pairs (fetched into `assets/fetched/`) and two Ideogram 4.6
characters (run the `ideogram` suite first) on both checkpoints.

## Recipe

6 steps lcm, shift 5, int8 `WanAnimate2Cache`. Distilled checkpoint: drop the LoRA, 10 steps (the
`video_wan_animate2_distilled` template's sampler; that template itself only renders the first 81-frame segment).

## Results (RTX PRO 6000 Max-Q)

LoRA / distilled: 90.8 / 132.3 s. Motion transfer is excellent, even a cartoon child driven by an adult
dancer. The two are indistinguishable, so use the LoRA template.

## Running it

```bash
scripts/fetch_models.sh --only wananimate2          # from the repo root
python3 workflows/run.py wan               # resumable; --only REGEX, --force, --cold
python3 workflows/smoke.py --only wan-animate           # the one-job smoke test
```
