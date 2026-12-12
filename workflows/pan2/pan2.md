# PAN2 / FastPAN2 — world-state caption (+ start image) → video (native)

`build_workflow.py` builds the graph (`pan2()`); `captions.py` holds the seven-key world-state captions (written
by hand following IFM's pan-prompt-rewriter policy); `suites.py` runs each scene on both variants. Two scenes
start from an Ideogram 4.6 still (run the `ideogram` suite first); `assets/pan2_plaza_16x9.png` is the
template's `architectural_rendering_modern.png` cropped to 1248x704.

## Recipes

| model | graph | notes |
|---|---|---|
| FastPAN2 | `BlockSparseAttention` vsa 10% → `KSampler` 8 steps cfg 1 euler simple; `Wan22ImageToVideoLatent` 1248x704, 4·ceil(24s/4)+1 frames, 24 fps | `CLIPLoader` type `pan2`; the caption is the seven-key JSON (template in `tpl/`) |
| PAN2 | as FastPAN2 without VSA, 50 steps, cfg 2.5 | **no `ModelSamplingSD3`**: core's PAN2 already defaults to shift 9 with multiplier 1.0, and SD3's node re-applies it ×1000. The first run of this suite did that and produced pure noise. |

## Results (RTX PRO 6000 Max-Q, 5 s, 1248x704)

FastPAN2 / PAN2: 36.7 / 376 s. Both follow the seven-key plans closely: dominoes, robot stacking, and an A/B
with two different actions from one still, with the rest of the table unchanged.

## Running it

```bash
scripts/fetch_models.sh --only pan2          # from the repo root
python3 workflows/run.py pan2               # resumable; --only REGEX, --force, --cold
python3 workflows/smoke.py --only pan2           # the one-job smoke test
```
