# BiRefNet v2 — background removal (native, ComfyUI 0.48.0)

`build_workflow.py` builds the graph (`birefnet()`); `suites.py` compares v1 with v2 DIS5K / lite / HRSOD / COD at
1024 and 2048 on five Ideogram 4.6 stills (run the `ideogram` suite first) and the template's snowboarder.

## Recipe

`LoadBackgroundRemovalModel` → `RemoveBackground` → `InvertMask` → `JoinImageWithAlpha`, as the
`utility_birefnet_v2_remove_background` template (which also has a no-op `GrowMask` 0).

## Results (RTX PRO 6000 Max-Q)

v1 and v2 ×4: 0.4–0.6 s. Close on single objects. On a busy street portrait, v2 DIS5K, HRSOD and COD cut out a
small cat and dropped the woman; v2-lite kept both.

## Running it

```bash
scripts/fetch_models.sh --only birefnet2          # from the repo root
python3 workflows/run.py birefnet               # resumable; --only REGEX, --force, --cold
python3 workflows/smoke.py --only birefnet           # the one-job smoke test
```
