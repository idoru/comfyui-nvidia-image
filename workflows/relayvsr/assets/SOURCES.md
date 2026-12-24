# relayvsr inputs

| file | origin | regenerate with |
|---|---|---|
| `h3flash_cafe_864x480.mp4` | HyperFlow H3 Flash `flash6` config, cafe scene (`../hyperflow-h3-flash/bench.py`) | `python3 workflows/smoke.py --regen --only 'hyperflow\|relayvsr' --update-assets` |

A checked-in copy so RelayVSR can be reproduced without running HyperFlow first. Generation is not
bit-exact, so regenerating changes the file.
