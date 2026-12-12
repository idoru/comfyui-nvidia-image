# 3d inputs

| file | origin | regenerate with |
|---|---|---|
| `ideogram_clay_axe_1024.png` | Ideogram 4.6 clay render of the template's `viking_wolf_rune_axe.png` (prompt `CLAY` in `../ideogram-4.6/suites.py`; smoke job `ideogram-4.6/clay_axe`); input to Direct3D-V3 | `python3 workflows/smoke.py --regen --only 'clay_axe\|direct3d' --update-assets` |
| `fetched/*` | Comfy-Org template inputs, downloaded from the URLs in `fetch.txt` (`make assets`); not in git | |
