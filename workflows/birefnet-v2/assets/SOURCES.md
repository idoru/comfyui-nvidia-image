# birefnet-v2 inputs

| file | origin | regenerate with |
|---|---|---|
| `ideogram_helmet_1024.png` | Ideogram 4.6, prompt `in_helmet` from `../ideogram-4.6/suites.py` (smoke job `ideogram-4.6/helmet`) | `python3 workflows/smoke.py --regen --only 'helmet' --update-assets` |
| `fetched/*` | downloaded from the URLs in `fetch.txt` (`make assets`); not in git | |
