# tatami inputs

| file | origin | regenerate with |
|---|---|---|
| `fetched/*` | downloaded from the URLs in `fetch.txt` (`make assets`); not in git | |

The generated textures (`tex/*` jobs) are not checked in: `python3 workflows/run.py tatami` makes them
first, with MiniMax-H3-Image, and the material jobs read them from the results.
