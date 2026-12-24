# Profile pics: a 3,200-avatar collection by every text-to-image model here

`pfp.html` on the comparison site: 800 invented characters in 40 collections, each drawn four times in a different
art style, on a different backdrop and by a different model. For Slack and similar (512x512 JPG downloads).

    python3 workflows/pfp/render.py --list        # the plan: counts per model and style
    python3 workflows/pfp/render.py               # render on both lanes; resumes where it stopped
    python3 workflows/compare-site/gen_pfp.py     # thumbnails, downloads and the page (gen_site.py does it too)
    python3 workflows/pfp/review.py /tmp/review   # contact sheets
    python3 workflows/pfp/inspect_pics.py         # a vision model checks every picture (--report lists the flags)
    python3 workflows/pfp/inspect_pics.py --work  # the same for nudity and gore
    python3 workflows/pfp/flagged.py > ids.txt    # the flagged ids
    python3 workflows/pfp/render.py --redo ids.txt  # render those again, new seed and another model (--add TEXT extends the prompt)

| file | |
|---|---|
| `ideas.py` | the 800 characters: collection, moods, the styles that suit it, one subject per line |
| `styles.py` | 55 art styles in nine families, and the backdrops for each family |
| `render.py` | the deterministic plan, the 12 model configurations, the two-lane runner |
| `inspect_pics.py`, `flagged.py` | quality check: Qwen3-VL 8B answers four questions per picture (right subject, stray lettering, known character or logo, defects) |
| `review.py`, `sheet.py` | contact sheets for checking by eye |
| `rejects.txt` | optional: ids left off the page |

To add pictures, append a collection to `ideas.py` **at the end**: the plan draws its random choices in order, so
inserting one earlier reshuffles the seeds, backdrops and models of everything after it.

Models (1024x1024 render, reduced to 512): MiniMax-H3-Image, P-H3-Image, Ming-Image 0.1 and 0.2, Ideogram 4.6 with and
without Magic Prompt, FLUX.3 Klein, Krea-2 Turbo, Qwen-Image 2.1, Qwen-Image 2512 Lightning, Z-Image Turbo, FLUX.2 Klein
4B. `qwen21`, `qwen2512` and `klein2` in `render.py` follow the official templates and have no other builder in this repo.
FLUX.2 Klein 9B is not used: its text encoder is not downloaded.

## Measured (2026-12-18, ComfyUI 0.49.2, both RTX PRO 6000s)

3,200 pictures at 1024x1024 in 1 h 19 min, no failed jobs. Wall time per picture on one GPU, loading included:

| model | pictures | s each | flagged as the wrong subject | with stray lettering |
|---|---|---|---|---|
| FLUX.2 Klein 4B | 302 | **0.89** | 38 | 10 |
| MiniMax-H3-Image | 300 | 1.61 | 32 | 2 |
| P-H3-Image | 303 | 1.72 | 49 | 6 |
| Z-Image Turbo | 301 | 1.80 | 53 | 0 |
| Qwen-Image 2512 Lightning | 304 | 2.13 | 30 | 0 |
| FLUX.3 Klein | 302 | 2.33 | 32 | 3 |
| Ming-Image 0.2 | 212 | 2.79 | 15 | 21 |
| Ming-Image 0.1 | 151 | 2.82 | 13 | **36** |
| Krea-2 Turbo | 302 | 3.24 | 38 | 4 |
| Ideogram 4.6 | 301 | 3.34 | 23 | 1 |
| Qwen-Image 2.1 (25 steps) | 301 | 5.24 | 21 | 0 |
| Ideogram 4.6 + Magic Prompt | 121 | 10.56 | **7** | 6 |

The flags are the vision model's, on the first render, and it is strict: many "wrong subject" pictures are good pictures
that miss a detail. The counts are not a benchmark either, as every model drew different ideas. It reported no defects
at all, so do not rely on it for malformed hands and faces: look at the contact sheets.

Ideogram painted about a third of its 301 pictures as a smaller square on a fake transparency checkerboard. `gen_pfp.py`
finds such plain margins (also the paper margins other models add) and crops them off the web copies; the PNGs are untouched.

After two rounds of retries the inspector's "wrong subject" count went from 351 to 93 and lettering from 89 to 14. The 93
were looked at and most kept: good pictures that miss a detail.

The `--work` question flagged 23 of 3,200; 12 were rendered again with "fully and modestly dressed" added to the prompt, the
others were harmless (a camel, trolls, a robot). `sea_12d` is rejected: a 3D cartoon clownfish comes out as the film one each time.
