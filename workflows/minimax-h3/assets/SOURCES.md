# Input media for the MiniMax H3 i2v and r2v workflows

Every file here is derived from public-domain material. This records where each came
from, under what licence, and the exact command that turned the source into the
committed file, so the whole chain is reproducible.

**Nothing is committed at full length.** Sources are downloaded to `src/` (gitignored,
~15 MB, deletable) and cropped/scaled locally; only the derivatives are committed —
**1.9 MB in total**. `./prep_assets.sh` rebuilds them from the URLs below and echoes
each command as it runs.

```
./prep_assets.sh            # rebuild everything
./prep_assets.sh i2v        # or just one group: i2v | r2v
./upload_assets.sh          # copy into the container's ComfyUI/input
```

`run.sh` re-uploads whatever it is given on every run, so `upload_assets.sh` is only
needed if you are submitting the checked-in JSON directly.

---

## Licence and likeness are two different questions

A public-domain tag clears **copyright in the material**. It does **not** grant rights
to the **likeness of the people in it**. This was assessed separately for every asset,
and the resolution here is simple: **none of these three assets contains a person.**
An erupting volcano seen from orbit, a vase of sunflowers and a seascape carry no
likeness into the output, whatever the workflow does with them.

That was a selection criterion, not a coincidence. r2v is a subject-identity transfer
tool — the reference is *supposed* to survive into the output recognisably — so a
reference containing a real person would be the worst possible case for likeness
exposure, not the best. The same reasoning is set out at greater length for the
LTX-2.5 assets in [`../../ltx-2.5/assets/SOURCES.md`](../../ltx-2.5/assets/SOURCES.md).

**Pexels and Pixabay are not CC0**, despite being widely described that way; both moved
to bespoke in-house licences in 2018–19. Nothing here uses them.

---

## The geometries are not arbitrary

Both H3 conditioners resize what you hand them, and they resize *differently*. Each
file is pre-sized to be a fixed point of the relevant computation, so nothing is
resampled twice and no aspect ratio shifts silently.

| file | px | consumed by | why that size |
|---|---|---|---|
| `h3_i2v_sarychev_704x576.png` | 704x576 | `MiniMaxH3ImageToVideo.first_frame` | The node resizes with `crop="disabled"` — a **plain stretch** to `width` x `height`. Cropping to the generation aspect here is the only way to avoid distortion. 704x576 is the on-grid canvas closest to the source's native 2734x2208. |
| `h3_r2v_sunflowers_576x736.png` | 576x736 | `MiniMaxH3ReferenceToVideo` `<Picture 1>` | At `ref_image_size="match"` the node scales each reference **down only**, aspect preserved, each axis rounded to 32, targeting the generation's pixel area. At the 864x480 default canvas this size is already the answer, so the resize is a no-op. |
| `h3_r2v_ninthwave_800x512.png` | 800x512 | `MiniMaxH3ReferenceToVideo` `<Picture 2>` | Same computation, same canvas. |

Retarget the canvas and the r2v fixed points move with it; that is fine, the node just
rescales. The i2v crop is the one that matters — feed it a 16:9 still on a 4:3 canvas
and it will squash, silently.

---

## The assets

### `h3_i2v_sarychev_704x576.png` — i2v first frame

**Source:** [Sarychev Peak eruption, 12 June 2009](https://commons.wikimedia.org/wiki/File:Sarychev_Volcano_edit.jpg),
photographed from the International Space Station. NASA.
**Licence:** Public domain (PD-USGov-NASA). Committed file is a levels-corrected
derivative already on Commons under the same terms.
**Native:** 2734x2208 JPEG, 0.6 MB.

Chosen because **every element of it is something that should move**: the ash column,
the pyroclastic skirt at the base, the smooth pileus cap over the head of the plume,
and the ring of cloud around the hole it punched. A still where nothing obviously
moves cannot distinguish a working i2v path from a t2v clip that happens to resemble
the prompt.

```
ffmpeg -i src/sarychev.jpg -vf "crop='min(iw,ih*704/576)':'min(ih,iw*576/704)',scale=704:576:flags=lanczos" -frames:v 1 h3_i2v_sarychev_704x576.png
```

### `h3_r2v_sunflowers_576x736.png` — r2v `<Picture 1>`

**Source:** Vincent van Gogh, *Sunflowers* (1888), National Gallery, London —
[Commons](https://commons.wikimedia.org/wiki/File:Vincent_van_Gogh_-_Sunflowers_(1888,_National_Gallery_London).jpg).
**Licence:** Public domain — van Gogh died in 1890.
**Native:** 4719x6000 JPEG, 12 MB.

Chosen for its **colour signature**: chrome yellow on a yellow ground, with almost no
blue anywhere in the frame. The ratified r2v prompt never says "yellow", "sunflower",
"vase" or "painting" — it refers to the subject only as "the object from `<Picture 1>`" —
so a baseline run with the references detached has no way to arrive at that palette by
wording alone. That is what makes the control check in
[`../minimax_h3_r2v.md`](../minimax_h3_r2v.md) a measurement rather than an assertion.

```
ffmpeg -i src/sunflowers.jpg -vf "crop='min(iw,ih*576/736)':'min(ih,iw*736/576)',scale=576:736:flags=lanczos" -frames:v 1 h3_r2v_sunflowers_576x736.png
```

### `h3_r2v_ninthwave_800x512.png` — r2v `<Picture 2>`

**Source:** Ivan Aivazovsky, *The Ninth Wave* (1850), Google Art Project scan —
[Commons](https://commons.wikimedia.org/wiki/File:Hovhannes_Aivazovsky_-_The_Ninth_Wave_-_Google_Art_Project.jpg).
**Licence:** Public domain — Aivazovsky died in 1900.
**Native:** 5090x3420 JPEG, 2.2 MB.

A **place**, to pair with the object: a green-amber storm sea at sunrise. Two
references rather than one is deliberate — it exercises the `<Picture 1>` / `<Picture 2>`
ordinal wiring, which is 1-based and follows **connection order**, not slot number.
Get that wrong and the graph still runs; the prompt just describes the wrong picture.

The original has shipwreck survivors clinging to a mast, small in the frame. They are
oil paint from 1850, not a photographed likeness, and the crop keeps the composition
as painted rather than isolating them.

```
ffmpeg -i src/ninthwave.jpg -vf "crop='min(iw,ih*800/512)':'min(ih,iw*512/800)',scale=800:512:flags=lanczos" -frames:v 1 h3_r2v_ninthwave_800x512.png
```
