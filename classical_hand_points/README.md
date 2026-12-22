# Classical hand points (Aria-style subset)

Hand points from an egocentric RGB stream with **no learned model and no setup step**: per hand, left/right, a confidence,
the palm centre, the wrist and fingertip candidates, in 2D image pixels, written as Aria's 21 named landmark slots
(the ones we can't estimate are marked missing). About **4 M operations per frame** (about 1.8 M when a headset IMU gives
the head motion), 5.8 ms/frame on one CPU core in Python + OpenCV.

Builds on the idea in `imu_hand_pipeline/` (separate hand motion from head motion). Neural networks (SAM 3, MediaPipe)
are used only offline, in `reference.py`, to score the method.

> **Exploratory branch:** [`classical-hand-points-held-object`](https://github.com/Nemo0412/LabOS/tree/classical-hand-points-held-object/classical_hand_points)
> extends this method to the objects each hand is working with, still with classical methods only. Per hand it gives a
> crop box for a VLM, plus a rough region for the held object. It is experimental: on the test clips the crop holds 90%
> of the relevant object area for the hands it finds (82% counting missed hands as 0) at about 18% of the picture; a
> hand box grown evenly to the same size holds 86%. The check for whether a hand is holding something is still weak (it
> misses 42% of carrying hands). Details are in that branch's README.

## How it works

Hands are what moves on its own. The method watches what moves after removing head motion, learns the colour of those
things, finds that colour in every frame, and reads the hand points from the shape of each colour blob. All at 160x120
(every 4th pixel).

**Learn (every 3rd frame)**
1. *Head motion*: ~150 corners followed with optical flow from 2 frames back and back again (dropped if they don't
   return within 0.5 px), one homography fitted with RANSAC (1 px); identity if fewer than 20 agree. A headset IMU can
   replace this, the most expensive step.
2. *Change*: warp the old frame, |difference| > 30 grey levels, 3x3 opening, then fill with a 13 px disc: a plain glove
   changes only at its edges, the fill adds its inside.
3. *Colour counts*: each pixel's colour goes to one of 16,384 YCrCb bins (16 brightness x 32 x 32 tint levels). Per bin,
   how often it is seen and how often it is in the changed area; counts fade over ~30 s, so a glove change is relearned.
4. *Colour table*: a bin is hand colour if it changes >= 1.6x as often as the average pixel (and >= 3 times). Never:
   dark greys (bench: brightness < 50 and tint < 12) and bright near-neutral colours (coat, paper: tint within 10 of grey).

**Find (every frame)**

5. Colour lookup (2 KB table), 3x3 opening + closing, connected blobs; the 2 blobs with the most total colour strength
   and >= 1500 px (full-frame equivalent) are the hands.

**Measure (per hand)**

6. *Palm*: distance from each blob pixel to the blob edge; palm = centre of the pixels >= 0.7 x the deepest.
7. *Wrist*: long axis of the blob (PCA), pointed to where the blob leaves the picture (arms come in from the edges),
   else toward the bottom centre; wrist = palm + 1 palm radius along it.
8. *Fingertips*: remove a palm-sized core (morphological opening); far ends of the thin parts left, > 1.4 palm radii
   from the palm, not on the picture edge and not on the arm side.
9. *Left/right*: forearm direction + side of the picture; two hands are forced apart.

`figures.py` draws every step on real frames.

## Results

Offline reference: SAM 3 hand masks + MediaPipe Hands 21 points (MediaPipe run on crops around each SAM hand, re-coloured
for blue gloves, kept only if its points lie on the SAM hand). Scores are agreement with these, not with human labels;
point scores cover the 33-86% of hands MediaPipe could read. Palm/wrist "correct" = within half the wrist-to-middle-knuckle
length (about 30-45 px). 18 clips of 20 s, cold start, scored from 1 s on.

| Clips | main score | precision | hands found | palm | wrist | palm error | fingertips correct | wobble |
|---|---|---|---|---|---|---|---|---|
| test (8, never tuned on) | 0.79 | 0.94 | 0.91 | 0.68 | 0.72 | 19 px | 0.63 | 3.8 px |
| tuning A / B (5 + 5) | 0.83 / 0.87 | 0.94 / 0.95 | 0.94 / 0.88 | 0.75 / 0.80 | 0.73 / 0.74 | 16 / 15 px | 0.72 / 0.75 | 4.8 / 4.2 px |

Warm-up on the test clips: 0.46 in the first second (hands must move first), 0.76 at 1-5 s, 0.80 after 5 s.
Per test clip 0.52 (beige glove next to a beige box) to 0.88.

What moved the score most during development (tuning clips A / B, cumulative):

| Change | Effect |
|---|---|
| learn every frame instead of every 15th (now every 3rd: same accuracy, 1/3 cost) | 0.51 / 0.61 -> 0.65 / 0.70 (before a palm-reference fix) |
| YCrCb with fine tint steps instead of RGB (white gloves have a tint the coat lacks) | 0.65 / 0.78 -> 0.75 / 0.80; white-glove clips 0.32 -> 0.69 |
| dark colours excluded only if also grey; blobs picked by colour strength | recall 0.87 / 0.78 -> 0.91 / 0.85 |
| palm = centre of the thick part instead of the deepest point | 0.77 / 0.81 -> 0.81 / 0.83 |
| fill the change mask (13 px) | 0.83 / 0.85; first second 0.40 -> 0.52 |
| 16 instead of 8 brightness levels | 0.83 / 0.87 |
| wrist along the long axis toward the picture edge | wrist 0.33 / 0.50 -> 0.73 / 0.71 |
| drop fingertip candidates on the arm side | fingertip precision 0.50 -> ~0.75 |
| no head-motion compensation (for comparison) | 0.61 / 0.53 |

No gain: recent-motion weighting of blobs, smoothing points over time, soft masks, joining fragments, size caps,
lower resolution than 128 px wide. On SAM 3's perfect masks the point rules reach palm 0.81-0.84 and wrist ~0.82, so most
remaining error is segmentation.

Limits: the first second (hands must move before their colour is known); colours that look alike (white glove vs coat,
beige glove next to beige objects); fingertips are not named; 2D only (Aria Gen 1 has no depth sensor; stereo from its
two greyscale side cameras could add 3D); needs the RGB camera, while Aria's own tracker uses the greyscale cameras.

## Files

| File | What |
|---|---|
| `hand_points.py` | the method (`HandPoints.step(frame)`), Aria-style record, operation count; `python hand_points.py video.mp4 out.jsonl` |
| `config.py` | paths (environment variables) and the clip lists |
| `reference.py` | offline reference: clip frames, SAM 3 masks, MediaPipe points (install notes inside) |
| `evaluate.py` | scores the method on the clips (`python evaluate.py --sets A B test`) |
| `render.py` | side-by-side videos, ours vs reference |
| `figures.py` | how-it-works figures |

## Run

```bash
cd classical_hand_points
export LABOS_HANDTRACK_ROOT=...            # see config.py for all paths
python hand_points.py some_video.mp4 out.jsonl          # the method alone: needs only numpy + opencv
LD_LIBRARY_PATH=<glstub> python reference.py            # once: clips + SAM 3 + MediaPipe reference
python evaluate.py --sets A B test
python render.py && python figures.py
```
