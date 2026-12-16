# Classical hand points (Aria-style subset)

Hand points from an egocentric RGB stream with **no learned model and no setup step**: per hand, left/right, a confidence,
the palm centre, the wrist and fingertip candidates, in 2D image pixels, written as Aria's 21 named landmark slots
(the ones we can't estimate are marked missing). About **4 M operations per frame** (about 1.8 M when a headset IMU gives
the head motion), 1.3 ms/frame on one CPU core in Python + OpenCV (Ryzen 9 9950X, frames already in memory).

`held_object.py` adds, per hand, the **object it is holding**: a rough mask, its box and a hand+object box that grows
to take in the object when the hand looks like it is holding something (the region to crop for a VLM). Same rules:
classical, no setup. Hands + held object: 3.7 ms/frame.

Builds on the idea in `imu_hand_pipeline/` (separate hand motion from head motion). Neural networks (SAM 3, MediaPipe)
are used only offline, in `reference.py`, to score the method.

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

## Held object

A held object moves with the hand. Every 3rd frame the step compares the frame with the one 9 frames (0.3 s) earlier,
at the same 160x120 working size:

1. *Two motions*: head motion (the hand method's corner + RANSAC homography fit) and the hand's own motion (a
   move + turn + scale transform fitted with RANSAC to dense optical flow (DIS) on the hand blob).
2. *Regions*: the picture is cut into small regions that follow edges (watershed from seeds 4 px apart).
3. *Votes*: each region within 4 palm radii of the hand, on the finger side of the wrist, is predicted from the old
   frame both ways. Hand prediction clearly better (mean error < 0.85 x scene error - 1 grey level): "held";
   the reverse: "scene"; else no vote. Deciding per region instead of per pixel is what makes this work: single pixels
   are too noisy.
4. *Memory*: votes go into a map per hand that moves with the palm and fades (x0.85 per step, ~1 s). Object = net "held"
   regions touching the hand. Between steps the last mask moves with the palm.
5. *Holding or empty*: step 4 finds "something" next to most moving hands (the hand's own outline, its shadow, what it
   is reaching for). A hand curled around an object is less solid (blob area / convex hull area: median 0.83 holding,
   0.92 empty), leaves gaps inside its hull, and its object reaches further. `held_score` = sum of the three, each
   centred and scaled by its median and spread on tuning clips A; `holding` = object found and `held_score` >= -0.49
   (keeps 80% of carrying hands on A). Only then does `grasp_box` grow past the hand.

Output per hand: `holding`, `held_score`, `object_mask` (160x120), `object_box`, `grasp_box` (hand + object when holding,
else the hand's box), in 640x480 pixels.

**Reference** (`reference_objects.py`, offline): SAM 3 masks for 19 lab-object prompts (pipette, tube, plate, ...).
A SAM 3 hand *carries* an object when the object touches it and, while the hand moves (>= 12 px in 0.3 s after head
motion is removed), the object's mask moves with the hand rather than staying put. A hand is *empty* when every
object it touches stayed put; other cases are not scored. Objects merely touched (a plate under a resting hand) are not
"carried": motion cannot see them and they are not what the hand is working with.

"any object" = every object step 4 finds; "holding" = the default output (step 5).

| Clips | method | object found | object box IoU | hand+object box IoU | object inside hand+object box | object reported on an empty hand |
|---|---|---|---|---|---|---|
| tuning A | hand box only | - | - | 0.40 | 0.42 | - |
| tuning A | any object | 0.98 | 0.27 | 0.54 | 0.76 | 0.91 |
| tuning A | **holding** | 0.78 | 0.22 | 0.52 | 0.70 | 0.45 |
| tuning B | hand box only | - | - | 0.44 | 0.36 | - |
| tuning B | any object | 0.91 | 0.21 | 0.47 | 0.72 | 0.85 |
| tuning B | **holding** | 0.78 | 0.18 | 0.44 | 0.65 | 0.50 |
| test (8, never tuned on) | hand box only | - | - | 0.55 | 0.59 | - |
| test (8, never tuned on) | any object | 0.92 | 0.21 | 0.52 | 0.80 | 0.88 |
| test (8, never tuned on) | **holding** | 0.69 | 0.15 | 0.52 | 0.75 | 0.33 |

What this means, on the test clips: when a hand carries something, the hand+object box contains 3/4 of it instead of
3/5, so a crop sent to a VLM shows more of what the hand is working with; an empty moving hand gets a (false) object a
third of the time instead of almost always. The box also takes in some spill, so its overlap with the true hand+object
box does not improve (0.52 vs 0.55). The object's own box is rough (IoU 0.15-0.27): thin pipette tips (1-2 px at
160x120) and plain plastic give few votes, and nearby things that move with the hand (sleeve, parts of the hand the
colour blob missed) get some. Holding vs empty is the weakest part: the three shape/reach cues separate them with AUC
0.71 (A) / 0.73 (B); no other cue tried did better (object size, vote strength, stability over time, contrast with
the bench, fingertip count: AUC 0.49-0.63).

What was tried (tuning clips A, carried objects, object box IoU / hand+object box IoU, unless noted):

| Approach | Result |
|---|---|
| hand box stretched toward the fingers | 0.22 / 0.46 |
| change mask next to the hand (frame differencing after head motion) | ~0.05 (touched objects) |
| dense flow per pixel, residual = hand motion | 0.23 / 0.51; floods plain areas |
| + flow only on edges, + move/turn/scale hand motion | same |
| colour (even the object's true colours, from SAM 3) | mask IoU 0.13: transparent plates show the bench, white pipettes match paper and coats |
| edge regions (perfectly chosen) | 0.26 at 160x120 |
| **regions + two-motion votes (final)** | **0.27 / 0.54** |
| + closeness, brightness, finger-side terms | no better on B |
| all settings (reach, gap, memory, thresholds, seeds) | flat within 0.01 |

Ceilings: our hand blob + a perfect object gives hand+object box IoU 0.81; perfectly chosen regions give object box IoU
0.78 at 160x120 (0.91 at 320x240). The loss is in deciding which regions are held: one step's motion score separates
object regions from the scene with AUC 0.73 and from leftover hand regions not at all (0.45).

**UMI** (Universal Manipulation Interface: 6 public demo videos from real.stanford.edu, a GoPro with a fisheye lens
fixed to a handheld gripper, pick a cup and place it on a saucer):

- *Hand tracker: does not apply.* Its premise is a head camera with hands moving against the scene. On UMI the camera
  is bolted to the gripper, whose ArUco tags give the strongest corners, so the head-motion fit follows the gripper and
  the table gets learned as "hand". The fisheye lens also breaks the homography until the frames are undistorted
  (UMI's published GoPro calibration, `cv2.fisheye`; a headset ships its own calibration).
- *Held-object step, given the gripper* (SAM 3 mask, prompt "robotic arm"; head motion fitted outside it; frames
  undistorted; cup carried = touches the gripper and stays put in the picture while the scene moves; 60 carrying /
  122 empty decided frames; "any object" mode, since the holding score is built for hands): hand+object box contains
  **0.97** of the carried cup (gripper box alone 0.61), box IoU 0.93 vs 0.88. The object's own box is unusable
  (IoU 0.05): votes also land on the table seen between the fingers and on gripper edges the SAM 3 mask misses, and an
  object is reported on 0.98 of empty grippers.

Test scripts and data: `D:\labos\umi` (not in this folder: one-off harness).

## Files

| File | What |
|---|---|
| `hand_points.py` | the method (`HandPoints.step(frame)`), Aria-style record, operation count; `python hand_points.py video.mp4 out.jsonl` |
| `held_object.py` | held object per hand (`HeldObjects.step(small, hands, t)`); `python held_object.py video.mp4 out.jsonl` |
| `config.py` | paths (environment variables) and the clip lists |
| `reference.py` | offline reference: clip frames, SAM 3 masks, MediaPipe points (install notes inside) |
| `reference_objects.py` | offline held-object reference: SAM 3 object masks, carried / empty hands |
| `evaluate.py` | scores the method on the clips (`python evaluate.py --sets A B test`) |
| `evaluate_objects.py` | scores the held-object step (`python evaluate_objects.py --sets A B test`) |
| `render.py` | side-by-side videos, ours vs reference |
| `render_objects.py` | side-by-side held-object videos |
| `figures.py` | how-it-works figures |
| `figures_objects.py` | how the held-object step works, on one frame |

## Run

```bash
cd classical_hand_points
export LABOS_HANDTRACK_ROOT=...            # see config.py for all paths
python hand_points.py some_video.mp4 out.jsonl          # the method alone: needs only numpy + opencv
LD_LIBRARY_PATH=<glstub> python reference.py            # once: clips + SAM 3 + MediaPipe reference
python evaluate.py --sets A B test
python render.py && python figures.py
python held_object.py some_video.mp4 out.jsonl          # hands + held object
python reference_objects.py                             # once: SAM 3 objects + carried reference
python evaluate_objects.py --sets A B test
python render_objects.py && python figures_objects.py
```
