# Classical hand points (Aria-style subset)

Hand points from an egocentric RGB stream with **no learned model and no setup step**: per hand, left/right, a confidence,
the palm centre, the wrist and fingertip candidates, in 2D image pixels, written as Aria's 21 named landmark slots
(the ones we can't estimate are marked missing). About **4 M operations per frame** (about 1.8 M when a headset IMU gives
the head motion), 1.3 ms/frame on one CPU core in Python + OpenCV (Ryzen 9 9950X, frames already in memory).

`held_object.py` adds, per hand, a **crop box for a VLM**: a region meant to take in every object relevant to the hand
(held, touched, or pointed at by a held tool). It also gives a rough mask and box of the **object it is holding** and a
tighter hand+object box. Same rules: classical, no setup. Hands + held object + crop: 9.3 ms/frame on average (median
5.0, 95th percentile 22.0) on one CPU thread. On 8 test clips the crop holds 90% of the relevant object area for the
hands we find, 82% when missed hands count as 0 (see "Crop box").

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

A held object moves with the hand. The step groups tracked points by their motion over time (the idea behind
GenMatter, done with classical parts):

1. *Points*: corners are tracked frame to frame at 320x240 (pyramidal Lucas-Kanade; a point is kept only if tracking
   it back lands within 0.5 px), topped up every 3rd frame to 1500 points.
2. *Two motions*, every 3rd frame over the last 9 frames (0.3 s): head motion = homography (RANSAC) fitted to all
   points alive over that time; hand motion = move + turn + scale fitted with RANSAC to dense optical flow (DIS) on the
   hand blob at 160x120 (gloves have too few corners to fit it from points).
3. *Point scores*: each point within 8 palm radii of the hand, not on the arm's side, is predicted back 0.3 s both ways.
   The arm's side = more than 1.25 palm radii from the palm toward the wearer's body (a fixed spot below the picture):
   the sleeve moves with the hand too and used to count as object. Where the two predictions differ by >= 2 px: score = (scene error - hand error) / (scene error + hand
   error + 0.5): near +1 for a point that moved with the hand, near -1 for one that stayed with the scene. Each point
   keeps a fading mean of its scores (x0.8 per step), so the evidence travels with the point and stays when the hand
   stops.
4. *Object region*: points with mean score > 0.1 are object points. The region is the convex hull of the object points
   that chain to the hand (each within 2 palm radii of the blob or of a point already in), plus the blob pixels near
   them, minus the blob. Between steps the last region moves with the palm.
5. *Long thin objects* (pipettes) have few corners. Straight segments (LSD, 320x240) are added to the object if they start
   at the hand or object, point away from the palm and lie where the picture differs from 0.6-3 s ago (head motion
   removed), so a line that was already on the bench is not added.
6. *Holding or empty*: `held_score` = how many object points there are (log) + the share of the points within 1.5 palm
   radii that are object points + a hand-shape term (a hand curled around something is less solid, leaves gaps inside
   its convex hull, and its object reaches further), each centred and scaled. Constants are means and spreads on tuning
   clips A; `holding` = object found and `held_score` >= -0.07 (keeps 80% of carrying hands on A). Only then does
   `grasp_box` grow past the hand.
7. *Crop box*: the hand's box grown by 3.5 palm radii toward the other hand, 2 up, 1 away from the other hand and 0 down
   (toward the wearer), joined with the object box when holding. Amounts chosen on tuning clips A + B.

Published methods used: corners, Shi & Tomasi (CVPR 1994); point tracking, Lucas & Kanade (IJCAI 1981), pyramidal by
Bouguet (Intel 2000); forward-backward check, Kalal et al. (ICPR 2010); RANSAC, Fischler & Bolles (CACM 1981); DIS flow,
Kroeger et al. (ECCV 2016); LSD line segments, Grompone von Gioi et al. (PAMI 2010). The rest (point scores, arm cut,
change check, holding score, crop shape) is this project's own.

Output per hand: `holding`, `held_score`, `points`, `object_mask` (160x120, a rough region), `object_box`, `grasp_box`
(hand + object when holding, else the hand's box), `crop_box`, in 640x480 pixels. `HeldObjects.step` takes the 640x480 frame.

**Reference** (`reference_objects.py`, offline): SAM 3 masks for 19 lab-object prompts (pipette, tube, plate, ...).
A SAM 3 hand *carries* an object when the object touches it and, while the hand moves (>= 12 px in 0.3 s after head
motion is removed), the object's mask moves with the hand rather than staying put. A hand is *empty* when every
object it touches stayed put; other cases are not scored. Objects merely touched (a plate under a resting hand) are not
"carried": motion cannot see them and they are not what the hand is working with.

### Crop box

Relevant objects (offline, from the SAM 3 masks): those the hand carries or touches, and those at the far tip of a touched
long thin object, e.g. the plate under a pipette tip. Hands with at least one relevant object, hands we found:

| Clips | box | relevant object area inside | objects >= 90% inside | box size (share of picture) | hand box grown evenly to the same size |
|---|---|---|---|---|---|
| tuning A | hand | 0.25 | 0.06 | 0.05 | 0.25 |
| tuning A | hand+object | 0.49 | 0.23 | 0.09 | 0.49 |
| tuning A | **crop** | 0.79 | 0.55 | 0.15 | 0.72 |
| tuning B | hand | 0.27 | 0.06 | 0.05 | 0.27 |
| tuning B | hand+object | 0.51 | 0.24 | 0.10 | 0.49 |
| tuning B | **crop** | 0.83 | 0.61 | 0.17 | 0.70 |
| test (8) | hand | 0.36 | 0.09 | 0.05 | 0.36 |
| test (8) | hand+object | 0.54 | 0.29 | 0.09 | 0.61 |
| test (8) | **crop** | 0.90 | 0.76 | 0.18 | 0.86 |

Counting missed hands as 0, on the test clips (`render_crop.py`): relevant object area inside 0.82 (per clip 0.78-0.86),
objects >= 90% inside 0.71, hands with *every* relevant object >= 90% inside 0.51. 8.5% of the hands with a relevant
object are missed; 5.7% of the hands we report are not on a SAM 3 hand.

Most of the gain is the size of the crop: growing the hand box evenly to the same size already gives 0.86 on test, the
choice of directions adds 0.04 (0.07 / 0.13 on A / B).

Limits: the crop is a region, not a list of objects, and takes in things that don't matter. Two hands close together can
merge into one, and a cream container can be taken for a beige glove; both give a wrong crop. Long racks get cut off. The
labels are SAM 3's, with mistakes (a held bottle left out, objects behind the hand counted as touched). The test clips
were never tuned on, but several versions have been scored on them, so a final number needs new clips.

Outlining each relevant object separately did not work: of the regions found by graph segmentation (Felzenszwalb &
Huttenlocher 2004) with hierarchical grouping (Uijlings et al. 2013), the two ranked best included a held or touched
object only 12-17% of the time (A+B).

### Held object and hand+object box

"any object" = every object steps 4-5 find; "holding" = the default output (step 6). "Points only" = the version before
the arm cut, the line segments and the near-hand share, shown for the default output.

| Clips | method | object found | object box IoU | hand+object box IoU | object inside hand+object box | object reported on an empty hand |
|---|---|---|---|---|---|---|
| tuning A | hand box only | - | - | 0.40 | 0.42 | - |
| tuning A | any object | 0.98 | 0.33 | 0.60 | 0.82 | 0.91 |
| tuning A | **holding** | 0.79 | 0.28 | 0.58 | 0.77 | 0.28 |
| tuning A | points only | 0.78 | 0.24 | 0.52 | 0.71 | 0.31 |
| tuning B | hand box only | - | - | 0.44 | 0.36 | - |
| tuning B | any object | 0.92 | 0.30 | 0.59 | 0.81 | 0.85 |
| tuning B | **holding** | 0.80 | 0.27 | 0.59 | 0.78 | 0.24 |
| tuning B | points only | 0.86 | 0.22 | 0.51 | 0.68 | 0.35 |
| test (8, never tuned on) | hand box only | - | - | 0.55 | 0.59 | - |
| test (8, never tuned on) | any object | 0.92 | 0.27 | 0.56 | 0.86 | 0.90 |
| test (8, never tuned on) | **holding** | 0.58 | 0.17 | 0.55 | 0.78 | 0.26 |
| test (8, never tuned on) | points only | 0.70 | 0.18 | 0.54 | 0.76 | 0.30 |

On the tuning clips the new steps help clearly (hand+object box IoU +0.06 / +0.08). On test they barely do: fewer false
objects on empty hands (0.30 -> 0.26), but the holding check now misses 42% of carrying hands (30% before), and the box
overlaps the true hand+object box no better than the hand's own box does (0.55). The object mask is rough and often
spills onto bench or sleeve.

### What was tried

These tests, and the UMI ones below, were run on the points-only version or earlier ("previous version" in the table =
region votes, before point tracking).

Per-region cues, carrying hands of A+B, AUC of object regions vs scene regions (vs hand parts the colour
blob missed):

| Cue | AUC |
|---|---|
| one step's motion vote, grey error (previous version) | 0.75 (0.49) |
| same, averaged over 0.1, 0.3, 0.6 s | 0.78 (0.48) |
| structural similarity (SSIM) instead of grey error | 0.73 (0.46) |
| gradient direction agreement | 0.68 |
| edges that move with the hand (chamfer, 160x120; per edge pixel at 320x240 with orientation: 0.64) | 0.61 |
| spectral-residual saliency (Hou & Zhang 2007) on a crop around the hand | 0.67 (0.75) |
| frequency-tuned saliency / colour contrast with the bench | 0.41 / 0.48 |
| edge density | 0.67 |
| the hand method's YCrCb colour table (objects are 1% hand-coloured, the scene 3%) | 0.50 |
| distance to the hand / hand-relative position (palm radii along and across the fingers) | 0.79 / 0.78 |
| sum of motion, distance, position, saliency | 0.85, but boxes no better (object box IoU A 0.25, B 0.18) |
| **tracked points whose 0.3 s path follows the hand (used)** | **0.89 per point (0.65)** |

Other attempts: an object colour table like the hand's (YCrCb bins more common on the object than around it) gives mask
IoU 0.13 even when built from the object's true pixels in the same frame, 0.06 from the previous second (transparent
plates show the bench, white pipettes match paper and coats). Chaining hand motion frame by frame from tracked points
separates better (0.93) but breaks on 55% of hands (gloves have few corners), hence dense flow for the hand. Turning
object points into a mask: a watershed flood from the points spills over plain coat and bench (no corners there to stop
it); superpixels holding object points miss too much; the hull was best. Keeping region votes where points confirm them
adds little. Moving the arm cut along the estimated wrist direction changes nothing, because that direction is
often wrong; cutting toward a fixed spot below the picture (step 3) is what helped. Lighter tracking (9 px window, 10 iterations) and a 400-point homography fit cost
nothing in accuracy.

Ceilings: our hand blob + a perfect object gives hand+object box IoU 0.81. Half of the carried objects reach more than
4 palm radii from the blob (median 3.8, 90th percentile 7), mostly pipettes. Remaining loss: about 6 in 10 object
points lie on the scene (A+B carrying hands). Scene points near the hand are the most likely to score as moving with it
(in one step a quarter of those within 2 palm radii score above 0.3, against 4% further out), but there are many more
scene points further out, so false object points sit at a median 1.85 palm radii from the blob (true ones 0.63).
Two explanations tested and ruled out: points sliding along the hand's edge (their tracking error is lower than true
object points', median 13 vs 21, so filtering on it removes object points) and a flat-scene head-motion model
(fitting the scene motion locally around each hand instead of one homography for the frame changes nothing).

**UMI** (Universal Manipulation Interface: 6 public demo videos from real.stanford.edu, a GoPro with a fisheye lens
fixed to a handheld gripper, pick a cup and place it on a saucer):

- *Hand tracker: does not apply.* Its premise is a head camera with hands moving against the scene. On UMI the camera
  is bolted to the gripper, whose ArUco tags give the strongest corners, so the head-motion fit follows the gripper and
  the table gets learned as "hand". The fisheye lens also breaks the homography until the frames are undistorted
  (UMI's published GoPro calibration, `cv2.fisheye`; a headset ships its own calibration).
- *Held-object step, given the gripper* (SAM 3 mask, prompt "robotic arm"; head motion from points off the gripper;
  frames undistorted; cup carried = touches the gripper and stays put in the picture while the scene moves; 60 carrying
  / 122 empty decided frames): hand+object box contains **all** of the carried cup (cover 1.00; gripper box alone
  0.61), box IoU 0.93 vs 0.88. The object's own box is unusable (IoU 0.05): everything fixed to the camera moves "with
  the hand", including gripper parts the SAM 3 mask misses, so an object is reported on 0.98 of empty grippers (0.88
  with the holding score, which is built for hands).

Test scripts and data: `D:\labos\umi` (not in this folder: one-off harness).

## Files

| File | What |
|---|---|
| `hand_points.py` | the method (`HandPoints.step(frame)`), Aria-style record, operation count; `python hand_points.py video.mp4 out.jsonl` |
| `held_object.py` | held object per hand (`HeldObjects.step(frame, hands, t)`); `python held_object.py video.mp4 out.jsonl` |
| `config.py` | paths (environment variables) and the clip lists |
| `reference.py` | offline reference: clip frames, SAM 3 masks, MediaPipe points (install notes inside) |
| `reference_objects.py` | offline held-object reference: SAM 3 object masks, carried / empty hands |
| `evaluate.py` | scores the method on the clips (`python evaluate.py --sets A B test`) |
| `evaluate_objects.py` | scores the held-object step (`python evaluate_objects.py --sets A B test`) |
| `evaluate_crop.py` | scores the crop box against the relevant objects (`python evaluate_crop.py --sets A B test`) |
| `render.py` | side-by-side videos, ours vs reference |
| `render_objects.py` | side-by-side held-object videos |
| `render_crop.py` | crop videos (our boxes, relevant objects, the crops) + accuracy with missed hands counted |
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
python held_object.py some_video.mp4 out.jsonl          # hands + held object + crop box
python reference_objects.py                             # once: SAM 3 objects + carried reference
python evaluate_objects.py --sets A B test
python evaluate_crop.py --sets A B test
python render_crop.py --sets test
python render_objects.py && python figures_objects.py
```
