# multiview-hand-intent

**Hand tracking and gesture recognition for a headset with four cameras: a C++17 core that turns 2D keypoints from
every camera into a 3D hand, and a learned temporal classifier that turns the 3D hand into pinch, tap, grab and
swipe.** On a headset the hands are the mouse: a missed pinch is a click that did not happen, and a false one is a
click nobody asked for. This repository is the tracker, the classifier and the evidence of what each stage is worth,
measured on 10 held-out people the system never trained on.

![F1](docs/charts/f1.svg)

- **Robust multi-view triangulation.** Every joint is triangulated from the cameras that saw it, with RANSAC over
  view pairs and Gauss-Newton refinement of the reprojection error, so one camera's confident mistake does not move
  the joint ([cpp/src/mhi.cpp](cpp/src/mhi.cpp)).
- **A skeleton prior.** The person's bone lengths are learned from the first second of confident triangulations.
  Joints that break them are corrected or rejected as wrong matches; a joint only one camera sees is placed on that
  camera's viewing ray at the learned bone length from its parent; a joint no camera sees is carried with its
  relative pose and velocity for at most 0.2 s. The hand stays complete when fingers fold out of sight.
- **A One-Euro filter** on every coordinate: little smoothing when the hand moves fast, much when it rests.
- **Features a classifier can trust.** Ten scale-free features per frame (thumb-index gap and its speed, index
  extension, index tip speed along the palm normal, curl and its speed, palm velocity) plus how much of the hand, and
  of the pinch, was actually seen rather than filled in.
- **A learned temporal classifier with hysteresis.** A small network over a 60-fps window of 8 frames, trained
  in numpy, run on device by the C++ core (the two agree to 1e-12, tested), then an event detector with confirmation,
  hysteresis and a refractory period, so one held pinch is one click.
- **Measured, not asserted.** A simulated headset world with its own truth, six designs compared on the same hands,
  pre-registered claims locked before the held-out people were run once.

The tracker runs in **132 µs per frame** for four cameras and 21 joints on one CPU core (`mhi bench`; machine-dependent).

## Is it worth it? Six designs on the same hands

- **One camera, 2D**: The best single camera's 2D keypoints and the same learned classifier: what a phone or a one-camera device sees.
- **All cameras, plain triangulation**: Linear triangulation over every view that reported the joint, nothing else.
- **Robust triangulation**: RANSAC over view pairs and reprojection refinement; no skeleton prior, no filter.
- **Robust + skeleton, no filter**: Learned bone lengths and kinematic fill of hidden joints; no temporal filter.
- **Full tracker + learned classifier**: Robust triangulation, skeleton prior, One-Euro filter and the learned temporal classifier with hysteresis.
- **Full tracker + hand-tuned rules**: The same 3D hand, but thresholds instead of the learned classifier.

Classifiers are trained on 12 different people. Every design meets the same people, sessions, lighting,
occlusions and detector mistakes (keyed randomness, [src/mhi/lib/keyed.py](src/mhi/lib/keyed.py)).

### Results (held-out: 10 people, 30 sessions, 30 minutes, 351 gestures)

Gestures: 65 grab, 132 pinch, 88 swipe, 66 tap. Sessions by lighting: 4 backlit, 9 dim, 17 good. Seed 47.

| Design | Macro F1 | Pinch F1 | False gestures / min | False pinches / min | Near-pinches that fired | Pinch latency (ms) | Joint error (mm) | p95 (mm) | Complete hand | Tip jitter (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| One camera, 2D | 0.809 | 0.77 | 3.13 | 2.27 | 38% | 50 | – | – | – | – |
| All cameras, plain triangulation | 0.414 | 0.84 | 0.77 | 0.67 | 22% | 58 | 11.0 | 31.8 | 87.4% | 55.1 |
| Robust triangulation | 0.398 | 0.83 | 1.00 | 0.77 | 26% | 67 | 10.8 | 27.6 | 85.8% | 261.8 |
| Robust + skeleton, no filter | 0.910 | 0.86 | 1.43 | 1.27 | 43% | 50 | 10.1 | 31.1 | 96.9% | 32.8 |
| **Full tracker + learned classifier** | 0.940 | 0.93 | 0.97 | 0.50 | 19% | 50 | 7.9 | 22.0 | 97.4% | 6.6 |
| Full tracker + hand-tuned rules | 0.747 | 0.92 | 6.70 | 0.40 | 5% | 83 | 7.9 | 22.0 | 97.4% | 6.6 |

![Per gesture](docs/charts/per_class.svg)

What the numbers say:

- **Three dimensions beat one camera.** With the same classifier, one camera's 2D keypoints reach macro F1 0.81;
  the full tracker reaches 0.94, better for 10 of 10 people. False pinches fall from 2.27
  to 0.50 a minute: in 2D a thumb in front of the index looks like a pinch.
- **The skeleton is what makes the hand usable.** Robust triangulation alone gives a complete 21-joint hand in
  86% of frames; folded fingers are exactly the ones the cameras lose, so tap F1 without the skeleton is
  0.00. With the skeleton: 97%.
- **Robust triangulation trims the tail, not the mean.** p95 joint error 31.8 → 27.6 mm, the mean barely
  moves: outliers are rare, and dropping views costs accuracy under noise. Stated as a pre-registered limit.
- **The filter removes jitter without lag.** Fingertip jitter 32.8 → 6.6 mm per frame; the full hand is
  within 7.9 mm on average (22.0 mm at p95); a pinch is recognised a median of 50 ms after contact.
- **Learning beats thresholds overall, not everywhere.** Hand-tuned rules on the same 3D hand reach 0.75; the
  learned classifier 0.94. But a hard gap threshold fires on 5% of near-pinches against 19% for the
  learned classifier, which reads a fast approach as intent. Also a pre-registered limit.

![False gestures](docs/charts/false.svg)
![Joint error](docs/charts/error.svg)

### The full design against each other design, person by person

| Against | Macro F1 gain | People where the full design is better |
|---|---|---|
| One camera, 2D | +0.131 | 10 of 10 |
| All cameras, plain triangulation | +0.526 | 10 of 10 |
| Robust triangulation | +0.541 | 10 of 10 |
| Robust + skeleton, no filter | +0.030 | 9 of 10 |
| Full tracker + hand-tuned rules | +0.193 | 10 of 10 |

### Pre-registered claims (9 of 9 hold on the held-out people)

Written after the dev people, locked by hash (`results/heldout.lock`) before the held-out people ran once
([configs/claims.yml](configs/claims.yml), [docs/HELDOUT_LOG.md](docs/HELDOUT_LOG.md)).

- ✅ **three_dimensions_beat_one_camera**: The full tracker recognises gestures better than one camera's 2D keypoints with the same classifier: macro F1 at least 0.06 higher, at most half the false pinches, and better for at least 8 of 10 people.
- ✅ **learned_classifier_beats_rules**: On the same 3D hand, the learned temporal classifier beats hand-tuned thresholds by at least 0.10 macro F1, for at least 8 of 10 people.
- ✅ **skeleton_completes_the_hand**: The skeleton prior (learned bone lengths, one-camera completion on the ray, kinematic fill) raises the share of frames with a complete 21-joint hand by at least 10 points over robust triangulation alone.
- ✅ **filter_cuts_jitter_without_adding_lag**: The One-Euro filter cuts fingertip jitter by at least half and lowers the mean joint error, while pinch latency rises by no more than one frame (17 ms).
- ✅ **robust_triangulation_trims_the_tail**: Robust triangulation (RANSAC over view pairs, refinement) lowers the 95th-percentile joint error by at least 5% against plain triangulation over every view.
- ✅ **limit_robust_alone_barely_moves_the_mean**: Stated limit: robust triangulation alone does not lower the mean joint error by 5% or more; the gains come from the skeleton and the filter.
- ✅ **sub_centimetre_hand**: The full tracker's mean joint error is under 10 mm and its 95th percentile under 30 mm.
- ✅ **pinch_is_reliable_and_fast**: The full design detects pinches with F1 of at least 0.90, at a median of no more than 67 ms (four frames) after contact, with fewer than 1.5 false gestures of any kind a minute.
- ✅ **limit_rules_resist_near_pinches**: Stated limit: a hard gap threshold fires on fewer near-pinches (thumb stops 2-4 cm short) than the learned classifier does.

## Limits

- **The world is simulated.** Hands, gestures, cameras and the 2D detector are models in [configs/](configs/): pixel
  noise, lighting, self-occlusion, dropouts that last a few frames, confident outliers, swapped fingertips and
  calibration drift. No image is rendered and no detector is trained; the tracker, the classifier and the event
  detector are the real code.
- **One hand, right only, no hand-object contact.** Two-hand interaction, objects in the hand and other people's
  hands in view are not modelled.
- **Detection settings were tuned on the dev people for the full design** (hysteresis, refractory period); the other
  designs share them. The refractory period (0.5 s) means two pinches closer than that count as one.
- **Bit for bit on one machine, not across CPUs.** On another CPU the vectorised maths rounds differently in the
  last bits, and a handful of events at a decision boundary go the other way (one false gesture in 30 minutes, on
  GitHub's runners). CI reruns the dev people with the committed classifiers and requires every number within 5% or
  two events; it then retrains the classifiers and requires every claim verdict to stay the same (`mhi reproduce`).
- **Geometry first, learning second.** Production hand trackers regress 3D pose from images with learned models; here
  the 3D comes from geometry and priors so every stage can be measured on its own. The learned part is the gesture
  classifier.

## Run it

```bash
cmake -S . -B build && cmake --build build -j && ./build/mhi_tests
pip install -e ".[dev]" -c constraints.txt
pytest -q
mhi dev && mhi claims          # train on 12 people, evaluate on 10, about 62.2 s for the evaluation
mhi readme && mhi export && mhi bench
```

Dashboard: `cd dashboard && npm ci && npm run dev`: a replay of the tracked hand against the true one with the
classifier's probabilities, every design side by side, the 3D accuracy and each person's result.

![Dashboard](docs/screens/overview.png)

## Layout

```
cpp/include/mhi/mhi.h    the C ABI: triangulation, tracker, features, classifier, events
cpp/src/mhi.cpp          the C++17 core
cpp/tests, cpp/bench     C++ tests and the per-frame benchmark
src/mhi/world            the simulated headset: hand kinematics, gesture scripts, cameras, the 2D detector
src/mhi/pipeline.py      monocular features, the feature window, the classifier (numpy training), rules
src/mhi/study            designs, training, evaluation, claims, reproduction
configs/                 world, platform and claims; every number the study uses
dashboard/               React + motion dashboard over results/
docs/                    ADRs, the held-out log, README template and charts
```

README.md is generated from [docs/README.template.md](docs/README.template.md) by `mhi readme`.
