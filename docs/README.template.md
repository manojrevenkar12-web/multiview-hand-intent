# multiview-hand-intent

**Hand tracking and gesture recognition for a headset with four cameras: a C++17 core that turns 2D keypoints from
every camera into a 3D hand, and a learned temporal classifier that turns the 3D hand into pinch, tap, grab and
swipe.** On a headset the hands are the mouse: a missed pinch is a click that did not happen, and a false one is a
click nobody asked for. This repository is the tracker, the classifier and the evidence of what each stage is worth,
measured on {{users}} {{split}} people the system never trained on.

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
- **A learned temporal classifier with hysteresis.** A small network over a {{fps}}-fps window of 8 frames, trained
  in numpy, run on device by the C++ core (the two agree to 1e-12, tested), then an event detector with confirmation,
  hysteresis and a refractory period, so one held pinch is one click.
- **Measured, not asserted.** A simulated headset world with its own truth, six designs compared on the same hands,
  pre-registered claims locked before the held-out people were run once.

The tracker runs in **{{bench}} per frame** for four cameras and 21 joints on one CPU core (`mhi bench`; machine-dependent).

## Is it worth it? Six designs on the same hands

{{designs}}

Classifiers are trained on {{train_users}} different people. Every design meets the same people, sessions, lighting,
occlusions and detector mistakes (keyed randomness, [src/mhi/lib/keyed.py](src/mhi/lib/keyed.py)).

### Results ({{split}}: {{users}} people, {{sessions}} sessions, {{minutes}} minutes, {{gestures}} gestures)

Gestures: {{gesture_mix}}. Sessions by lighting: {{lighting}}. Seed {{seed}}.

| Design | Macro F1 | Pinch F1 | False gestures / min | False pinches / min | Near-pinches that fired | Pinch latency (ms) | Joint error (mm) | p95 (mm) | Complete hand | Tip jitter (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
{{table}}

![Per gesture](docs/charts/per_class.svg)

What the numbers say:

- **Three dimensions beat one camera.** With the same classifier, one camera's 2D keypoints reach macro F1 {{f1_m}};
  the full tracker reaches {{f1_l}}, better for {{users_m}} of {{users}} people. False pinches fall from {{fpinch_m}}
  to {{fpinch_l}} a minute: in 2D a thumb in front of the index looks like a pinch.
- **The skeleton is what makes the hand usable.** Robust triangulation alone gives a complete 21-joint hand in
  {{avail_r}} of frames; folded fingers are exactly the ones the cameras lose, so tap F1 without the skeleton is
  {{tap_r}}. With the skeleton: {{avail_s}}.
- **Robust triangulation trims the tail, not the mean.** p95 joint error {{p95_n}} → {{p95_r}} mm, the mean barely
  moves: outliers are rare, and dropping views costs accuracy under noise. Stated as a pre-registered limit.
- **The filter removes jitter without lag.** Fingertip jitter {{jit_s}} → {{jit_l}} mm per frame; the full hand is
  within {{mpjpe_l}} mm on average ({{p95_l}} mm at p95); a pinch is recognised a median of {{lat_l}} ms after contact.
- **Learning beats thresholds overall, not everywhere.** Hand-tuned rules on the same 3D hand reach {{f1_r}}; the
  learned classifier {{f1_l}}. But a hard gap threshold fires on {{near_r}} of near-pinches against {{near_l}} for the
  learned classifier, which reads a fast approach as intent. Also a pre-registered limit.

![False gestures](docs/charts/false.svg)
![Joint error](docs/charts/error.svg)

### The full design against each other design, person by person

| Against | Macro F1 gain | People where the full design is better |
|---|---|---|
{{cmp_table}}

### Pre-registered claims ({{held}} hold on the {{split}} people)

Written after the dev people, locked by hash (`results/heldout.lock`) before the held-out people ran once
([configs/claims.yml](configs/claims.yml), [docs/HELDOUT_LOG.md](docs/HELDOUT_LOG.md)).

{{claims}}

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
mhi dev && mhi claims          # train on {{train_users}} people, evaluate on {{users}}, about {{seconds}} s for the evaluation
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
