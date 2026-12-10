# ADR 0001: Get the 3D hand from geometry, then learn the gesture

## Context

A headset has several calibrated cameras looking at the same hand. The gesture (pinch, tap, grab, swipe) is a
property of the 3D hand over time, not of any one image.

## Decision

Each camera's 2D keypoints are triangulated into a 3D hand by geometry with priors (robust triangulation, the
person's bone lengths, a temporal filter). A small learned classifier reads scale-free features of that 3D hand over
a short window. The classifier is trained offline and runs on device in the same C++ core.

## Consequences

- Every stage can be switched off and measured (the six designs in `configs/platform.yml`).
- The features are in hand lengths, so the classifier does not depend on hand size or distance.
- The classifier must be told how much of the hand was seen: a filled-in joint is a guess, and the classifier learns
  to weigh it (the two "seen" features).
