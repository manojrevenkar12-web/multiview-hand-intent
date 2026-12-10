# ADR 0002: Complete the hand rather than drop frames

## Context

Fingers fold out of sight exactly when people tap and grab, and an opposed thumb hides behind the index from the
cameras above the hand. Robust triangulation alone leaves the hand incomplete in about one frame in five, and a
classifier that needs all 21 joints sees nothing in those frames.

## Decision

Learn the person's bone lengths from the first confident second. Correct joints that break them by a little; reject
joints that break them by a lot as wrong matches. Place a joint seen by one camera on that camera's viewing ray at the
learned bone length from its parent (the solution nearer the predicted position). Carry a joint no camera sees with
its relative pose and decaying relative velocity for at most 0.2 s.

## Consequences

- The complete-hand share rises by about 15 points and tap and grab become recognisable.
- A carried joint can be wrong; the "seen" features let the classifier discount it.
- Bone lengths learned from noisy early frames are slightly biased; the correction band (12%) is wide enough to leave
  ordinary noise alone.
