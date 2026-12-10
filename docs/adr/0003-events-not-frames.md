# ADR 0003: Score events, not frames

## Context

People experience clicks, not per-frame probabilities. A held pinch that flickers below threshold becomes two clicks;
a one-frame spike becomes a click nobody made.

## Decision

Per-frame probabilities go through an event detector with confirmation (three frames), hysteresis (open at 0.8,
close at 0.2) and a refractory period (0.5 s). Evaluation matches detected events one-to-one to true gestures of the
same class, with 0.15 s of slack before and 0.25 s after; everything unmatched is a false gesture.

## Consequences

- F1, false gestures a minute and latency are measured on what a person would feel.
- Two pinches closer than 0.5 s count as one: a stated limit.
