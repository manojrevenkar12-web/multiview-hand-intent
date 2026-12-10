# SKILLS.md

Repeatable tasks, with the steps that keep the study honest.

## Add a gesture

1. Add the class to `CLASSES` in `src/mhi/world/hand.py` and its script branch in `make_session` (what the hand does,
   which frames are labelled, which frame is the reference for latency).
2. Add its mix, duration and parameters to `configs/world.yml`; add a near-miss to `negatives` if one exists.
3. If no existing feature can see it, add one to `mhi_frame_features` (C++) and its 2D analogue to
   `mono_features`, bump `MHI_FEATURES` and `N_FEATURES`, and add a C++ test.
4. Run `mhi dev`; write any new claim before the next held-out run, never after.

## Change a tracker stage

1. Write the ADR first (`docs/adr/`): what changes, what it should improve, what it may cost.
2. Change `cpp/src/mhi.cpp`; add a C++ test (`cpp/tests`) and a Python test against truth (`tests/test_core.py`).
3. Add the stage as a switch in `mhi_params` so the study can ablate it; add the design block in `configs/platform.yml`.
4. `mhi dev`, then `mhi bench`: report both the accuracy change and the cost per frame.

## Run the held-out people

1. `mhi claims` holds on dev; `mhi lock` records the hashes of claims, dev results and classifiers.
2. `mhi heldout` once. Record the outcome, failed claims included, in `docs/HELDOUT_LOG.md`.
3. `mhi readme && mhi export`; commit results, README, charts and dashboard data together.
