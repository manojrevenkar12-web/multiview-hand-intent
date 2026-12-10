# AGENTS.md

How to work in this repository. Read this before changing anything.

## Fast feedback

```bash
cmake -S . -B build && cmake --build build -j && ./build/mhi_tests   # C++ core, < 1 s
pip install -e ".[dev]" -c constraints.txt && pytest -q              # Python, < 5 s
mhi dev && mhi claims                                                # the dev study, about 2 minutes
```

## Invariants

1. **The core is the product.** Everything that would run on the headset (triangulation, skeleton, filter, features,
   classifier forward pass, event detection) lives in `cpp/` behind the C ABI in `cpp/include/mhi/mhi.h`. Python
   trains and measures; it never reimplements a core step for evaluation.
2. **No allocation, threads or randomness in the per-frame path.** RANSAC hypotheses are visited in a fixed order.
   No `-ffast-math`: the study's results are part of the contract.
3. **Same luck for every design.** Every random draw in the world is keyed (`src/mhi/lib/keyed.py`) by what it is
   about, never by call order. A design never changes what the world does.
4. **The classifier is trained on the train people only**, each design on its own features, then frozen in
   `results/models.json`. The held-out run uses those exact weights.
5. **Settings live in `configs/`.** No magic numbers in code; the C++ defaults exist only for the benchmark and tests.
6. **Reports are generated.** Never edit `README.md`, `docs/charts/` or `dashboard/public/data/` by hand: edit
   `docs/README.template.md` or the generators in `src/mhi/report/`.
7. **Held-out once.** `configs/claims.yml` is not edited after `mhi lock`; `mhi heldout` refuses to run twice or
   after anything it was locked against changed. A failed claim is reported in `docs/HELDOUT_LOG.md`, not rewritten.

## Conventions

- C++17, `-Wall -Wextra -Wpedantic` clean. Python 3.11+, numpy and PyYAML in the core; ruff for lint.
- Head frame: metres, x right, y down, z forward. Joints in the 21-point layout (wrist, then thumb to pinky).
- A change that alters how joints are estimated or gestures decided gets an ADR in `docs/adr/`.
- A new design is a block in `configs/platform.yml`, never a branch in the study code.
