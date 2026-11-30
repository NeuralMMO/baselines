# Review checklist

Use this for both the in-agent `review-change` skill and the independent
reviewer in Phase 2. Do not duplicate ruff, tach or pytest findings.

## Intent and scope

- Does the diff match the approved plan and the commit messages?
- Any drive-by changes, unrelated formatting, new dependencies, or config
  changes that were not approved?
- Is the diff small enough to understand? If not, say so.

## Correctness

- Edge cases: empty inputs, missing keys, zero/negative values, device mismatch.
- Error paths: are exceptions handled or propagated with context?
- Seeds and determinism: does the change silently alter RNG order?
- Shapes and dtypes: especially in reward wrappers and the task encoder.
- Off-by-one in curriculum stages and tick counts.

## Tests

- Is new behavior covered by a fast test?
- Would the test fail without the change?
- Any slow/GPU/model test accidentally left in the fast lane?
- Any test writing to the repository instead of `tmp_path`?

## Architecture

- Is the code in the right module according to `docs/ARCHITECTURE.md`?
- Any new import cycle or reach into another module's internals?
- Config values in `config.yaml`, not hardcoded in Python.
- Duplicated logic that already exists elsewhere.
- Hidden global state or mutable module-level containers.

## Readability

- Names say what the thing is and does.
- New public functions have type hints and a docstring explaining why.
- Comments explain why, not what.
- No dead code, commented-out code, or debug prints in library code.
- Error messages name the file, value or function to fix.

## Data and safety

- No secrets, tokens or personal paths.
- No `pickle.load` on untrusted input; checkpoint loads stay self-produced.
- No destructive filesystem operations or overwriting checkpoints.

## Performance

- No accidental O(n^2) loops over agent or task lists.
- No GPU synchronisation inside a training loop.
- No unnecessary tensor copies.

## Repo-specific

- Tabs and line length 100 (ruff handles this).
- `reinforcement_learning/clean_pufferl.py` is copied upstream; leave it alone.
- `train.py` exits at import without CUDA, so keep pure logic in importable
  modules (`config_utils.py`) and keep slow/GPU tests out of `tests/fast/`.
- Curriculum pickles are generated data, never hand-edited.
