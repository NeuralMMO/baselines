---
name: ship
description: Verify a change, prepare atomic commits and the PR brief, then stop before push. Use for "ship it", "prepare this for push", or "finish this change".
---

# Ship

Preconditions: the plan was approved and the code is written. If not, stop and
use `plan-change`.

## Steps

1. Run `python scripts/check.py --full`. If it fails, report the exact failing
   commands and stop. Do not edit to make a check pass without approval.
2. Run the `review-change` skill on the diff. Fix critical findings with
   approval. List warnings for the human.
3. Stage and commit in logical units. Use `.gitmessage`:
   `Why`, `What`, `Verified`, `Risk`. One change per commit.
4. Write the PR brief from `.agents/templates/pr.md` and
   `.github/pull_request_template.md`. Fill in all four sections. State any
   uncovered lines or waived findings honestly in "what is uncertain".
5. Stop. Tell the human to run `git push` from their own terminal.

Never run `git push`, `git push --force`, or any history rewrite in this skill.
The pre-push hook runs in the human's shell, not yours.
