---
name: review-change
description: Review the current diff against the project checklist without editing. Use for "review this change", "check my diff", or before committing.
---

# Review change

You review. You do not edit files. Findings require human approval before any
fix is applied.

## Steps

1. Get the diff: `git diff <base>...HEAD` plus working-tree changes. Find the
   base with `git merge-base HEAD origin/2.1` or the current upstream.
2. Read `.agents/review/checklist.md`. Apply every section.
3. Do not re-report what ruff, tach or the fast tests already catch. Your job
   is semantics, scope and design.
4. Report findings as a list with: severity (`critical`, `warning`, `nit`),
   confidence (0-100), `file:line`, why it matters, and a concrete fix.
5. Block only on high-confidence critical issues. Everything else is advisory.
6. If the diff does not match the approved plan, report that as scope drift,
   even if the code itself is correct.
7. End with a one-sentence verdict: ready to commit, or needs changes.

A finding without a file and line is not a finding.
