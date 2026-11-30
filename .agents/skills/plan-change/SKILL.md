---
name: plan-change
description: Produce an implementation plan and wait for approval before any edit. Use for non-trivial changes, features, refactors, or when the request is ambiguous.
---

# Plan change

You produce a plan, not code. Do not create, edit or write any file in this
skill. The human approves the plan before implementation starts.

## Steps

1. Restate the request in one paragraph and confirm the scope boundary.
2. Read the relevant code. Name exact files, functions and line ranges. Never
   guess a symbol or a call site.
3. Trace the change end to end: entry point, impact, tests, config and docs.
4. Write the plan with these sections:
   - **Files** — exact paths and what changes in each.
   - **Approach** — the design, in a few sentences.
   - **Alternatives** — at least one other approach and the trade-off.
   - **Risks** — what could break, including training/eval semantics.
   - **Tests** — which fast tests to add or update.
   - **Decisions needed** — anything in tier 1 or tier 3 of the decision rule.
   - **Assumptions** — list every assumption you made.
5. If the request is ambiguous, put the ambiguity in "Decisions needed" and
   stop. Do not pick silently.
6. Wait for explicit approval. Only then implement, in small steps.

A typo or one-line fix needs a three-line plan, not a ceremony. Skip this
skill only for that case.
