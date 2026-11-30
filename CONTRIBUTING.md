# Contributing

This project is developed mostly by AI agents. `AGENTS.md` is the contract for
agents and humans alike. Read it first.

## Setup

```
python scripts/dev_setup.py
```

This works on Linux, macOS and Windows. It creates `.venv`, installs dev
dependencies, installs the pre-commit and pre-push hooks, sets the commit
template, and generates skill redirects. Re-run it after changing
`AGENTS.md`, skills, hooks or dependencies.

## Workflow

1. Ask your agent for a plan before non-trivial work. Approve it before code
   is written.
2. Implement in small steps and review each diff.
3. Run `python scripts/check.py --full` before pushing.
4. Commit with the `.gitmessage` sections: Why, What, Verified, Risk.
5. Run `git push` yourself. Agents never push.

## What the hooks do

- **pre-commit**: ruff lint and format, secret scan, file hygiene.
- **pre-push**: `check.py --full` (ruff, tach, fast tests, advisory diff
  coverage). This is the gate you asked for. `--no-verify` bypasses it, so CI
  is a signal only; the default branch is not protected.

## Checks

```
python scripts/check.py --fast         # quick
python scripts/check.py --full         # what the push hook runs
python scripts/check.py --fix          # apply ruff fixes
python -m pytest tests/fast -q         # no GPU, no model download
python -m pytest tests/slow -q -m slow # needs a GPU and downloads a model
.venv/bin/tach show --web              # dependency graph
```

Diff-cover currently reports changed-line coverage without blocking. It will
become a blocking gate only after the fast suite is mature.

## Agent configuration

There is one copy of the rules (`AGENTS.md`) and one copy of each skill
(`.agents/skills/<name>/SKILL.md`). Agents that read those paths directly need
no redirect. Claude, Cursor and Copilot get generated pointer files in
`.claude/skills/`, `.cursor/skills/` and `.github/skills/`. Zed, Codex and
opencode read `AGENTS.md` directly. Do not add a Zed `.rules` file: it would
shadow `AGENTS.md`.

After editing a skill, run:

```
python scripts/sync_skills.py
python scripts/dev_setup.py --check
```

## Review

The checklist is `.agents/review/checklist.md`. Reviews must name a file and
line. Style issues that ruff catches are out of scope for human review.
