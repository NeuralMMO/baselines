---
name: setup
description: Bootstrap a fresh clone for agent-assisted development. Use for "set up this repo", "run setup", or when hooks, skills or the venv are missing.
---

# Setup

Run the one supported command:

```
python scripts/dev_setup.py
```

It creates or refreshes `.venv`, installs `.[dev]`, installs the pre-commit and
pre-push hooks, generates the skill redirects, and runs `check.py --fast`.

If it fails, diagnose in this order:

1. Python version: 3.10 is required.
2. `uv` on PATH. If missing, print the install command and stop; do not install
   it silently.
3. Git hooks path: `git config --get core.hooksPath`. If set to a shared path,
   explain that project hooks will not install there.
4. Venv interpreter: `.venv/bin/python` or `.venv/Scripts/python.exe`.
5. Run the failing command from the output directly and report the exact error.

After success, report: what was installed, the hook types installed, and the
three commands to remember (`check.py --full`, `sync_skills.py --check`,
`git push` by the human). Do not push. Do not commit during setup.
