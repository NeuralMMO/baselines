# data/

Local benchmark data. Git ignores everything here except this README and `.gitignore`.

`data/benchmarks/` holds one folder per batch, and each `session_*.jsonl` inside it, at
any depth, is one run:

```
python scripts/play_jev_agents.py --seed 1 --log-dir data/benchmarks/bot-baseline
python scripts/play_jev_agents.py --seed 2 --log-dir data/benchmarks/bot-baseline
python scripts/bench_viewer.py          # read them at http://127.0.0.1:8766
```

- An optional `batch.json` in a batch folder names it: `{"title": "...", "notes": "..."}`.
- A run's scenario is the `scenario` key of its config (`--set scenario=<name>`); runs
  without one are listed as "free play".
- Keep comparisons fair: the same seeds, run count, ticks and settings in every batch
  you compare.
