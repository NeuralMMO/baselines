![figure](https://neuralmmo.github.io/_static/banner.jpg)

# ![icon](https://neuralmmo.github.io/_build/html/_images/icon.png) Welcome to the Platform!

[![PyPI version](https://badge.fury.io/py/nmmo.svg)](https://badge.fury.io/py/nmmo)
[![](https://dcbadge.vercel.app/api/server/BkMmFUC?style=plastic)](https://discord.gg/BkMmFUC)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/cloudposse.svg?style=social&label=Follow%20%40jsuarez5341)](https://twitter.com/jsuarez5341)

[Documentation](https://neuralmmo.github.io "Neural MMO Documentation") is hosted by github.io.

## Installation

This project requires **Python 3.10** and a GPU (NVIDIA CUDA or AMD ROCm); CPU is not supported. The easiest way to set it up is with [uv](https://docs.astral.sh/uv/):

```
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv
uv pip install -e .[dev]
source .venv/bin/activate
```

On AMD GPUs, install the ROCm build of PyTorch afterwards:

```
uv pip install torch --index-url https://download.pytorch.org/whl/rocm6.3
```

## Training

To test if the installation was successful (with the `--debug` mode), run the following command:

```
python train.py --debug --no-track
```

To log the training process, edit the wandb section in `config.yaml` and remove `--no-track` from the command line. The `config.yaml` file contains various configuration settings for the project.

### Agent zoo and your custom policy

The baseline model is `neurips23_start_kit` under the `agent_zoo` directory; use it with the `-a` argument.

```
python train.py -a neurips23_start_kit
```

You can also create your own policy by creating a new module under the `agent_zoo` directory, which should contain `Policy`, `Recurrent`, and `RewardWrapper` classes.

## Replay generation

The `policies` directory contains a set of trained policies. For your models, create a directory and copy the checkpoint files to it. To generate a replay, run the following command:

```
python train.py -m replay -p policies
```

The replay file ends with `.replay.lzma`. You can view the replay using the [web viewer](https://kywch.github.io/nmmo-client/).

## Evaluation

The evaluation script supports the pvp and pve modes. The pve mode spawns all agents using only one policy. The pvp mode spawns groups of agents, each controlled by a different policy.

To evaluate models in the `policies` directory, run the following command:

```
python evaluate.py policies pvp -r 10
```

This generates 10 results json files in the same directory (by using `-r 10`), each of which contains the results from 200 episodes. Then the task completion metrics can be viewed using:

```
python analysis/proc_eval_result.py policies
```

## LLM harness

`llm_harness/` lets a **System One decision model** — TypeSafe's Jev, or
anything else speaking the same API — play Neural MMO. It talks to `nmmo.Env`
directly instead of going through PufferLib, so it runs on CPU.

A decision model never writes text. It answers typed questions against a
`state` and returns a choice, a probability or a score. So the harness is not a
prompt loop:

- `llm_harness/perception.py` — compiles an observation into the JSON `state`,
  including the legal menu, and renders a prose view for humans.
- `llm_harness/actions.py` — turns the action masks into a short legal menu.
- `llm_harness/questions.py` — builds one question battery per tick, with the
  legal options as choice criteria, and composes the answers back into an
  action. Every answer is legal by construction, so there is nothing to parse.
- `llm_harness/systemone.py` — stdlib HTTP client for `POST /v1/systemone`,
  with retries and usage accounting. No new dependency.
- `llm_harness/policy.py` — deterministic survival rules first (eat, drink a
  potion, step away), then the model.
- `llm_harness/adapter.py`, `llm_harness/env.py` — the nmmo boundary.

The API key is read from `TYPESAFE_API_KEY`. It is never logged.

Play an episode:

```
python scripts/play_systemone.py --agents 8 --ticks 100
```

Each agent gets one request per tick; agents are queried concurrently. Every
agent-tick is written to `runs/systemone-<timestamp>.jsonl` with the action,
the answer confidence, the reward and the token counts. The run ends with
calls, tokens, an estimated cost and p50/p95 latency.

No API and no key are needed to exercise the plumbing:

```
python scripts/play_systemone.py --dry-run --show-state
python scripts/smoke_llm_env.py --show-prompt     # random actions, no model
```

### Live debug view

```
python scripts/play_systemone.py --agents 8 --ticks 100 --debug
```

Open <http://127.0.0.1:8765/> while it runs. The page shows the 15x15 local
map with the agents overlaid, the vitals and task, and four tabs for this
agent-tick: **Prompt** (the exact `state` and `questions` sent), **Response**
(the answers, chosen action and confidence), **Latency** (sparkline, p50/p95
and token counts) and **History** (recent actions). Pause, Step +1, a speed
slider, an agent selector and a frame scrubber are all live; the server binds
only to 127.0.0.1 and needs no extra package.

The view stays up after the episode so you can scrub through it; press Ctrl-C
to stop it, or pass `--no-hold` to exit immediately. It works with `--dry-run`
too, and combines with `--replay`.

### Watch it

Neural MMO 2.1 has no live renderer (`nmmo.render` ships only a stub), so an
episode is recorded and then replayed in the browser:

```
python scripts/play_systemone.py --agents 8 --ticks 100 --replay
```

That writes `runs/systemone-<timestamp>.replay.lzma` next to the JSONL log.
Open <https://kywch.github.io/nmmo-client/>, choose _upload a json / lzma
file_, and pick it. `--dry-run --replay` works without a key, and recording
costs nothing beyond a few kilobytes per tick.

The pure layers are covered by `tests/fast/test_llm_harness_*.py`, which import
neither nmmo nor the network.

## Jev survivors

`jev_agents/` puts Jev in the role the survivors play in the Jevler2 survival game,
on top of `llm_harness`. Three survivors (Ada, Bram, Cleo) start together, each with a
Jevler2 personality preset, and share a group goal: by default, harvest 3 rations,
3 potions and 2 whetstones together, tracked as one nmmo team task.

```
python scripts/play_jev_agents.py                          # offline bot, free
python scripts/play_jev_agents.py --provider fake          # the System One path, offline
python scripts/play_jev_agents.py --provider systemone --ticks 300 --env-file .env
python -m pytest tests/fast -q -k jev_agents               # no nmmo, no network
python scripts/bench_viewer.py                             # reader for data/benchmarks/ at http://127.0.0.1:8766
```

### Watch it live (Windows, Linux, macOS)

Set up once (creates `.venv` with Python 3.10 and Neural MMO 2.1.2; uses `uv` if you
have it):

```
python scripts/setup_jev.py          # Windows
python3 scripts/setup_jev.py         # Linux / macOS
```

On Linux and macOS, Neural MMO 2.1.2 installs from source and needs a C compiler:
`sudo apt install build-essential` (Debian/Ubuntu), `sudo dnf install gcc` (Fedora), or
`xcode-select --install` (macOS). The setup script says so if one is missing.

Then build the double-click launcher on the machine that will use it:

| System | Command | Result |
| --- | --- | --- |
| Windows | `python scripts/build_launcher.py` (needs `pip install ziglang`) | `build\JevSurvivors.exe` |
| macOS | `python3 scripts/build_launcher.py` | `build/JevSurvivors.app` |
| Linux | `python3 scripts/build_launcher.py [--install]` | `build/jev-survivors.desktop` (`--install` adds it to the applications menu) |

Double-click it, or run `python scripts/jev_live.py` (`.venv/bin/python` on Linux and
macOS, `.venv\Scripts\python.exe` on Windows). Your browser opens the live viewer at
http://127.0.0.1:8790 (or the next free port). Pick the offline bot, fake Jev or real Jev
and press Start. You see the map with the survivors, creatures and resources, each
survivor's HP, food, water and current option, and Jev's decisions (choice probabilities,
danger, fit) as they happen. Pause, Step, the speed, the camera and Stop work during the
game.

- `play_jev_agents.py --live [options]` starts a game set up on the command line in the
  same viewer.
- `python scripts/smoke_jev_live.py` plays a short game through the viewer's API and checks
  it (`--attach` uses a viewer a launcher started). CI runs it, with setup, tests, games and
  the launcher, on Linux, macOS and Windows: `.github/workflows/jev-agents.yml`.
- Keep the launcher in this folder or `build/`; it starts `.venv`'s Python from here.
  The macOS app is not signed, but a locally built app opens without a warning.
- A real Jev game reads `TYPESAFE_API_KEY` from the environment, this repo's `.env`, or a
  sibling `Jevler2/.env`. The page only says whether a key was found. A game stops by
  itself when no viewer has been open for 60 s, and a viewer started from a launcher quits
  two minutes after the last page closes.
