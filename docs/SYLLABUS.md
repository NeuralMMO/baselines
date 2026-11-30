# Syllabus curriculum — removed module, kept as an adaptation reference

`syllabus_wrapper.py` and the `syllabus-rl` dependency were removed from this
repository on 2026-11-29. The code was RL-only (it wrapped the PufferLib/PPO
training loop) and nothing in the current workflows — running the pretrained
baselines via `train.py`/`evaluate.py`, or the `llm_harness` decision-model
work — used it. This document preserves what the module did and how its
mechanism works, so a future agent can re-implement the same idea for its most
likely reuse: **curriculum-ordered fine-tuning of decision models**.

## 1. What it was

Syllabus (the pinned fork `kywch/Syllabus@nmmo` of `syllabus-rl`) is an
automatic curriculum learning library for RL. It sits between the training
loop and the vectorized environments and controls **which task each
environment is given per episode**, advancing through a fixed ladder of
difficulty as the policy masters each stage.

In this repository it was wired like this:

| Component | File (now deleted) | Role |
| --- | --- | --- |
| `make_syllabus_env_creator(args, agent_module, make_env_creator)` | `syllabus_wrapper.py:17-32` | Built a sample env, the curriculum, and the syllabus-wrapped env creator |
| `create_sequential_curriculum(task_space)` | `syllabus_wrapper.py:35-54` | The 5-stage ladder and its stopping conditions |
| `create_basic_tasks(unit_count)` | `syllabus_wrapper.py:57-69` | The 10-task template, scaled by `unit_count` |
| `SyllabusTaskWrapper` | `syllabus_wrapper.py:72-176` | PettingZoo task wrapper: task assignment on `reset`, task-function injection |
| `train.py --syllabus` | `train.py` L12, L185, L216-224 (now removed) | CLI flag; disabled custom reward shaping; passed curriculum into `train_helper.train` |
| Env wiring | `reinforcement_learning/environment.py` L9, L11, L60-71 (now removed) | `SyllabusTaskWrapper` + `SyllabusSyncWrapper(update_on_step=False, task_space=env.task_space)` |
| Metrics | `train_helper.py` train loop (now removed) | `syllabus.log_metrics(data.wandb, step=data.global_step)` every iteration |

## 2. The curriculum that was actually used

### 2.1 Stage structure

`TaskSpace(200)` (task indices 0..199) held a **fixed list of 50 task specs**
(`sequential_task_list`, indices 0..49). `SequentialCurriculum` partitioned
them into five disjoint stages of ten, with a stopping condition on the first
four:

| Stage | Task indices | Difficulty | Advance when |
| --- | --- | --- | --- |
| 1 | 0–9 | easiest | `episode_return>=0.75&episodes>=20000` |
| 2 | 10–19 | easier | same |
| 3 | 20–29 | moderate | same |
| 4 | 30–39 | somewhat difficult | same |
| 5 | 40–49 | challenging | never (final stage) |

`SequentialCurriculum(curricula, stopping, task_space, return_buffer_size=5000)`
— the buffer of 5000 returns is what the stop conditions were evaluated over.

### 2.2 The task ladder

All 50 tasks were the **same ten objectives with scaled targets**
(`create_basic_tasks(unit_count)` with `unit_count` = 1, 3, 5, 7, 10):

| Predicate | Target at `unit_count` |
| --- | --- |
| `TickGE` (stay alive) | `50 * unit_count` ticks |
| `CountEvent EAT_FOOD` | `5 * unit_count` |
| `CountEvent DRINK_WATER` | `5 * unit_count` |
| `CountEvent HARVEST_ITEM` | `3 * unit_count` |
| `CountEvent GO_FARTHEST` | `3 * unit_count` |
| `CountEvent LEVEL_UP` | `2 * unit_count` |
| `CountEvent EQUIP_ITEM` | `unit_count` |
| `CountEvent CONSUME_ITEM` | `unit_count` |
| `CountEvent BUY_ITEM` | `unit_count` |
| `CountEvent PLAYER_KILL` | `unit_count` |

So the ladder is: *same objective shape, monotonically scaled targets* —
survival 50 → 500 ticks, kills 1 → 10, etc. That template-and-scale pattern is
the part most worth copying.

### 2.3 Task assignment mechanics (nmmo specifics, RL-only)

For completeness, how a task index became an env state:

1. The multiprocessing curriculum (`make_multiprocessing_curriculum`
   wrapping `MultiagentSharedCurriculumWrapper`) samples an index from the
   current stage and passes it as `new_task` into the worker env's `reset`.
2. `SyllabusTaskWrapper.reset(**kwargs)` popped `new_task`, took
   `task_list[new_task]`, and built
   `task_fn = make_task_from_spec(env.possible_agents, [spec] * N)` — one
   TaskSpec replicated across all 128 agents.
3. It called `env.reset(..., make_task_fn=lambda: self.task_fn)`. nmmo's
   `AgentTraining` game pack uses `make_task_fn` to generate the episode's
   tasks; each task's embedding is injected into `obs[agent]["Task"]`.
4. The outer `SyllabusSyncWrapper` kept the task distribution consistent
   across worker processes (`update_on_step=False`: sync on reset only).
5. Under `--syllabus`, `train.py` set `use_custom_reward=False` — the reward
   signal is *only* task completion, so the curriculum defines the objective.
   This is a load-bearing detail: the curriculum only works if stage rewards
   come from the staged tasks themselves.

`log_metrics` reported per-stage progress and transitions to wandb.

## 3. The transferable ideas

Strip away the env plumbing and four ideas remain, all directly applicable to
fine-tuning:

1. **Template-and-scale ladder.** Define each skill once as a template
   parameterized by difficulty, then instantiate the ladder by scaling the
   parameter. Do not hand-write stages.
2. **Objective stage gating.** Advance stages on a *measured* condition
   (metric ≥ threshold AND sample count ≥ floor), never on wall-clock or
   epoch count. The `&` of a quality condition and a minimum-samples condition
   prevents both premature promotion and fluke promotion.
3. **Disjoint stages, monotonic within stage.** A stage's data should not
   overlap the previous stage's, and difficulty must increase between
   adjacent stages.
4. **Curriculum defines the objective.** While a curriculum is active, the
   loss should come from the staged data/objectives alone — no competing
   auxiliary shaping (the analog of `use_custom_reward=False`).

## 4. Adapting to fine-tuning decision models

This repository's decision-model data lives in `runs/systemone-*.jsonl`
(one record per agent-tick: the `state`, the `questions`, the answers, the
chosen action, confidence, reward, token counts). A curriculum for fine-tuning
a decision model on that data is a **data-selection schedule**, not an env
wrapper. The Syllabus mechanism maps over like this:

| Syllabus (RL) | Fine-tuning analog |
| --- | --- |
| Task index sampled per `reset` | Examples sampled per training batch from the current stage's pool |
| `TaskSpace(200)` index space | A partitioning of the example pool into stage pools |
| Stage stopping condition over returns/episodes | Gate over a success metric computed on a held-out slice of the stage (e.g., survival rate, task completion, or calibrated-answer accuracy) AND a minimum number of training examples seen in the stage |
| `use_custom_reward=False` | Train only on stage examples; no auxiliary losses while the curriculum is active |
| `log_metrics` to wandb | Log current stage, stage-local metrics, and promotion events every eval |
| Multiprocess sync wrapper | Not needed — selection happens in the training process before batching |

### 4.1 Recommended shape of a re-implementation

- **Difficulty parameter:** reuse the template-and-scale pattern. For nmmo
  decision data, natural templates are: (a) tick index within the episode
  (early-game survival ticks are easy, contested late-game ticks are hard),
  (b) question-battery branch (vitals → movement → combat/economy), (c) task
  predicate type with scaled targets, exactly as in §2.2.
- **Gate:** per stage, hold out a fixed eval slice; promote when
  `metric >= threshold AND stage_examples >= N_min`. A faithful translation
  of the original constants is `threshold=0.75` on episode return and
  `N_min=20000` episodes — for fine-tuning, re-derive both from the
  metric's variance; do not copy them blindly.
- **Sampling:** within a stage, sample uniformly; across the epoch loop,
  re-evaluate the gate every K steps. Keep the final stage unbounded
  (train to convergence there).
- **Logging:** current stage, per-stage metric trajectory, and the gate
  decision at each evaluation — the analog of `syllabus.log_metrics`.

### 4.2 Pseudocode

```python
@dataclass
class Stage:
	name: str
	pool: Dataset  # disjoint per stage
	threshold: float  # promote when eval_metric >= threshold
	min_examples: int  # AND at least this many examples trained on


class FineTuneCurriculum:
	def __init__(self, stages: list[Stage], eval_metric, k_steps: int):
		self.i = 0
		self.seen = 0

	def batch(self, k_steps: int):
		stage = self.stages[self.i]
		yield sample(stage.pool, batch_size=...)

		self.seen += ...
		if self.i < len(self.stages) - 1 and self.seen >= self.k_steps:
			metric = eval_metric(self.stages[self.i].holdout)
			if metric >= stage.threshold:
				self.i += 1
				self.seen = 0
			log(stage=stage.name, metric=metric, promoted=...)
```

(Sketch only — the gate in the original was evaluated continuously over a
return buffer; a fine-tuning port should evaluate on a fixed cadence.)

### 4.3 What was deliberately dropped with the code

- `SyllabusTaskWrapper._create_testing_task_list` (a ~360-line unused task
  generator) and `create_manual_task_list` — nmmo predicate archaeology, not
  needed for fine-tuning.
- `change_task` (a `pass` stub) and a commented-out LLM-task `exec` block —
  both dead on arrival; do not resurrect the `exec` pattern.
- The env/task-space/multiprocessing plumbing, per §4's mapping table.

If RL curriculum training is ever needed again, recover it from git history
(`git log -- syllabus_wrapper.py`) rather than from this document, and
re-check the upstream `syllabus-rl` API — this document describes the pinned
`kywch/Syllabus@nmmo` fork, not the current library.
