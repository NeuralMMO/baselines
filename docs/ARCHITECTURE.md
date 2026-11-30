# Architecture and API reference

This is the working reference for this repository. It is written so an agent can
make a correct change without opening the Neural MMO or PufferLib
sources, or most project files. When it disagrees with the code, the code wins;
fix this file in the same commit as the fix.

Pinned versions this describes:

| Dependency        | Version                                                     |
| ----------------- | ----------------------------------------------------------- |
| Python            | 3.10                                                        |
| `nmmo`            | 2.1.2                                                       |
| `pufferlib[nmmo]` | 0.7.3                                                       |
| `torch`           | 2.x (`torch.load` defaults to `weights_only=True` from 2.6) |

Contents:

1. [Ground rules](#1-ground-rules)
2. [Module map and dependencies](#2-module-map-and-dependencies)
3. [Neural MMO 2.1.2 API](#3-neural-mmo-212-api)
4. [PufferLib API](#4-pufferlib-api)
5. [Project modules in detail](#5-project-modules-in-detail)
6. [End-to-end flows](#6-end-to-end-flows)
7. [Data formats](#7-data-formats)
8. [Recipes](#8-recipes)
9. [Gotchas](#9-gotchas)

---

## 1. Ground rules

- **Run from the repository root.** `config.yaml`, curriculum pickles, eval
  files and map paths are all relative to the current working directory.
- **No CPU training.** `train.py:20-24` calls `sys.exit` at import when CUDA is
  unavailable. `evaluate.py` imports
  `train`, so it inherits this. Pure logic lives in importable modules
  (`config_utils.py`, `analysis/proc_eval_result.py`, the `scripts/` tools).
  ROCm uses the same `torch.cuda` API as CUDA.
- **Tabs, line length 100.** Ruff owns formatting; never hand-fight it.
- **Generated data is never hand-edited:** curriculum pickles, checkpoints,
  trainer state, eval JSON/TSV, maps, replay files. Tests write to `tmp_path`.
- **One gate.** `python scripts/check.py --full` must pass before push. It runs
  ruff, tach, `pytest tests/fast`, a secret scan and advisory diff coverage.
- **Never push.** The human pushes; agents do not. Non-trivial changes require
  an approved `plan-change` plan first.

---

## 2. Module map and dependencies

`tach.toml` is the machine-readable version of this table. Change both together.

| Module                   | Owns                                                                                                   | May import                                                               |
| ------------------------ | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| `agent_zoo`              | Policies, recurrent models, reward wrappers                                                            | `reinforcement_learning` (for `BaseStatWrapper`)                         |
| `reinforcement_learning` | Env config, PufferLib loop, stats                                                                      | nothing first-party                                                      |
| `curriculum_generation`  | Task encoder, sampler, manual curricula                                                                | nothing first-party                                                      |
| `neurips23_evaluation`   | Held-out task definitions                                                                              | `curriculum_generation`                                                  |
| `analysis`               | Offline result processing                                                                              | `evaluate`, `train`, `train_helper`                                      |
| `llm_harness`            | System One decision-model harness: state compiler, legal menu, questions, HTTP client, live debug view | nothing first-party                                                      |
| `jev_agents`             | Jev survivors in Jevler2's role: personalities, multi-tick options, help requests, danger/fit/reflection, team goal | `llm_harness` (menu ids, `SystemOneClient`)                              |
| `train`                  | Training entry point                                                                                   | `reinforcement_learning`, `train_helper`, `config_utils`, `torch_compat` |
| `train_helper`           | Replay and training helpers                                                                            | `reinforcement_learning`                                                 |
| `evaluate`               | Evaluation entry point                                                                                 | `agent_zoo`, `reinforcement_learning`, `train`, `torch_compat`           |
| `config_utils`           | Pure config merging                                                                                    | nothing                                                                  |
| `torch_compat`           | `torch.load` compatibility shim                                                                        | nothing                                                                  |

There are no cycles. Inspect with `.venv/bin/tach show --web`.

```
config.yaml ──> config_utils.merge_config ──> train.py ──> environment.make_env_creator
                                                  │              │
                                                  │              ├─> agent_zoo policy
                                                  │              └─> reward wrapper
manual_curriculum.py ──> task_encoder ──> pickle ──> nmmo AgentTraining ──> env tasks
train.py ──> train_helper ──> clean_pufferl ──> checkpoints / replay
evaluate.py ──> policies/*.json ──> analysis/proc_eval_result.py ──> score TSVs
```

---

## 3. Neural MMO 2.1.2 API

`nmmo.Env` is `nmmo.core.env.Env`. `nmmo.config` is the module
`nmmo.core.config`, so `nc.Medium`, `nc.Terrain`, etc. are config mixins.
Direct imports used by this project:

```python
import nmmo
import nmmo.core.config as nc
import nmmo.core.game_api as ng
from nmmo.task.task_spec import TaskSpec, check_task_spec, make_task_from_spec
from nmmo.task import base_predicates as bp
from nmmo.task.task_api import OngoingTask
from nmmo.entity.entity import EntityState
from nmmo.lib import material
from nmmo.lib.event_code import EventCode
from nmmo.systems import item as Item
from nmmo.systems import skill as Skill
from nmmo.render.replay_helper import FileReplayHelper
```

### 3.1 Config system (`nmmo/core/config.py`)

A config is a class whose **uppercase class attributes** are copied into an
instance `_data` dict by `Template.__init__`. Properties such as
`PLAYER_VISION_DIAMETER`, `MAP_BORDER`, `MAP_N_OBS` and `POSSIBLE_AGENTS` are
computed and are not stored in `_data`.

Key methods:

| Method                                        | Behavior                                                                                              |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `set(k, v)`                                   | Set an attribute; asserts `env_initialized is False`. Any key is accepted.                            |
| `override(**kwargs)`                          | Assert each key exists, then `set`.                                                                   |
| `set_for_episode(k, v)`                       | Temporary change; refuses `OBS_ATTRS` and `IMMUTABLE_ATTRS`, cannot enable a system disabled at init. |
| `reset()`                                     | Restore all episode-only changes.                                                                     |
| `items()`, `keys()`, `values()`, `__iter__()` | Iterate `_data`.                                                                                      |
| `original`                                    | The original `_data` dict (used in replay metadata).                                                  |
| `enabled_systems`, `system_states`            | Enabled systems and one-hot list over `GAME_SYSTEMS`.                                                 |

`GAME_SYSTEMS = ["TERRAIN", "RESOURCE", "COMBAT", "NPC", "PROGRESSION",
"ITEM", "EQUIPMENT", "PROFESSION", "EXCHANGE", "COMMUNICATION"]`. A system whose
mixin is absent from the class MRO gets `*_SYSTEM_ENABLED = False` automatically.
This project's configs inherit nine mixins and **omit `Communication`**, so
communication actions and observations are disabled.

`validate(config)` requires `HORIZON < MAX_HORIZON`, Terrain for
Resource/Profession, Combat for NPC, Item for Equipment/Profession/Exchange.

Presets:

| Preset   | `PATH_MAPS`   | `PLAYER_N` | `MAP_SIZE` | `MAP_CENTER` | `NPC_N` | `HORIZON` |
| -------- | ------------- | ---------- | ---------- | ------------ | ------- | --------- |
| `Small`  | `maps/small`  | 64         | 64         | 32           | 32      | 128       |
| `Medium` | `maps/medium` | 128        | 160        | 128          | 128     | 1024      |
| `Large`  | `maps/large`  | 1024       | 1056       | 1024         | 1024    | 8192      |

Important base defaults: `MAX_HORIZON=2**15-1`, `HORIZON=1024`,
`TASK_EMBED_DIM=4096`, `PROVIDE_ACTION_TARGETS=True`,
`PROVIDE_NOOP_ACTION_TARGET=True`, `PROVIDE_DEATH_FOG_OBS=False`,
`PLAYER_VISION_RADIUS=7` (diameter 15, obs tiles 225), `ITEM_INVENTORY_CAPACITY=12`,
`MARKET_N_OBS=384`, `PRICE_N_OBS=99`, `PLAYER_BASE_HEALTH=100`,
`PROGRESSION_LEVEL_MAX=10`, `MAP_N_TILE=16`, `MAP_RESET_FROM_FRACTAL=True`,
`MAP_FORCE_GENERATION=True`.

Useful mixin defaults:

| Mixin         | Defaults you may need                                                                              |
| ------------- | -------------------------------------------------------------------------------------------------- |
| `Terrain`     | `TERRAIN_FLIP_SEED=False`, thresholds Void 0.0, Water .30, Grass .70, Foilage .85                  |
| `Resource`    | `RESOURCE_BASE=100`, depletion 5, starvation 10, dehydration 10, `RESOURCE_RESILIENT_POPULATION=0` |
| `Combat`      | `COMBAT_SPAWN_IMMUNITY=20`, melee/range/mage damage 10, reach 3                                    |
| `Progression` | `PROGRESSION_LEVEL_MAX=10`, combat XP scale 6, ammunition 15, consumable 30                        |
| `NPC`         | `NPC_N=None`, spawn aggressive .80, neutral .50, passive .00, level 1-10                           |
| `Item`        | `ITEM_N=17`, `ITEM_INVENTORY_CAPACITY=12`                                                          |
| `Equipment`   | weapon base/level damage 5/5, ammunition 5/10, tool defense 15                                     |
| `Profession`  | capacities 1; respawns tree .105, ore .10, crystal .10, herb .02, fish .02                         |
| `Exchange`    | `MARKET_N_OBS=384`, `PRICE_N_OBS=99`, listing duration 3                                           |

**What this project sets** (`reinforcement_learning/environment.py:28-49`,
`evaluate.py:48-76`, `config.yaml`):

| Config key                      | Training source                      | Meaning / trap                                                                    |
| ------------------------------- | ------------------------------------ | --------------------------------------------------------------------------------- |
| `PROVIDE_ACTION_TARGETS`        | `True`                               | Adds `ActionTargets` masks to observations                                        |
| `PROVIDE_NOOP_ACTION_TARGET`    | `True`                               | Adds one extra no-op index at the **end** of target spaces                        |
| `MAP_FORCE_GENERATION`          | `env.map_force_generation`           | `False` in config, so existing maps are reused                                    |
| `PLAYER_N`                      | `env.num_agents`                     | default 128; agent IDs are 1..128                                                 |
| `HORIZON`                       | `env.max_episode_length`             | default 1024                                                                      |
| `MAP_N`                         | `env.num_maps`                       | default 256                                                                       |
| `PLAYER_DEATH_FOG`              | `env.death_fog_tick`                 | **Inert.** nmmo reads `DEATH_FOG_ONSET`; `set()` accepts arbitrary keys silently. |
| `PATH_MAPS`                     | `f"{env.maps_path}/{env.map_size}/"` | e.g. `maps/train/128/`                                                            |
| `MAP_CENTER`                    | `env.map_size` (128)                 | `MAP_SIZE` stays 160, so `MAP_BORDER=(160-128)//2=16`                             |
| `NPC_N`                         | `env.num_npcs` (256)                 |                                                                                   |
| `TASK_EMBED_DIM`                | `env.task_size` (2048)               | Must equal pickle embedding width                                                 |
| `RESOURCE_RESILIENT_POPULATION` | `env.resilient_population` (0.2)     |                                                                                   |
| `COMBAT_SPAWN_IMMUNITY`         | `env.spawn_immunity` (20)            |                                                                                   |
| `GAME_PACKS`                    | `[(ng.AgentTraining, 1)]`            | Selects curriculum sampling each episode                                          |
| `CURRICULUM_FILE_PATH`          | `env.curriculum_file_path`           | dill-loaded at Env init                                                           |

`EvalConfig` additionally sets `TASK_EMBED_DIM=2048`, `PLAYER_N=128`,
`HORIZON=1024`, `NPC_N=256`, `RESOURCE_RESILIENT_POPULATION=0`,
`COMBAT_SPAWN_IMMUNITY=20`, `TERRAIN_FLIP_SEED=True`, `MAP_CENTER=128`,
`MAP_FORCE_GENERATION=False`, `MAP_GENERATE_PREVIEWS=True`, and for `pve`
`MAP_N=4`/`PATH_MAPS="maps/pve_eval/"`, for `pvp` `MAP_N=256`/
`PATH_MAPS="maps/pvp_eval/"`.

### 3.2 Env lifecycle (`nmmo/core/env.py`)

```python
Env(config: nmmo.config.Default = nmmo.config.Default(), seed=None)
reset(seed=None, options=None, map_id=None, make_task_fn=None, game=None)
    -> (obs_dict, info_dict)
step(actions: Dict[int, Dict[str, Dict[str, Any]]])
    -> (obs_dict, rewards_dict, terminated_dict, truncated_dict, infos_dict)
```

Construction: seeds RNG, marks config initialized, generates maps via
`config.MAP_GENERATOR(config).generate_all_maps(seed)`, creates `Realm`,
`possible_agents = list(range(1, PLAYER_N+1))`, one `Observation` per possible
agent, `_dummy_task_embedding = zeros(TASK_EMBED_DIM, float16)`, a
`GameStateGenerator`, `tasks=None`, `agent_task_map={}`, validates
`CURRICULUM_FILE_PATH` by `dill.load`, and builds `Game` objects from
`GAME_PACKS`.

Task selection at reset, in precedence order:

1. `make_task_fn()` result.
2. explicit `game`.
3. curriculum file or `GAME_PACKS`: sample a game by `sampling_weight`, use
   its tasks.
4. otherwise reuse the current game and reset its tasks.

After reset: `_map_task_to_agent()` assigns only the **first** task per agent,
and `obs[a].reset(...)` writes `task.embedding` into `obs[a]["Task"]` (zero if
missing). `info[a] = {"task": task.name}` when a task was assigned.

`Env.agents` is the alive-agent list; `possible_agents` never changes.
`env.realm`, `env.config`, `env.obs`, `env.tasks`, `env.agent_task_map` are the
public hooks used by this project. `env.max_num_agents` comes from the
PufferLib wrapper, not nmmo.

`step`: validates actions (string keys resolved, disabled actions dropped,
`None` dropped), runs `realm.step`, updates alive/dead sets, calls
`game.update`, recomputes observations and `_compute_rewards()`. Dead agents get
reward −1 by default (`assign_dead_reward=True`).

### 3.3 Observation space

`gym.spaces.Dict` with the same keys for every agent:

| Key             | Shape / dtype                  | Notes                                                                    |
| --------------- | ------------------------------ | ------------------------------------------------------------------------ |
| `CurrentTick`   | scalar `Discrete(MAX_HORIZON)` |                                                                          |
| `AgentId`       | scalar `Discrete(PLAYER_N+1)`  | IDs are 1..PLAYER_N                                                      |
| `Task`          | `(TASK_EMBED_DIM,)` float16    | zero when no task                                                        |
| `Tile`          | `(225, 3[+1])` int16           | columns row, col, material id; +1 fog column iff `PROVIDE_DEATH_FOG_OBS` |
| `Entity`        | `(100, 31)` int16              | all 31 `EntityState` columns                                             |
| `Inventory`     | `(12, 16)` int16               | only with Item system                                                    |
| `Market`        | `(384, 16)` int16              | only with Exchange system                                                |
| `Communication` | `(32, 4)` int16                | disabled in this project                                                 |
| `ActionTargets` | nested `Box(0,1,(n,),int8)`    | dict of masks, only with `PROVIDE_ACTION_TARGETS`                        |

Reward wrappers mutate `ActionTargets` in place to forbid actions. All-zero
entries mean the action is disallowed.

### 3.4 Action space

`gym.spaces.Dict` keyed by action class name. With this project's systems:

| Action     | Fields                    | Size                     |
| ---------- | ------------------------- | ------------------------ |
| `Move`     | `Direction`               | 5 (N, S, E, W, Stay)     |
| `Attack`   | `Style`, `Target`         | 3, `PLAYER_N_OBS + noop` |
| `Use`      | `InventoryItem`           | `INVENTORY_N_OBS + noop` |
| `Give`     | `InventoryItem`, `Target` | same                     |
| `Destroy`  | `InventoryItem`           | same                     |
| `Sell`     | `InventoryItem`, `Price`  | same, 99                 |
| `Buy`      | `MarketItem`              | 384 + noop               |
| `GiveGold` | `Price`, `Target`         | 99, 100 + noop           |

`noop = 1 if PROVIDE_NOOP_ACTION_TARGET else 0`; the no-op index is the last
one. Policies emit 12 logits in this fixed order (from `ModuleDict` insertion):
attack_style, attack_target, market_buy, inventory_destroy,
inventory_give_item, inventory_give_player, gold_quantity, gold_target, move,
inventory_sell, inventory_price, inventory_use. Logits are masked with -1e9
where `ActionTargets` is zero. Execution priority in `Realm.step`: Use 10, Buy
20, Give/GiveGold 30, Destroy 40, Attack 50, Move 60, Sell 70.

### 3.5 Task system

`TaskSpec` (`nmmo/task/task_spec.py`):

```python
@dataclass
class TaskSpec:
	eval_fn: FunctionType
	eval_fn_kwargs: Dict
	task_cls: Type[Task] = Task
	task_kwargs: Dict = field(default_factory=dict)
	reward_to: str = "agent"  # "agent" | "team"
	sampling_weight: float = 1.0
	embedding: np.ndarray = None  # (TASK_EMBED_DIM,) float16
	predicate: Predicate = None
	tags: List[str] = field(default_factory=list)
```

`name` is `"{task_cls}_{eval_fn}({k}:{v}_...)_reward_to:{reward_to}"`. Either
`eval_fn` or `predicate` must be given, not both. A `"target"` kwarg must be one
of `left_team`, `left_team_leader`, `right_team`, `right_team_leader`,
`my_team_leader`, `all_foes`, `all_foe_leaders`.

```python
make_task_from_spec(assign_to, task_spec_list) -> List[Task]
check_task_spec(spec_list, debug=False) -> List[{"spec_name", "runnable"}]
```

`make_task_from_spec` deep-copies kwargs, injects `embedding`, `spec_name`,
`reward_to`, `tags`, and resolves every kwarg whose key starts with `target`
through `TeamHelper`. `reward_to="agent"` yields one task per agent; `"team"`
one task per team.

`Task` (`nmmo/task/task_api.py`):

```python
Task(
	eval_fn,
	assignee,
	reward_multiplier=1.0,
	embedding=None,
	spec_name=None,
	reward_to=None,
	tags=None,
)
```

- `compute_rewards(gs) -> (rewards, infos)`; each info has `task_spec`,
  `reward`, `progress`, `completed`.
- `_map_progress_to_reward` gives **delta** progress; once complete it returns 0. `OngoingTask` overrides this to give **absolute** progress every tick.
- `reward_signal_count`, `_max_progress`, `completed_tick` are recorded and
  surfaced by `BaseStatWrapper`.
- `progress_info` supplies the fields used by replay generation.

`Predicate` API: `make_predicate(fn)` turns `(gs, subject, ...)` into a class;
`Group` exposes `.entity`, `.item`, `.event`, `.obs`, health/gold/skill columns;
operators `&`, `|`, `~`, `+`, `-`, `*` combine predicates. All predicate values
are clamped to [0, 1], with 1 meaning complete.

Predicates used by this project (signature `(gs, subject, ...)`):

| Predicate                                                                                     | Semantics                                   |
| --------------------------------------------------------------------------------------------- | ------------------------------------------- |
| `norm(x)`                                                                                     | clamp to [0, 1]                             |
| `TickGE(num_tick)`                                                                            | `tick / (num_tick or HORIZON)`              |
| `StayAlive`                                                                                   | all subjects have health > 0                |
| `AllDead`                                                                                     | `1 - fraction alive`                        |
| `CanSeeTile(tile_type)`                                                                       | any subject sees material `tile_type.index` |
| `CanSeeAgent(target)` / `CanSeeGroup(target)`                                                 | target id(s) visible                        |
| `OccupyTile(row, col)`                                                                        | any subject at that tile                    |
| `DistanceTraveled(dist)`                                                                      | total distance / dist                       |
| `AttainSkill(skill, level, num_agent)`                                                        | mean skill level progress                   |
| `GainExperience(skill, experience, num_agent)`                                                | mean skill XP progress                      |
| `CountEvent(event, N)`                                                                        | count of `subject.event.<EVENT>` / N        |
| `ScoreHit(combat_style, N)`                                                                   | hits with that style / N                    |
| `DefeatEntity(agent_type, level, num_agent)`                                                  | kills of players/npcs at level              |
| `HoardGold(amount)` / `EarnGold(amount)` / `SpendGold(amount)` / `MakeProfit(amount)`         | gold progress                               |
| `InventorySpaceGE(space)`                                                                     | every inventory has >= space free           |
| `OwnItem(item, level, quantity)` / `EquipItem(item, level, num_agent)`                        | item ownership/equipping                    |
| `FullyArmed(combat_style, level, num_agent)`                                                  | hat/top/bottom + weapon/ammo                |
| `ConsumeItem` / `HarvestItem` / `FireAmmo` / `ListItem` / `BuyItem(item, level, quantity)`    | event counts                                |
| `ProgressTowardCenter` / `SeizeTile(row, col, num_ticks)` / `SeizeCenter` / `SeizeQuadCenter` | position goals                              |
| `AllMembersWithinRange(dist)` / `ProtectLeader(protect, destroy)`                             | group goals                                 |
| `CheckAgentStatus(target, status)`                                                            | fraction of targets alive/dead              |

`GameState` is frozen and snapshots entity/item/event tables plus indices;
`GameStateGenerator(realm, config).generate(realm, obs)` builds it. Predicates
are memoized per game state under `gs.cache_result[self.name]`.

**Embedding flow (critical here):**

```
TaskSpec.eval_fn source + kwargs
  -> TaskEncoder._construct_prompt
  -> DeepSeek-Coder hidden-state mean -> float16 (2048,)
  -> spec.embedding
  -> dill pickle curriculum
  -> AgentTraining._define_tasks samples specs by sampling_weight
  -> make_task_from_spec injects embedding into Task
  -> Env.reset writes task.embedding into obs[a]["Task"]
```

`TASK_EMBED_DIM` must match the pickle. The 1.3B DeepSeek checkpoint gives 2048,
matching the default `Linear(2048, 256)` task encoder.

### 3.6 Entity, material, item and skill IDs

`EntityState` has 31 columns in this order: `id, npc_type, row, col, damage,
time_alive, freeze, item_level, attacker_id, latest_combat_tick, message, gold,
health, food, water, melee_level, melee_exp, range_level, range_exp, mage_level,
mage_exp, fishing_level, fishing_exp, herbalism_level, herbalism_exp,
prospecting_level, prospecting_exp, carving_level, carving_exp, alchemy_level,
alchemy_exp`. `EntityState.State.attr_name_to_col` maps names to columns;
policies use it (e.g. `["id"]`). `npc_type`: 1 passive, 2 neutral, 3 aggressive,
−1 immortal/scout. `realm.players[a].resources.health_restore`,
`.history.damage_inflicted`, `.gold.val`, `.skills` are read by reward wrappers.

Material indices (`nmmo.lib.material`): `Void=0, Water=1, Grass=2, Scrub=3,
Foilage=4` (spelling), `Stone=5, Slag=6, Ore=7, Stump=8, Tree=9, Fragment=10,
Crystal=11, Weeds=12, Herb=13, Ocean=14, Fish=15`. `material.Harvestable` is
`{Water, Foilage, Ore, Tree, Crystal, Herb, Fish}`. Tools: Ore→Pickaxe,
Tree→Axe, Crystal→Chisel, Herb→Gloves, Fish→Rod.

Item type IDs (`nmmo.systems.item`): Hat 2, Top 3, Bottom 4, Spear 5, Bow 6,
Wand 7, Rod 8, Gloves 9, Pickaxe 10, Axe 11, Chisel 12, Whetstone 13, Arrow 14,
Runes 15, Ration 16, Potion 17. Groups: `ARMOR` 2-4, `WEAPON` 5-7,
`TOOL` 8-12, `AMMUNITION` 13-15, `CONSUMABLE` 16-17, `ALL_ITEM` their sum.

Skill IDs (`nmmo.systems.skill`): Melee 1, Range 2, Mage 3, Fishing 4,
Herbalism 5, Prospecting 6, Carving 7, Alchemy 8. `COMBAT_SKILL` = 1-3,
`HARVEST_SKILL` = 4-8. Weakness cycle: Melee←Mage←Range←Melee.

`ItemState` (16 columns): `id, type_id, owner_id, level, capacity, quantity,
melee_attack, range_attack, mage_attack, melee_defense, range_defense,
mage_defense, health_restore, resource_restore, equipped, listed_price`.

### 3.7 Events, infos and replay

`EventCode`: `EAT_FOOD=1, DRINK_WATER=2, GO_FARTHEST=3, SEIZE_TILE=4,
SCORE_HIT=11, PLAYER_KILL=12, FIRE_AMMO=13, CONSUME_ITEM=21, GIVE_ITEM=22,
DESTROY_ITEM=23, HARVEST_ITEM=24, EQUIP_ITEM=25, LOOT_ITEM=26, GIVE_GOLD=31,
LIST_ITEM=32, EARN_GOLD=33, BUY_ITEM=34, LOOT_GOLD=35, LEVEL_UP=41,
AGENT_CULLED=91`.

`EventLogger.get_data(event_code=None, agents=None, tick=None)` returns an
ndarray (`tick=-1` means last tick). `EventLogger.get_stat()` returns
`agent_id -> event_key -> value`; event keys are `(code,)` or `(code, type)`.
`GO_FARTHEST`, `LEVEL_UP` and `EQUIP_ITEM` store maxima, `AGENT_CULLED` stores
the death tick, others count occurrences. Predicates read synonyms like
`subject.event.EAT_FOOD`, `.SCORE_HIT.damage`, `.HARVEST_ITEM.number`.

From `Env._compute_rewards`, `info[a]["task"]` maps task name to
`{task_spec, reward, progress, completed}`. `BaseStatWrapper` then pops
`"task"` and, at episode end, writes `length`, `return`, stats
`cod/{attacked,starved,dehydrated}`, `stats/task/completed`,
`stats/task/pcnt_2_reward_signal`, `stats/task/pcnt_0p2_max_progress`,
`curriculum = {spec_name: (max_progress, reward_signal_count)}`, achievement
stats and event stats. Eval mode replaces `return` with `max_progress`.

`FileReplayHelper`:

```python
FileReplayHelper(realm=None)
realm.record_replay(helper)  # registers it; reset()/update() are called by Realm
helper.save(filename_prefix, compress=False)
FileReplayHelper.load(replay_file)
```

`save` writes `<prefix>.replay.lzma` (lzma when `compress=True`) with `map` and
`packets`, plus `<prefix>.metadata.pkl` via dill with keys `config`, `task`
(`agent_id -> task name`), `tick`, `event_log`, `event_attr_col`, `event_stats`.

### 3.8 Maps

`Env.__init__` calls `MAP_GENERATOR(config).generate_all_maps(seed)`, writing
under `os.path.join(PATH_CWD, PATH_MAPS)` for ids 1..`MAP_N`:

- `map{n}/map.npy` — int array `(MAP_SIZE, MAP_SIZE)`, material indices 0-15.
- `map{n}/fractal.npy` — float16 noise, used on reset when `MAP_RESET_FROM_FRACTAL`.
- optional PNG previews.

Generation is skipped when `MAP_FORCE_GENERATION=False` and all maps exist.
`TERRAIN_FLIP_SEED=True` negates the per-map seed for held-out maps. The
project's `PATH_MAPS` already includes the size subdirectory. Center tile is
`(MAP_SIZE//2, MAP_SIZE//2)`; `MAP_BORDER=(MAP_SIZE-MAP_CENTER)//2=16` for the
training config.

### 3.9 Game API and seeding

`Game.__init__(env, sampling_weight=None)` holds `config`, `realm`, `tasks`,
`assign_dead_reward=True`. `reset(np_random, map_dict, tasks=None)` sets config,
resets realm, defines tasks. `DefaultGame._define_tasks` gives a plain TickGE
per agent. `AgentTraining` (selected by `GAME_PACKS`) dill-loads
`CURRICULUM_FILE_PATH` on every reset, filters `reward_to == "agent"`, samples
`PLAYER_N` specs by `sampling_weight`, and calls `make_task_from_spec`.

`nmmo.lib.seeding.np_random(seed) -> (rng, np_seed)` uses PCG64; seeds must be
non-negative ints.

---

## 4. PufferLib API

### 4.1 PufferLib 0.7.3

| Symbol                                                                   | Use here                                                                                                   |
| ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| `pufferlib.namespace(**kwargs)`                                          | Dict accessed with attributes; `train.py` builds one per config section.                                   |
| `pufferlib.emulation.PettingZooPufferEnv(env=...)`                       | Final wrapper in `make_env_creator`; exposes `unpack_batched_obs`, spaces, `agents`.                       |
| `pufferlib.vectorization.Serial` / `Multiprocessing`                     | `env_creator, env_args, env_kwargs, num_envs, envs_per_worker, envs_per_batch, env_pool, mask_agents`.     |
| `pufferlib.frameworks.cleanrl.Policy(policy)`                            | Non-recurrent wrapper; returns 4 values.                                                                   |
| `pufferlib.frameworks.cleanrl.RecurrentPolicy(policy)`                   | LSTM wrapper; `get_action_and_value(x, state, action)` → `(action, logprob, entropy, value, state)`.       |
| `pufferlib.models.Policy`                                                | Base for project policies; implement `encode_observations(flat_obs)` and `decode_actions(hidden, lookup)`. |
| `pufferlib.models.RecurrentWrapper(input_size, hidden_size, num_layers)` | Base for project `Recurrent` classes.                                                                      |
| `pufferlib.policy_pool.PolicyPool`                                       | Multi-policy sampling in eval/replay.                                                                      |
| `pp.get_policy_names(path)`                                              | List checkpoint stems in a policy directory.                                                               |
| `pp.create_kernel(agents, num_policies, shuffle_with_seed=seed)`         | Policy-to-agent assignment kernel.                                                                         |
| `pp.AllPolicySelector(seed)`                                             | Selects all policies.                                                                                      |

`clean_pufferl.create(...)` returns a namespace with `config, pool, agent,
uncompiled_agent, optimizer, policy_pool, exp_name, wandb, next_lstm_state,
obs/actions/... tensors, device, update, global_step`. Key functions:

```python
create(config=None, agent_creator=None, agent_kwargs=None,
       env_creator=None, env_creator_kwargs=None,
       vectorization=Serial, eval_mode=False, eval_model_path=None,
       policy_selector=None, exp_name=None, track=False) -> data
evaluate(data) -> (stats, infos)
train(data)   # advances data.update, saves checkpoints
done_training(data) -> bool
close(data)
save_checkpoint(data)
seed_everything(seed, torch_deterministic)
unroll_nested_dict(d)  # one-level flatten with "/"
```

`evaluate` returns `stats` as the mean of `infos["learner"]` keys excluding
`SKIP_LOG_KEYS = ["curriculum/Task_", "env_id"]`, and `infos` flattened as
`infos[policy_name][key] -> list`. LSTM state is indexed by `env_id`, so
`env_pool` must be False when using recurrence or multiple policies.

Checkpoints are `torch.save(uncompiled_agent, "<data_dir>/<exp>/model_<update:06d>.pt")`;
trainer state is `trainer_state.pt` written atomically via `.tmp` + rename.

The Syllabus integration that used to be described here was removed on
2026-11-29; `docs/SYLLABUS.md` preserves how it worked and how to adapt the
same curriculum mechanism to fine-tuning decision models.

---

## 5. Project modules in detail

### 5.1 `train.py` (entry point)

Import-time GPU gate at L20-24. Constants `DEBUG=False`,
`BASELINE_CURRICULUM="curriculum_generation/curriculum_with_embedding.pkl"`.

| Symbol                                          | Behavior                                                                                                                                                                                              |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `load_from_config(agent, debug=False)` L31      | Opens `config.yaml` from CWD, returns `pufferlib.namespace(**merge_config(...))`.                                                                                                                     |
| `get_init_args(fn)` L37                         | Constructor defaults except `self, env, policy, agent_id, is_multiagent, *args, **kwargs`.                                                                                                            |
| `setup_agent(module_name)` L56                  | Imports `agent_zoo.<name>`, finds `Recurrent`, defines `agent_creator(env, args)` → Policy → optional Recurrent → cleanrl wrapper → `.to(device)`. Returns `(module, creator, init_args)`.            |
| `combine_config_args(parser, args, config)` L84 | Generates `--<section>.<key>` flags from YAML values; `True` → `--<section>.no_<key>` with `store_false`, `False` → `store_true`, others use `type(type(value))`. Strictly re-parses argv at the end. |
| `update_args(args, mode=None)` L110             | Sets `track`, `env.curriculum_file_path`, resolves vectorization, adjusts eval/replay settings.                                                                                                       |

CLI: `-m/--mode` (train/sweep/replay), `-a/--agent`, `-n/--exp-name`,
`-p/--eval-model-path`, `-c/--curriculum`, `-t/--task-to-assign`,
`--vectorization` (serial/multiprocessing/ray), `--no-recurrence`, `--no-track`,
`--debug`, plus generated config flags. Main sequence L157-249: parse → load
config → setup agent → merge constructor defaults → generate CLI flags →
`update_args` → env creation → exp name → dispatch to
`train` / `sweep` / `generate_replay`.

### 5.2 `evaluate.py` (entry point)

Constants: `NUM_AGENTS=128`, `EVAL_TASK_FILE="neurips23_evaluation/heldout_task_with_embedding.pkl"`,
`NUM_PVE_EVAL_EPISODE=32`, `NUM_PVP_EVAL_EPISODE=200` (capped by a memory leak).

`EvalConfig` (L32-76) is a bare `nmmo` config with the settings in §3.1.
`make_env_creator(task_file, mode)` builds `nmmo.Env(EvalConfig)` →
`default_learner.RewardWrapper(eval_mode=True, early_stop_agent_num=0)` →
`PettingZooPufferEnv`. `make_agent_creator()` assumes all policies are
recurrent. `EvalRunner.setup_evaluator(mode, task_file, seed)` creates a
`PolicyPool` kernel and calls `clean_pufferl.create(eval_mode=True, ...)`.
`perform_eval` loops `clean_pufferl.evaluate(data)` until the episode count is
met, accumulating `length` and `curriculum/<spec_name>` (max progress). It
hacks `policy_pool.mask[:] = 1` and resets `sort_keys = []` as a memory-leak
workaround. `run` writes `<prefix>_<seed>.json`. CLI: positional
`policy_store_dir`, positional `mode` {pve,pvp}, `-t`, `-s`, `-n`, `-r`,
`--save-file-prefix`, `--debug`. PvE requires exactly one policy.

### 5.3 `train_helper.py`

Import-time `CUBLAS_WORKSPACE_CONFIG=":4096:8"`.

| Function                                                                                             | Behavior                                                                                                                                                                                                                                                                                                                                                        |
| ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `init_wandb(args, resume=True)` L20                                                                  | Asserts project/entity; logs all config sections.                                                                                                                                                                                                                                                                                                               |
| `train(args, env_creator, agent_creator)` L48                                                        | `clean_pufferl.create` then loop `evaluate`, `train` until done.                                                                                                                                                                                                                                                                                                |
| `sweep(args, env_creator, agent_creator)` L71                                                        | WandB sweep, 20 agents.                                                                                                                                                                                                                                                                                                                                         |
| `generate_replay(args, env_creator, agent_creator, stop_when_all_complete_task=True, seed=None)` L91 | Forces 1 env, eval mode; loads `args.curriculum` with dill, applies a task via `make_task_from_spec`, `nmmo_env.tasks = tasks`, `_map_task_to_agent()`, then `obs[agent_id].gym_obs.reset(embedding)`; runs the policy with `torch.no_grad()` and saves `<save_dir>/replay_seed_<seed>_...`. The `stop_when_all_complete_task` argument is accepted but unused. |

### 5.4 `reinforcement_learning/environment.py`

`Config` mixins and fields are in §3.1. `make_env_creator(reward_wrapper_cls)`
wraps in this order: `nmmo.Env` → reward wrapper → `PettingZooPufferEnv`.

### 5.5 `reinforcement_learning/stat_wrapper.py`

`BaseStatWrapper(env, eval_mode=False, early_stop_agent_num=0,
stat_prefix=None, use_custom_reward=True)`.

Override hooks: `seed(seed)`, `observation(agent_id, agent_obs)`,
`action(agent_id, agent_atn)`, `reward_terminated_truncated_info(agent_id,
reward, terminated, truncated, info)`. `step` applies `action`, calls env.step,
sets `env_done` when `len(env.agents) <= early_stop_agent_num`, processes stats,
then either calls the custom reward hook or uses raw env reward. With
`use_custom_reward=False`, `reward = 0 if terminated else env_reward`, so the
death penalty is removed. Episode-end info keys are listed in §3.7.

Event helpers: `INFO_KEY_TO_EVENT_CODE`, `KEY_EVENT`, `ITEM_TYPE`,
`process_event_log(realm, agent_list) -> (achieved, performed, event_cnt)`,
`count_unique_events(tick_log, experienced, every_event_to_count)`.

### 5.6 `reinforcement_learning/clean_pufferl.py`

Copied from PufferLib 0.7. **Do not reformat or modernize.** Public API in §4.1.
torch >= 2.6 checkpoint loading relies on the `torch_compat.py` shim
(`weights_only=False`); checkpoint loads fail without it.

### 5.7 `curriculum_generation/`

`TaskEncoder(checkpoint, context, batch_size=2, tmp_file_path="tmp_task_encoder.pkl")`:
loads a HF CausalLM, embeds prompts from `eval_fn` source and kwargs, mean of
last hidden state cast to float16, `get_task_embedding(specs, save_to_file=...)`
assigns `spec.embedding` and atomically writes dill. `_get_task_deps_src` uses
AST to find called functions in the context module. Prompt format is in
`get_task_embedding` context L114-133. `__main__` uses
`deepseek-ai/deepseek-coder-1.3b-instruct`, batch size 6.

`LearnableTaskSampler(task_spec, average_window=50)`: `update(infos,
prefix="curriculum/")` tracks completion (progress >= 1) and reward count
(>= 2); `get_learnable_tasks(num_tasks, max_completed=0.8, min_completed=0.05,
min_rcnt_rate=0.1)` filters; `sample_tasks(num_tasks, random_ratio=0.5,
reset_sampling_weight=True)` mixes learnable and random. **Not wired into
training**; a standalone utility.

`manual_curriculum.py` builds `curriculum: list[TaskSpec]` at import (1298
specs) using the predicates in §3.5 and module constants `EVENT_NUMBER_GOAL`,
`STAY_ALIVE_GOAL`, `LEVEL_GOAL`, `TOOL_FOR_SKILL`. `check_task_spec` validates
all specs.

### 5.8 `agent_zoo/`

Every package exports `Policy`, `Recurrent`, `RewardWrapper`. Policies subclass
`pufferlib.models.Policy` with `encode_observations` and `decode_actions`;
`Recurrent` subclasses `pufferlib.models.RecurrentWrapper`; reward wrappers
subclass `BaseStatWrapper`.

| Agent                 | Observation concat                               | LSTM layers | Notable behavior                                                 |
| --------------------- | ------------------------------------------------ | ----------- | ---------------------------------------------------------------- |
| `neurips23_start_kit` | 6×256 (tile, self, players, items, market, task) | 1           | Hardcoded `.cuda()` in `PlayerEncoder`; tracks sell price in obs |

All decoders emit the 12 heads in §3.4 with -1e9 masking. `task_size=2048`
default. Reward wrappers read entity/resources/event state and adjust logits or
rewards.

### 5.9 `neurips23_evaluation/` and `analysis/`

`heldout_evaluation_task.py` (63 specs) and `sample_evaluation_task.py` (24)
build curricula offline and overwrite their pickles when run as scripts.
`export_embeddings.py` writes `task_embeddings.tsv` (vectors, no header, 6
decimals) and `task_metadata.tsv` (with header) to CWD.

`analysis/proc_eval_result.py`: `get_task_weight`, `get_summary_dict`,
`summarize_single_eval`, `process_eval_files`. Reads `eval_<mode>_<seed>.json`,
writes `score_summary.tsv`, `score_task_summary.tsv`,
`score_category_summary.tsv`, and multi-seed `score_by_seed.tsv`,
`score_by_task_seed.tsv`. Weighting uses substring matches over
`WEIGHT_DICT`, so insertion order matters.

### 5.10 Helpers

- `config_utils.merge_config(config, agent, debug=False)` — pure; precedence
  defaults < agent < debug; missing agent raises `KeyError`.
- `torch_compat.py` — on import, `torch.load = partial(torch.load, weights_only=False)`.
- `sitecustomize.py` — installs `rich.traceback` on interpreter startup.

### 5.11 `jev_agents/` (Jev survivors)

Jev-controlled survivors that play the role of the survivors in the Jevler2 survival
game. `scripts/play_jev_agents.py` runs a game; `config/jev_agents.json` holds the
settings and `config/personalities.json` the Jevler2 presets (copied verbatim).

| Module | Role | Imports nmmo |
| --- | --- | --- |
| `rules.py` | Material, item, reach and food constants of nmmo 2.1.2 | no |
| `view.py` | `Body`, `Being`, `Thing`, `Offer`, `View`: what one survivor knows at one tick | no |
| `survivor.py` | Options in Jevler2's `{id, type, target, desc, dist}` shape, the per-tick executor, events | no |
| `brain.py` | Triggers (idle, interval, attacked, hungry), validation at apply time, reflection, fit, logging | no |
| `board.py` | Context building from `prompts/`, help requests, true danger, scheduling, budget, batching | no |
| `providers.py` | `SystemOneProvider` (over `llm_harness.systemone`), `BuiltinProvider`, `RandomProvider` | no |
| `fake.py` | `FakeTransport`: an offline System One for dry runs and tests | no |
| `world.py` | The env (team spawn via `TeamLoader`, the goal as one team task), views, damage previews | **yes** |
| `live.py` | The live viewer's server and game runner (`viewer/live.html`; `launcher/` holds the Windows C launcher and the Linux/macOS shell launcher, built by `scripts/build_launcher.py`) | when a game starts |

Every action reaching `env.step` is a menu id from `llm_harness.actions.options_from_masks`,
so it is legal by construction. A chosen option that is no longer offered when the answer
arrives is logged with `valid: false` and `"chosen action no longer valid"`; errors stay in
the log too. The decision JSONL keeps Jevler2's field names (`fit_score`, `fit_of`,
`true_danger`, `usage`, `latency_ms`, `trigger`, `batch`, `budget_fallback`).

---

## 6. End-to-end flows

**Training setup (train.py main):**

1. Parse base CLI flags; load `config.yaml` and merge for `-a` agent.
2. `setup_agent` discovers Policy/Recurrent/RewardWrapper signatures; merge
   defaults into config.
3. Generate one CLI flag per config key; re-parse argv strictly.
4. `update_args`: tracking, vectorization class, eval/replay adjustments.
5. Build env creator: `environment.make_env_creator` with the agent's reward
   wrapper; set curriculum file path.
6. `init_wandb` → exp name → dispatch to `train` / `sweep` / `generate_replay`.

**One training step:** `clean_pufferl.evaluate(data)` collects `batch_size+1`
transitions from `pool.recv()`, runs the policy (with LSTM state by `env_id`),
flattens infos; `clean_pufferl.train(data)` computes GAE and PPO losses and
saves checkpoints on interval.

**Replay generation:** load curriculum pickle → choose task → set
`nmmo_env.tasks` and `_map_task_to_agent()` → reset task embedding into obs →
run policy with `torch.no_grad()` → save `.replay.lzma` + `.metadata.pkl`.

**Curriculum embedding:** declare specs in `manual_curriculum.py` →
`check_task_spec` → `TaskEncoder.get_task_embedding(specs, save_to_file=...)` →
dill pickle → nmmo samples specs by `sampling_weight` on each reset.

**Evaluation:** `EvalRunner.run(mode, task_file, seed, ...)` →
`setup_evaluator` → `clean_pufferl.create(eval_mode=True)` → loop `evaluate` →
`<prefix>_<seed>.json` → `python analysis/proc_eval_result.py <policy_dir>`.

---

## 7. Data formats

| Data             | Path                                                                                                    | Format                                                                                              |
| ---------------- | ------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Config           | `config.yaml`                                                                                           | Sections `wandb, debug, train, env, policy, recurrent, sweep, reward_wrapper` + per-agent overrides |
| Train curriculum | `curriculum_generation/curriculum_with_embedding.pkl`                                                   | dill `list[TaskSpec]`, 1298 specs, embeddings `(2048,) float16`                                     |
| Eval curricula   | `neurips23_evaluation/heldout_task_with_embedding.pkl` (63), `sample_eval_task_with_embedding.pkl` (24) | dill `list[TaskSpec]`                                                                               |
| Checkpoints      | `policies/*.pt`, `runs/<exp>/model_<update:06d>.pt`                                                     | `torch.save(RecurrentPolicy)`                                                                       |
| Trainer state    | `runs/<exp>/trainer_state.pt`                                                                           | `optimizer_state_dict, global_step, agent_step, update, model_name[, exp_name]`                     |
| Eval results     | `policies/eval_<mode>_<seed>.json`                                                                      | `{policy: {"length": [...], "curriculum/<name>": [float, ...]}}`                                    |
| Score tables     | `policies/score_*.tsv`                                                                                  | tab-separated polars output                                                                         |
| Replay           | `policies/replay_seed_<seed>_*.replay.lzma` + `.metadata.pkl`                                           | nmmo packets + dill metadata                                                                        |
| Maps             | `maps/{train,pvp_eval,pve_eval}/.../mapN/{map.npy,fractal.npy}`                                         | map `(160,160)` int material indices; fractal float16 noise                                         |
| Exports          | `task_embeddings.tsv`, `task_metadata.tsv`                                                              | TSV in CWD                                                                                          |

Note: `train.py` defaults to
`curriculum_generation/curriculum_with_embedding.pkl`; nmmo loads the
path in `CURRICULUM_FILE_PATH`.

---

## 8. Recipes

**Add a policy:** create `agent_zoo/<name>/` with `__init__.py` exporting
`Policy`, `Recurrent`, `RewardWrapper`; implement `encode_observations` and
`decode_actions` returning 12 heads; add an override section in `config.yaml`;
test with `python train.py -a <name> --debug --no-track`.

**Add a curriculum task:** add a `TaskSpec` to `curriculum_generation/
manual_curriculum.py` using a predicate from §3.5; call `check_task_spec`;
regenerate the pickle with `TaskEncoder`; keep embedding width at 2048.

**Add a reward signal:** subclass `BaseStatWrapper` in your agent's
`reward_wrapper.py`, override `reward_terminated_truncated_info`, add weights
in `config.yaml`, read state from `realm.players[a]`.

**Add an env config field:** add a key to `config.yaml` under `env`, map it in
`reinforcement_learning/environment.py::Config.__init__` with `self.set(...)`,
and update this document's config table.

**Add an eval metric:** add a field to `EvalRunner.perform_eval` JSON rows and
a summarizer in `analysis/proc_eval_result.py`; update the TSV column list.

**Add a CLI flag:** real flags go in `train.py` or `evaluate.py`; config keys
automatically become `--<section>.<key>` flags. Beware that `None` and list
defaults produce unusable `type=NoneType` / `type=list` flags.

---

## 9. Gotchas

1. `train.py` exits at import without CUDA; `evaluate.py`
   inherits it. Pure tests must not import them.
2. `torch_compat.py` monkeypatches `torch.load` process-wide and is the single
   mechanism that makes checkpoint loads work on torch >= 2.6 (verified: an
   `add_safe_globals` allowlist alone cannot unpickle our checkpoints).
3. `train_helper.py` sets `CUBLAS_WORKSPACE_CONFIG` at import;
   `sitecustomize.py` installs rich tracebacks on every interpreter start.
4. `takeru` and `yaofeng` agent modules were removed; their checkpoints in
   `policies/` still evaluate via the `neurips23_start_kit` architecture.
5. Curriculum lists are populated at import time in several modules.
6. `PLAYER_DEATH_FOG` is inert; nmmo uses `DEATH_FOG_ONSET`.
7. `MAP_SIZE` is 160 while `MAP_CENTER` is 128; `MAP_BORDER` is 16.
8. `TASK_EMBED_DIM` must match the pickle; the 4096-d tutorial pickle breaks the
   default 2048-d task encoder.
9. Policies emit 12 logits in a fixed order with -1e9 masking; baseline uses
   a 6×256 obs concat.
10. `env_pool=True` (default) may break determinism; eval/replay force it off
    because LSTM state is indexed by `env_id`.
11. `stat_wrapper.BaseStatWrapper` with `use_custom_reward=False` zeroes the
    reward on episode end (the death penalty is removed); episode-end rewards
    then come only from the curriculum task progress.
12. `generate_replay(stop_when_all_complete_task=...)` is a no-op parameter.
13. `combine_config_args` derives CLI types from YAML defaults; `None` and
    list defaults make those flags unusable. `train.py -m` choices omit
    `evaluate` although the code handles it.
14. Stale/dead code: `manual_curriculum.py` comment says 1609 specs but there
    are 1298.
15. `clean_pufferl.py` is copied upstream; never reformat or modernize it.
16. Paths are CWD-relative; `config.yaml`, `EVAL_TASK_FILE`, `CURRICULUM_FILE`
    and shell scripts assume CWD = repo root.
17. `FileReplayHelper.save` writes both `.replay.lzma` and `.metadata.pkl`;
    analysis reads the dill metadata, not the replay.
18. Score weighting in `proc_eval_result.py` uses ordered substring matches;
    adding a broad key early can shadow later categories.
