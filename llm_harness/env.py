"""Build the nmmo environment the harness scripts share.

Together with ``adapter`` this is the only part of ``llm_harness`` that imports
nmmo. Keep it out of the fast test lane.

The config reuses the maps in ``maps/train/128`` and refuses to regenerate
them: ``MAP_FORCE_GENERATION = False`` means a missing map is an error, not a
five-minute fractal run that quietly overwrites cached terrain.
"""

from pathlib import Path

import nmmo
import nmmo.core.config as nc
from nmmo.render.replay_helper import FileReplayHelper
from nmmo.task import base_predicates as bp
from nmmo.task.task_spec import TaskSpec, make_task_from_spec

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TASK_TEXT = "Eat 3 food."
DEFAULT_TASK = TaskSpec(eval_fn=bp.CountEvent, eval_fn_kwargs={"event": "EAT_FOOD", "N": 3})


class HarnessConfig(
	nc.Medium,
	nc.Terrain,
	nc.Resource,
	nc.Combat,
	nc.NPC,
	nc.Progression,
	nc.Item,
	nc.Equipment,
	nc.Profession,
	nc.Exchange,
):
	"""Medium map, action targets on, maps cached rather than regenerated."""

	def __init__(
		self,
		agents: int,
		ticks: int,
		*,
		map_center: int = 128,
		map_size: int = 256,
		path_maps: str = "maps/train/128/",
	) -> None:
		super().__init__()
		self.set("PROVIDE_ACTION_TARGETS", True)
		self.set("PROVIDE_NOOP_ACTION_TARGET", True)
		self.set("PLAYER_N", agents)
		self.set("NPC_N", 2 * agents)
		self.set("HORIZON", ticks)
		self.set("PATH_CWD", str(REPO_ROOT))
		self.set("PATH_MAPS", path_maps)
		self.set("MAP_CENTER", map_center)
		self.set("MAP_N", map_size)
		self.set("MAP_FORCE_GENERATION", False)
		self.set("TASK_EMBED_DIM", 16)


def make_env(agents: int, ticks: int, *, seed: int = 1, **config_kwargs) -> nmmo.Env:
	"""A CPU environment sized for a harness run."""
	return nmmo.Env(HarnessConfig(agents, ticks, **config_kwargs), seed=seed)


def make_tasks(env, task: TaskSpec = DEFAULT_TASK):
	"""One task per agent, for the ``make_task_fn`` argument of ``reset``."""
	return make_task_from_spec(env.possible_agents, [task] * len(env.possible_agents))


def record_replay(env) -> FileReplayHelper:
	"""Start recording a replay of a reset environment.

	Neural MMO 2.1 has no live renderer: ``nmmo.render`` only ships a stub and
	the browser client is fed from files. The recorder is attached after
	``reset``, so the realm-side reset hook never fired; calling the helper's
	own ``reset()`` here snapshots the untouched tick-0 state as the opening
	frame instead.

	The packets accumulate in memory; one tick is a few kilobytes compressed, so
	a normal episode costs a few hundred kilobytes at most.
	"""
	helper = FileReplayHelper()
	env.realm.record_replay(helper)
	helper.reset()
	return helper


def save_replay(helper: FileReplayHelper, prefix: Path | str) -> Path:
	"""Write ``<prefix>.replay.lzma`` and return its path.

	Load the result at https://kywch.github.io/nmmo-client/ with "upload a
	json / lzma file". The ``.metadata.pkl`` beside it carries the task names
	and event log, which the client ignores and offline analysis reads.
	"""
	prefix = Path(prefix)
	prefix.parent.mkdir(parents=True, exist_ok=True)
	helper.save(str(prefix), compress=True)
	return prefix.with_name(prefix.name + ".replay.lzma")
