"""Pure helpers for reading config.yaml.

Kept free of torch, pufferlib and nmmo imports so the merge rules can be unit
tested without a GPU. ``train.py`` wraps the result in ``pufferlib.namespace``.
"""

DEFAULT_KEYS = (
	"env",
	"train",
	"policy",
	"recurrent",
	"sweep_metadata",
	"sweep_metric",
	"sweep",
	"wandb",
	"reward_wrapper",
)


def merge_config(config, agent, debug=False):
	"""Merge defaults, agent overrides and debug overrides for one agent.

	Precedence is defaults < agent < debug. Missing sections are treated as
	empty dicts. ``config[agent]`` is required and raises KeyError if absent,
	matching the original behaviour in ``train.py``.
	"""
	defaults = {key: config.get(key) or {} for key in DEFAULT_KEYS}
	debug_config = (config.get("debug") or {}) if debug else {}
	agent_config = config[agent]

	return {
		key: {
			**defaults[key],
			**(agent_config.get(key) or {}),
			**(debug_config.get(key) or {}),
		}
		for key in DEFAULT_KEYS
	}
