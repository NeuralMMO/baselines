import pytest

from config_utils import DEFAULT_KEYS, merge_config


def test_merge_precedence_defaults_agent_debug():
	config = {
		"train": {"seed": 1, "lr": 0.1, "epochs": 2},
		"neurips23_start_kit": {"train": {"lr": 0.2}},
		"debug": {"train": {"seed": 99}},
	}
	merged = merge_config(config, "neurips23_start_kit", debug=True)

	assert merged["train"] == {"seed": 99, "lr": 0.2, "epochs": 2}
	assert set(merged) == set(DEFAULT_KEYS)


def test_debug_section_ignored_when_debug_is_false():
	config = {
		"train": {"seed": 1},
		"neurips23_start_kit": {"train": {"lr": 0.2}},
		"debug": {"train": {"seed": 99}},
	}
	assert merge_config(config, "neurips23_start_kit")["train"] == {"seed": 1, "lr": 0.2}


def test_missing_agent_raises_key_error():
	with pytest.raises(KeyError):
		merge_config({"train": {}}, "does_not_exist")


def test_missing_sections_become_empty_dicts():
	merged = merge_config({"neurips23_start_kit": {}}, "neurips23_start_kit")
	assert all(value == {} for value in merged.values())
