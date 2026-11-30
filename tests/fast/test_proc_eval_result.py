import pytest

pytest.importorskip("polars")

from analysis.proc_eval_result import get_summary_dict, summarize_single_eval


def test_get_summary_dict_counts_completion():
	result = get_summary_dict([0.0, 0.5, 1.0], "curriculum/TickGE")
	assert result["count"] == 3
	assert result["completed"] == pytest.approx(1 / 3)
	assert result["over30pcnt"] == pytest.approx(2 / 3)


def test_summarize_single_eval_computes_average_progress():
	data = {
		"curriculum/TickGE": [0.2, 0.4],
		"curriculum/PLAYER_KILL": [1.0, 0.8],
		"length": [1023, 512],
	}
	result = summarize_single_eval(data)
	assert result["avg_progress"] == pytest.approx(0.6)
	assert result["curriculum/TickGE"]["mean"] == pytest.approx(0.3)
