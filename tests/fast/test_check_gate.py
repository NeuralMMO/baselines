"""Guard the gate itself. These would fail if CI regressed to `ruff format .`."""

from scripts.check import commands, venv_python


def test_fast_gate_checks_format_instead_of_rewriting():
	fast = [" ".join(cmd) for cmd in commands("fast", "origin/2.1")]
	assert "ruff format --check ." in fast
	assert not any(cmd.startswith("ruff format .") for cmd in fast)


def test_fast_gate_runs_tach_and_fast_tests():
	fast = [" ".join(cmd) for cmd in commands("fast", "origin/2.1")]
	assert "tach check" in fast
	assert any("pytest tests/fast" in cmd for cmd in fast)


def test_full_gate_reports_diff_coverage_advisorily():
	full = [" ".join(cmd) for cmd in commands("full", "origin/2.1")]
	assert "diff-cover coverage.xml --compare-branch origin/2.1" in full
	assert not any("--fail-under" in cmd for cmd in full)


def test_venv_python_is_absolute():
	from pathlib import Path

	assert Path(venv_python(Path.cwd())).is_absolute()
