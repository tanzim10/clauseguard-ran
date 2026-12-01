"""Task 5.1: the CLI shares the scenario loader/registry with the API (``cli.run_scenario``)."""

from clauseguard.cli.run_scenario import main


def test_replay_run_completes(capsys):
    assert main(["rca_001"]) == 0
    assert '"execution_status": "complete"' in capsys.readouterr().out


def test_unknown_scenario_exits_nonzero(capsys):
    assert main(["not-a-real-incident"]) == 1
    assert "unknown scenario_id" in capsys.readouterr().err
