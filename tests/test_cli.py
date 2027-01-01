"""CLI smoke tests."""

from typer.testing import CliRunner

from crossloop.cli import app

runner = CliRunner()


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "validate" in result.output


def test_validate_sample_puzzle_passes():
    result = runner.invoke(app, ["validate", "assets/sample_puzzle.json"])
    assert result.exit_code == 0
    assert "PASS" in result.output


def test_validate_missing_file_fails():
    result = runner.invoke(app, ["validate", "assets/does_not_exist.json"])
    assert result.exit_code != 0
