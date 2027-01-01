"""CrossLoop CLI."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from crossloop.vendor.check_puzzle import check

app = typer.Typer(
    name="crossloop",
    help="CrossLoop: a self-improving, news-driven crossword engine.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """CrossLoop: a self-improving, news-driven crossword engine."""


@app.command()
def validate(
    puzzle_file: Path = typer.Argument(  # noqa: B008
        ..., exists=True, readable=True, help="Path to a puzzle JSON file"
    ),
) -> None:
    """Validate a puzzle JSON file against check_puzzle.py's official format."""
    try:
        data = json.loads(puzzle_file.read_text(encoding="utf-8"))
        errors = check(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors = [f"bad format: {type(exc).__name__}: {exc}"]

    status = "FAIL" if errors else "PASS"
    typer.echo(f"{status} {puzzle_file}")
    for message in errors:
        typer.echo(f"  - {message}")

    if errors:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
