"""The README and the Windows menu must only name commands, options and files that exist."""

import re
import shlex
from pathlib import Path

import typer

from psx_predictor.api.app import create_app
from psx_predictor.cli.main import app

README = Path(__file__).parents[2] / "README.md"
MENU = README.parent / "psx_menu.bat"


def _commands() -> list[list[str]]:
    lines = re.findall(r"^\s*(?:uv run )?psx (.+)$", README.read_text(encoding="utf-8"), re.M)
    return [shlex.split(line, comments=True) for line in lines]


def _check_commands(commands: list[list[str]]) -> None:
    root = typer.main.get_command(app)
    for words in commands:
        command, rest = root, list(words)
        while rest and rest[0] in getattr(command, "commands", {}):
            command = command.commands[rest.pop(0)]  # type: ignore[attr-defined]
        known = {opt for param in command.params for opt in param.opts + param.secondary_opts}
        used = {word for word in rest if word.startswith("--")}
        assert used <= known, f"psx {' '.join(words)}: unknown {sorted(used - known)}"
        takes_words = any(param.param_type_name == "argument" for param in command.params)
        is_group = bool(getattr(command, "commands", {}))
        if is_group and not used:
            raise AssertionError(f"psx {' '.join(words)}: no such command")
        first_word = rest[0] if rest and not rest[0].startswith("--") else None
        assert first_word is None or takes_words, f"psx {' '.join(words)}: no such command"


def test_every_command_in_the_readme_exists() -> None:
    commands = _commands()
    assert len(commands) > 40
    _check_commands(commands)


def test_the_windows_menu_runs_commands_that_exist() -> None:
    raw = MENU.read_bytes()
    assert raw.count(b"\n") == raw.count(b"\r\n"), "a .bat file needs Windows line endings"
    text = raw.decode("ascii").replace("\r\n", "\n")

    commands = re.findall(r'set "?args=([^"%\n]+)', text)
    commands += re.findall(r"uv run psx (\w+) >", text)
    assert len(commands) > 10 and "dashboard" in commands
    _check_commands([shlex.split(line) for line in commands if line != "--help"])

    shown = set(re.findall(r"^echo {4,5}(\d+)   ", text, re.M))
    handled = set(re.findall(r'^if "%choice%"=="(\d+)"', text, re.M))
    assert shown == handled
    labels = set(re.findall(r"^:(\w+)", text, re.M))
    assert set(re.findall(r"(?:goto |call :)(\w+)", text)) <= labels


def test_every_api_address_in_the_readme_exists() -> None:
    named = re.findall(r"^\| `GET` \| `([^`]+)`", README.read_text(encoding="utf-8"), re.M)
    assert set(named) == set(create_app().openapi()["paths"]) - {"/"}


def test_linked_and_listed_files_exist() -> None:
    text = README.read_text(encoding="utf-8")
    root = README.parent
    for target in re.findall(r"\]\((?!https?:|#|http)([^)]+)\)", text):
        assert (root / target).exists(), target
    layout = text.split("├── src/psx_predictor/", 1)[1].split("└── tests/", 1)[0]
    listed = set(re.findall(r"^│   [├└]── (\w+)/", layout, re.M))
    packages = {p.parent.name for p in (root / "src/psx_predictor").glob("*/__init__.py")}
    assert listed == packages
