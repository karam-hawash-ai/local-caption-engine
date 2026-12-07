#!/usr/bin/env python3
"""Install the `local-captions` skill so Claude Code knows how to run this engine and review its output.

    <venv python> scripts/install_skill.py                      # ~/.claude/skills (or $CLAUDE_CONFIG_DIR/skills)
    <venv python> scripts/install_skill.py --scope project --project-dir <folder>
    <venv python> scripts/install_skill.py --uninstall

Run it WITH THE KIT'S VIRTUAL ENVIRONMENT PYTHON: that interpreter's path is written into the skill so
Claude always uses the right environment. An existing copy is moved to <skills>/../skills-backup/.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent
NAME = "local-captions"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["user", "project"], default="user")
    ap.add_argument("--project-dir")
    ap.add_argument("--target", help="skills folder (overrides --scope)")
    ap.add_argument("--uninstall", action="store_true")
    a = ap.parse_args()

    if a.target:
        skills = Path(a.target).expanduser().resolve()
    elif a.scope == "project":
        if not a.project_dir:
            print("ERROR: --scope project needs --project-dir <folder>")
            return 2
        skills = Path(a.project_dir).expanduser().resolve() / ".claude" / "skills"
    else:
        skills = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude").expanduser().resolve() / "skills"

    dest = skills / NAME
    if dest.exists():
        bak = skills.parent / "skills-backup" / f"{NAME}-{time.strftime('%Y%m%d-%H%M%S')}"
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(dest), str(bak))
        print(f"existing skill moved to {bak}")
    if a.uninstall:
        print("uninstalled")
        return 0

    if sys.prefix == sys.base_prefix:
        print("WARNING: this is not a virtual environment Python. Run the script with the kit's venv Python "
              "so the skill points at the environment that has faster-whisper installed.")
    dest.mkdir(parents=True)
    text = (KIT / "skills" / "captions" / "SKILL.md").read_text(encoding="utf-8")
    text = text.replace("{{ENGINE_DIR}}", KIT.as_posix()).replace("{{PYTHON}}", f'"{Path(sys.executable).as_posix()}"')
    with open(dest / "SKILL.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"installed {dest / 'SKILL.md'} (engine: {KIT}, python: {sys.executable})")
    print("Start a new Claude Code session to load it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
