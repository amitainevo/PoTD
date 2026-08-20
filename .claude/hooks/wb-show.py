#!/usr/bin/env python3
"""SessionStart hook: put whiteboard.md in context and tell the session its lock id.

SessionStart is one of the few events whose stdout Claude Code adds to the context,
so the board is injected verbatim -- fresh off disk, not a snapshot in CLAUDE.md.
Silent no-op if the board is absent (it is gitignored; a fresh clone has none).
"""
import json
import pathlib
import sys


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        payload = {}

    root = pathlib.Path(payload.get("cwd") or ".")
    board = root / "whiteboard.md"
    if not board.is_file():
        return 0

    session = (payload.get("session_id") or "")[:8] or "unknown"
    print(f"Your whiteboard id for this session is `{session}`. "
          f"Claim it in the LOCKS table of whiteboard.md before you edit any file.\n")
    print(board.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
