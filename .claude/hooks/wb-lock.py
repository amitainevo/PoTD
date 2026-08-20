#!/usr/bin/env python3
"""PreToolUse hook: refuse a file mutation that another session holds a lock on.

Reads the LOCKS table of whiteboard.md fresh on every call, so it sees claims made
by other sessions after this one started -- which is the whole reason the board is
not simply imported into CLAUDE.md.

exit 2  -> the tool call is blocked and stderr goes back to Claude, which then picks
           another scope or waits, instead of clobbering another session's work.
exit 0  -> allowed. If someone else is active and this path is unclaimed, a nudge is
           attached as additionalContext; when nobody else is around, stay silent.
"""
import json
import pathlib
import re
import sys

LOCK_ROW = re.compile(r"^\|\s*([^|\s]+)\s*\|(.*?)\|(.*?)\|(.*?)\|\s*$")
SKIP_IDS = {"id", "-", "—", "--"}


def parse_locks(board: pathlib.Path) -> list[dict]:
    """Rows of the LOCKS section: | id | `path` `path` | intent | since |"""
    locks, in_section = [], False
    for line in board.read_text().splitlines():
        if line.startswith("## "):
            in_section = line.strip().upper().startswith("## LOCKS")
            continue
        if not in_section:
            continue
        m = LOCK_ROW.match(line.strip())
        if not m or set(m.group(1).strip("` ")) <= {"-", ":"}:
            continue
        holder = m.group(1).strip("` ").strip()
        if holder.lower() in SKIP_IDS:
            continue
        paths = [p.strip().strip("`").strip("/") for p in re.split(r"[\s,]+", m.group(2)) if p.strip("` ,")]
        locks.append({"id": holder, "paths": [p for p in paths if p], "intent": m.group(3).strip()})
    return locks


def covers(lock_path: str, target: str) -> bool:
    return target == lock_path or target.startswith(lock_path.rstrip("/") + "/")


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0

    raw = (payload.get("tool_input") or {}).get("file_path")
    if not raw:
        return 0

    root = pathlib.Path(payload.get("cwd") or ".").resolve()
    board = root / "whiteboard.md"
    if not board.is_file():
        return 0

    try:
        target = str(pathlib.Path(raw).resolve().relative_to(root))
    except ValueError:
        return 0  # outside the repo; not the board's business

    me = (payload.get("session_id") or "")[:8]
    try:
        locks = parse_locks(board)
    except Exception:
        return 0  # a malformed board must never wedge editing

    if target == "whiteboard.md":
        return 0  # everyone must be able to claim and release

    mine = [l for l in locks if l["id"] == me]
    for lock in locks:
        if lock["id"] == me:
            continue
        if any(covers(p, target) for p in lock["paths"]):
            print(f"whiteboard.md: `{target}` is locked by session `{lock['id']}` "
                  f"({lock['intent'] or 'no intent given'}). Do not edit it. Pick another scope, "
                  f"or add a line under BLOCKED and tell the user.", file=sys.stderr)
            return 2

    held = any(covers(p, target) for l in mine for p in l["paths"])
    if locks and not held:
        others = ", ".join(sorted({l["id"] for l in locks if l["id"] != me}))
        if others:
            print(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "additionalContext": (
                    f"whiteboard.md: session(s) {others} are active and `{target}` is in no lock of "
                    f"yours (id `{me}`). Add it to your LOCKS row."),
            }}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
