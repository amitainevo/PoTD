#!/usr/bin/env python3
"""Reset whiteboard.md to the empty board: rules and section titles, nothing else.

Invoked by the /wb-init slash command. Also creates the board from scratch, which a fresh
clone needs -- whiteboard.md is gitignored, so it never arrives with the repo.

The rules text lives in exactly one place, .claude/whiteboard-template.md, and this copies
it. Editing the rules means editing the template, otherwise the next reset reverts them.

Refuses while another session holds a lock, because wiping LOCKS would silently unlock files
someone else is editing. --force overrides, for a board left stale by a crashed session.
"""
import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
BOARD = ROOT / "whiteboard.md"
TEMPLATE = ROOT / ".claude" / "whiteboard-template.md"
LOCK_ROW = re.compile(r"^\|\s*([^|\s]+)\s*\|(.*?)\|(.*?)\|(.*?)\|\s*$")
SKIP_IDS = {"id", "-", "—", "--"}


def live_locks(text: str) -> list[tuple[str, str]]:
    """(id, intent) for every occupied row of the LOCKS table."""
    out, in_section = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            in_section = line.strip().upper().startswith("## LOCKS")
            continue
        if not in_section:
            continue
        m = LOCK_ROW.match(line.strip())
        if not m or set(m.group(1).strip("` ")) <= {"-", ":"}:
            continue
        holder = m.group(1).strip("` ").strip()
        if holder.lower() not in SKIP_IDS:
            out.append((holder, m.group(3).strip()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="", help="this session's id, to ignore its own lock")
    ap.add_argument("--force", action="store_true", help="reset even while others hold locks")
    args, _ = ap.parse_known_args()

    if not TEMPLATE.is_file():
        print(f"cannot reset: {TEMPLATE.relative_to(ROOT)} is missing", file=sys.stderr)
        return 1

    # An unexpanded ${CLAUDE_SESSION_ID} must not be mistaken for a real id: better to
    # recognise no lock as ours (and refuse) than to wipe someone else's by accident.
    me = "" if "$" in args.session else args.session[:8]
    existed = BOARD.is_file()
    if existed and not args.force:
        others = [(i, w) for i, w in live_locks(BOARD.read_text()) if i != me]
        if others:
            held = "; ".join(f"`{i}` ({w or 'no intent given'})" for i, w in others)
            print(f"REFUSED: {len(others)} lock(s) still held by another session: {held}\n"
                  f"Another session is mid-edit. Wiping LOCKS would unlock its files silently.\n"
                  f"Re-run with --force only if you know that session is dead.", file=sys.stderr)
            return 2

    BOARD.write_text(TEMPLATE.read_text())
    print(f"whiteboard.md {'reset to' if existed else 'created from'} the empty board "
          f"(rules + section titles, no entries).")
    print("Durable facts were never stored here: they live in docs/PROGRESS.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
