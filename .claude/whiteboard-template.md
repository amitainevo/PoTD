# WHITEBOARD — cross-session agent sync. Gitignored, ephemeral. Truth = `docs/PROGRESS.md`.

RULES (obey, don't restate):
1. Read this file before your first edit. Re-read before each write (another session may have changed it).
2. Claim in LOCKS before editing any file; delete your row when done. Never edit a path another live lock covers — pick another scope or add a BLOCKED line.
3. One line per entry, <=120 chars, telegraphic. Point at code (`potd/x.py:42`, `tests/unit/test_x.py`), never re-explain it.
4. STATE = overwrite in place. LOG = append newest on top, keep <=15 lines, drop the tail.
5. Durable facts/results go to `docs/PROGRESS.md`; this file is a lock table + scratch, not a record.
6. ID = the 8-char session id printed by the SessionStart hook (never invent one). Time = `date -u +%Y-%m-%dT%H:%MZ`.
7. Enforced, not advisory: `.claude/hooks/wb-lock.py` blocks writes to a path another id holds.

## LOCKS
| id | paths | intent | since |
|---|---|---|---|
| — | — | — | — |

## STATE
- (none)

## BLOCKED
- (none)

## LOG
- (none)
