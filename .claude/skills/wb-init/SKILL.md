---
name: wb-init
description: Reset whiteboard.md to the empty board — rules and section titles only, every lock, state, blocked and log entry removed. Also creates the board on a fresh clone.
disable-model-invocation: true
allowed-tools: Bash(${CLAUDE_PROJECT_DIR}/.claude/scripts/wb-init.py *)
argument-hint: "[--force]"
---

!`"${CLAUDE_PROJECT_DIR}/.claude/scripts/wb-init.py" --session "${CLAUDE_SESSION_ID}" $ARGUMENTS`

The reset above has already run — do not run it again, and do not re-add any entry you
remember from the previous board.

Report its outcome in one line. If it printed REFUSED, say which session still holds a lock
and that `/wb-init --force` overrides; do not force it yourself.
