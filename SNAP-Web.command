#!/bin/zsh -f
set -eu
cd -- "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
    print -u2 "ไม่พบ .venv/bin/python ในโฟลเดอร์โปรเจกต์ SNAP"
    exit 1
fi
exec .venv/bin/python -m tools.dashboard --open
