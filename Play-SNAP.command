#!/bin/zsh -f
set -eu
cd -- "${0:A:h}"

if [[ ! -x .venv/bin/python || ! -f runs/policy-opponent.npz ]]; then
    print -u2 "ไม่พบ .venv/bin/python หรือ runs/policy-opponent.npz ในโฟลเดอร์โปรเจกต์"
    exit 1
fi

print "เปิด SNAP ที่หน้า Main แล้วเลือกเด็ค Ka-Zar และโหมดที่ต้องการ"
print "ถ้าต้องการเล่น Dino Tempo ให้เลือกแผนใน SNAP-Web.command"
print "บอตจะควบคุมเมาส์และเล่น 1 แมตช์ ถ้าเลือก Ranked จะมีผลต่อ Cube"
print "กด Enter เพื่อเริ่ม หรือ Ctrl+C เพื่อยกเลิก"
read -r reply || exit 1
[[ -z "$reply" ]] || exit 0

trace_dir="runs/trace_$(date +%Y%m%d_%H%M%S)"
print "เมื่อเริ่มเกมแล้วให้คงหน้าต่าง SNAP ไว้ด้านหน้า"
print "บันทึกภาพและผลที่ $trace_dir"
exec .venv/bin/python snap.py play --execute --queue \
    --deck kazar --model runs/policy-opponent.npz --trace-dir "$trace_dir"
