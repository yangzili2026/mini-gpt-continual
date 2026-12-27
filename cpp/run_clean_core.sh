#!/usr/bin/env bash
# 干净版（P0 修复后）核心对照实验驱动器 —— 可断点续跑、不覆盖任何旧存档
# 用法：bash run_clean_core.sh [种子列表="1 2 3"] [每域步数=1200] [B1严格字节覆盖率阈值=0.95] [臂列表="A B0 R B1 C-DFA C"]
set -u
cd "$(dirname "$0")"
SEEDS="${1:-1 2 3}"
SPD="${2:-1200}"
THRESH="${3:-1.0}"
ARMS="${4:-A B0 R B1 C-DFA C}"
EXE="./lesson5_clean.exe"

echo "=== clean core start $(date '+%F %T') seeds=[$SEEDS] spd=$SPD thresh=$THRESH arms=[$ARMS] ===" >> clean_timing.log

for s in $SEEDS; do
    FORK="clean_t1_fork_s${s}.bin"
    if [ ! -f "$FORK" ] || [ ! -f "${FORK}.adam" ] || ! grep -q "T1FORK .* seed=${s} " results_clean_t1fork.txt 2>/dev/null; then
        t0=$(date +%s)
        echo "[$(date '+%T')] seed $s: training shared T1 fork ($SPD steps) from gpt6_g0.bin"
        $EXE t1 gpt6_g0.bin "$SPD" "$s" > "clean_t1_s${s}.log" 2>&1
        echo "[$(date '+%T')] seed $s T1 fork done, $(($(date +%s)-t0))s" >> clean_timing.log
    else
        echo "[$(date '+%T')] seed $s: $FORK exists, reuse"
    fi

    for arm in $ARMS; do
        RES="results_clean_${arm}_s${s}.txt"
        # 若已完整写出 D3 评测则跳过
        if [ -f "$RES" ] && grep -q "after=D3" "$RES"; then
            echo "[$(date '+%T')] arm=$arm seed=$s already complete (D3), skip"
            continue
        fi
        t0=$(date +%s)
        echo "[$(date '+%T')] running arm=$arm seed=$s spd=$SPD thresh=$THRESH"
        $EXE arm "$arm" "$s" "$SPD" "$THRESH" resume > "clean_${arm}_s${s}.log" 2>&1
        rc=$?
        dt=$(($(date +%s)-t0))
        echo "arm=$arm seed=$s spd=$SPD thresh=$THRESH rc=$rc wall_sec=$dt $(date '+%F %T')" >> clean_timing.log
        echo "[$(date '+%T')] finished arm=$arm seed=$s rc=$rc wall=${dt}s"
        if [ "$rc" -ne 0 ]; then
            echo "ERROR arm=$arm seed=$s failed rc=$rc, stopping driver" >&2
            exit "$rc"
        fi
    done
done
echo "=== clean core all done $(date '+%F %T') ===" >> clean_timing.log
