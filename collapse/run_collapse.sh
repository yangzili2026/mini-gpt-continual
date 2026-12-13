#!/usr/bin/env bash
# RQ2 模型坍缩实验驱动器：G0(gpt6_g0.bin) -> G1 -> ... -> G6
# 每代：gen 自生成 → 合法率/字频KL指标 → 自损失 → stitch(混入t2前100KB) → trainfile 训下一代
# 断点安全：G{k+1} 只有训练日志出现 "trainfile done" 才转正；半成品一律重训。
set -u
cd "$(dirname "$0")"
GEN_BYTES=65536     # 加速版：每代64KB，生成约11分钟
STEPS=1200
TEMP=0.8

for k in 0 1 2 3 4 5; do
    nk=$((k+1))
    if [ -f "G${nk}.bin" ]; then
        echo "[collapse] G${nk} 已存在，跳过 $(date +%H:%M:%S)"
        continue
    fi
    if [ "$k" = "0" ]; then src="gpt6_g0.bin"; else src="G${k}.bin"; fi

    echo "[collapse] ===== G$k → G$nk  $(date +%H:%M:%S) ====="
    if [ -f "gen_${k}.bin" ] && grep -q "^G${k}," collapse_metrics.csv; then
        echo "[collapse] gen_${k} 与指标已存在，复用（断点续跑，不重复生成/记账）"
    else
        ./lesson5_continual.exe gen "$src" prompts_nl.bin $GEN_BYTES "gen_${k}.bin" 42 $TEMP
        python collapse_metrics.py "gen_${k}.bin" "$k"
        echo -n "G${k} " >> collapse_selfloss.txt
        ./lesson5_continual.exe evalfile "$src" "gen_${k}.bin" | tee -a collapse_selfloss.txt
    fi

    python collapse_metrics.py stitch "gen_${k}.bin"
    train_log="collapse_train_G${nk}.log"
    ok=0
    for try in 1 2 3; do
        echo "[collapse] G$nk train try$try $(date +%H:%M:%S)"
        ./lesson5_continual.exe trainfile "$src" corpus_next.bin $STEPS "G${nk}_tmp.bin" 42 > "$train_log" 2>&1
        if grep -q "trainfile done" "$train_log"; then ok=1; break; fi
        echo "[collapse] G$nk try$try 未完成，清理重试"
        rm -f "G${nk}_tmp.bin"
        sleep 2
    done
    if [ "$ok" = "1" ]; then
        mv "G${nk}_tmp.bin" "G${nk}.bin"
        echo "[collapse] G${nk} 完成 $(date +%H:%M:%S)"
    else
        echo "[collapse] G${nk} 三次尝试均失败，退出（下轮启动自动续跑）"
        exit 1
    fi
done
echo "[collapse] ALL GENS DONE $(date)"
