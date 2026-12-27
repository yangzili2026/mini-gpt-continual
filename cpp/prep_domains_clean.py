# -*- coding: utf-8 -*-
"""为 P0 修复版重跑构造无泄漏干净语料（新文件带 clean_ 前缀，绝不覆盖旧 t*_train/test.bin）。
13-gram 采用 numpy uint64 有序哈希数组 + 二分查找，内存占用小、速度快。
"""
import json, os, random
import numpy as np
from pathlib import Path

CPP = Path(__file__).resolve().parent
ROOT = CPP.parent


def build_13gram_sorted_hashes(data: bytes):
    n = len(data) - 12
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    arr = np.frombuffer(data[:n+12], dtype=np.uint8)
    # 用 Karp-Rabin 滚动多项式哈希生成 uint64
    H = np.zeros(n, dtype=np.uint64)
    p = np.uint64(1000003)
    # 13 字节直接转成前 13 字节组合（分两段避免溢出：前 6 字节与后 7 字节拼接散列）
    # 简单稳健：用滑窗视图拼出 13 字节到两条 uint64，再混合
    win = np.lib.stride_tricks.sliding_window_view(arr, 13)[:n]   # shape (n, 13)
    a = win[:, 0].astype(np.uint64)
    for j in range(1, 13):
        a = (a * p) ^ win[:, j].astype(np.uint64)
    return np.sort(a)


def hash_grams_strided(data: bytes, stride: int = 13):
    out = []
    p = 1000003
    for i in range(0, max(0, len(data) - 12), stride):
        h = 0
        for b in data[i:i+13]:
            h = ((h * p) ^ b) & 0xFFFFFFFFFFFFFFFF
        out.append(h)
    return np.array(out, dtype=np.uint64)


def build_64byte_hash_set(data: bytes):
    p = 1000003
    hs = set()
    for i in range(0, max(0, len(data) - 63), 8):
        h = 0
        for b in data[i:i+64]:
            h = ((h * p) ^ b) & 0xFFFFFFFFFFFFFFFF
        hs.add(h)
    return hs


def filter_windows_by_64byte(te: bytes, train_h64: set, win: int = 128):
    out = bytearray()
    kept, tot = 0, 0
    p = 1000003
    for i in range(0, len(te) - win + 1, win):
        tot += 1
        w = te[i:i+win]
        bad = False
        for j in range(0, win - 63, 32):
            h = 0
            for b in w[j:j+64]:
                h = ((h * p) ^ b) & 0xFFFFFFFFFFFFFFFF
            if h in train_h64:
                bad = True
                break
        if not bad:
            out.extend(w)
            kept += 1
    return bytes(out), kept, tot


def main():
    t1_tr = (CPP / "t1_train.bin").read_bytes()
    t1_te = (CPP / "t1_test.bin").read_bytes()
    t1_s = build_64byte_hash_set(t1_tr)
    t1_clean, k1, n1 = filter_windows_by_64byte(t1_te, t1_s)
    (CPP / "clean_t1_test.bin").write_bytes(t1_clean)
    if not (CPP / "clean_t1_train.bin").exists():
        os.link(CPP / "t1_train.bin", CPP / "clean_t1_train.bin")
    print(f"T1: test windows kept {k1}/{n1}, clean test bytes={len(t1_clean)}", flush=True)
    del t1_s  # 64B set

    t2_tr = (CPP / "t2_train.bin").read_bytes()
    t2_te = (CPP / "t2_test.bin").read_bytes()
    t2_s = build_64byte_hash_set(t2_tr)
    t2_clean, k2, n2 = filter_windows_by_64byte(t2_te, t2_s)
    (CPP / "clean_t2_test.bin").write_bytes(t2_clean)
    if not (CPP / "clean_t2_train.bin").exists():
        os.link(CPP / "t2_train.bin", CPP / "clean_t2_train.bin")
    print(f"T2: test windows kept {k2}/{n2} ({k2/n2*100:.1f}%), clean test bytes={len(t2_clean)}", flush=True)
    del t2_s

    with open(ROOT / "日常唠嗑语料_带评分.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    topics = {}
    for r in rows:
        topics.setdefault(r["话题"], set()).add(r["对话内容"].strip())
    tnames = sorted(topics.keys())
    rng = random.Random(42)
    holdout = sorted(rng.sample(tnames, 2))
    tr_texts, te_texts = [], []
    for t in tnames:
        uniq = sorted(topics[t])
        if t in holdout:
            te_texts.extend(uniq)
        else:
            tr_texts.extend(uniq)
    rng.shuffle(tr_texts)
    rng.shuffle(te_texts)
    tr_b = ("\n\n".join(tr_texts) + "\n\n").encode("utf-8")
    te_b = ("\n\n".join(te_texts) + "\n\n").encode("utf-8")
    (CPP / "clean_t3_train.bin").write_bytes(tr_b)
    (CPP / "clean_t3_test.bin").write_bytes(te_b)

    tr_s = build_13gram_sorted_hashes(tr_b)
    te_g = hash_grams_strided(te_b, stride=1)
    idx = np.minimum(np.searchsorted(tr_s, te_g), max(0, tr_s.size - 1))
    overlap = float(np.mean(tr_s[idx] == te_g)) if te_g.size and tr_s.size else 0.0
    verbatim_te_win = sum(1 for i in range(0, len(te_b)-127, 128) if te_b[i:i+128] in tr_b)
    print(f"T3 clean: holdout topics={holdout}, train unique dialogues={len(tr_texts)} ({len(tr_b)}B), "
          f"test unique dialogues={len(te_texts)} ({len(te_b)}B)")
    print(f"T3 clean leakage check: test 13-gram overlap ratio={overlap*100:.2f}%, "
          f"verbatim 128B test windows in train={verbatim_te_win}/{len(te_b)//128}")
    print("PREP_CLEAN_DONE")


if __name__ == "__main__":
    main()
