# -*- coding: utf-8 -*-
"""G0 预训练语料（论文 §4，严格防污染）-> cpp/g0_corpus.bin
只含三种成分：维基简体 + FineWeb-EDU 英文 + 三体。
【禁】四大名著/天工现代文/skypile/唠嗑/学术问答 —— 它们是 T1/T2/T3 任务域，
     G0 一旦见过，后续持续学习实验就作废。"""
import os, random

ROOT = os.path.dirname(os.path.abspath(__file__))
CPP  = os.path.join(ROOT, "cpp")
FW   = r"C:\Users\yangz\Documents\fineweb-edu-sample-10BT"

# ---------- 成分1：维基简体，均匀抽 300MB（隔行抽取保证主题多样） ----------
WIKI_MB = 300
wiki_path = os.path.join(CPP, "zhwiki_cn_simplified.txt")
wiki_size = os.path.getsize(wiki_path)
stride = max(2, round(wiki_size / (WIKI_MB * 1e6)))   # 每 stride 行取 1 行
wiki_parts, wlen = [], 0
with open(wiki_path, encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % stride == 0:
            wiki_parts.append(line)
            wlen += len(line.encode("utf-8"))
wiki_blob = "\n".join(wiki_parts).encode("utf-8")
print(f"维基简体: 抽 1/{stride} 行 = {len(wiki_blob)/1e6:.1f}MB")

# ---------- 成分2：FineWeb-EDU 英文，score>=3 抽 300MB ----------
import pyarrow.parquet as pq
FW_MB = 300
fw_parts, flen = [], 0
for i in range(14):
    if flen >= FW_MB * 1e6:
        break
    t = pq.read_table(os.path.join(FW, f"{i:03d}_00000.parquet"),
                      columns=["text", "score"])
    d = t.to_pydict()
    docs = [(s, x) for s, x in zip(d["score"], d["text"])
            if s is not None and s >= 3 and x]
    for _, x in docs:
        if flen >= FW_MB * 1e6:
            break
        fw_parts.append(x)
        flen += len(x.encode("utf-8"))
fw_blob = "\n\n".join(fw_parts).encode("utf-8")
print(f"英文FineWeb: score>=3 取 {len(fw_blob)/1e6:.1f}MB（用到第 {i} 个分片）")

# ---------- 成分3：三体（长篇文学，防 G0 只会写百科腔） ----------
santi = (open(os.path.join(CPP, "santi1.txt"), "rb").read()
         + b"\n\n"
         + open(os.path.join(CPP, "santi3.txt"), "rb").read())
SANTI_COPIES = 120
print(f"三体: {len(santi)/1e6:.2f}MB x {SANTI_COPIES} = {len(santi)*SANTI_COPIES/1e6:.1f}MB")

# ---------- 混合（先打散顺序，防同域扎堆） ----------
parts = [wiki_blob, fw_blob] + [santi] * SANTI_COPIES
random.seed(42)
random.shuffle(parts)
out = b"\n\n".join(parts)
dst = os.path.join(CPP, "g0_corpus.bin")
open(dst, "wb").write(out)
print(f"合计 {len(out)/1e6:.1f}MB -> {dst}")
