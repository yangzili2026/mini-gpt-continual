# -*- coding: utf-8 -*-
"""论文协议的三域语料切分 -> cpp/t{1,2,3}_{train,test}.bin
每域留出末尾 5% 字节做测试集（论文 4.1 节），不参与训练。
【记】T1=四大名著 8.94MB / T2=天工现代文 58.7MB / T3=唠嗑（原文一遍，训练时由程序内复制）"""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))
CPP = os.path.join(ROOT, "cpp")

def split(name, blob):
    cut = int(len(blob) * 0.95)
    # 【易错】切点向后挪到 UTF-8 字符边界，别把汉字劈成半个
    while cut < len(blob) and (blob[cut] & 0xC0) == 0x80:
        cut += 1
    tr, te = blob[:cut], blob[cut:]
    open(os.path.join(CPP, f"{name}_train.bin"), "wb").write(tr)
    open(os.path.join(CPP, f"{name}_test.bin"), "wb").write(te)
    print(f"{name}: 训练 {len(tr)/1e6:.2f}MB  测试 {len(te)/1e3:.1f}KB")

t1 = b"\n\n".join(open(os.path.join(CPP, f), "rb").read()
                   for f in ["hongloumeng.txt", "sanguoyanyi.txt",
                             "shuihuzhuan.txt", "xiyouji.txt"])
split("t1", t1)

split("t2", open(os.path.join(CPP, "zh_modern.txt"), "rb").read())

laoke = []
for line in open(os.path.join(ROOT, "日常唠嗑语料_带评分.jsonl"), encoding="utf-8"):
    laoke.append(json.loads(line)["对话内容"])
split("t3", "\n\n".join(laoke).encode("utf-8"))
