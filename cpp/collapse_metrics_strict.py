# -*- coding: utf-8 -*-
"""严格 RFC 3629 坍缩/生成指标（替代旧 collapse_metrics.py 的错误口径）。

用法：
  python collapse_metrics_strict.py <gen文件> <代编号k> [参考测试集bin=auto] [csv路径=collapse_metrics_strict.csv]

修正点：
1. 合法字节覆盖率 = 通过严格 RFC 3629 校验的字节数 / 总字节数（三字汉字计 3 字节，不是 1 步）。
2. 严格拒绝：超长编码 E0 80..、代理项 ED A0..BF、超范围 F4 90..、引导字节 C0/C1/>F4、孤立续字节。
3. 报告 128 字节块的整块严格通过率（所有字节都合法的比例）。
4. 分布差异：对 256 字节直方图（无信息丢失、绝不 errors='ignore' 静默删非法字节）计算加平滑的 JS 散度（nats），
   参考分布默认用现代文留出测试集 t2_test.bin（与训练混入的现代文同域，不再拿古典文学 T1 比现代文）。
"""
import sys, os, csv, math


def utf8_valid_bytes(data: bytes):
    i, n = 0, len(data)
    vb, steps, ok_steps = 0, 0, 0
    while i < n:
        steps += 1
        b0 = data[i]
        L = 0
        if b0 < 0x80:
            L = 1
        elif 0xC2 <= b0 <= 0xDF:
            if i + 1 < n and 0x80 <= data[i+1] <= 0xBF:
                L = 2
        elif 0xE0 <= b0 <= 0xEF:
            if i + 2 < n:
                b1, b2 = data[i+1], data[i+2]
                if b0 == 0xE0:
                    lo_ok = 0xA0 <= b1 <= 0xBF
                elif b0 == 0xED:
                    lo_ok = 0x80 <= b1 <= 0x9F
                else:
                    lo_ok = 0x80 <= b1 <= 0xBF
                if lo_ok and 0x80 <= b2 <= 0xBF:
                    L = 3
        elif 0xF0 <= b0 <= 0xF4:
            if i + 3 < n:
                b1, b2, b3 = data[i+1], data[i+2], data[i+3]
                if b0 == 0xF0:
                    lo_ok = 0x90 <= b1 <= 0xBF
                elif b0 == 0xF4:
                    lo_ok = 0x80 <= b1 <= 0x8F
                else:
                    lo_ok = 0x80 <= b1 <= 0xBF
                if lo_ok and 0x80 <= b2 <= 0xBF and 0x80 <= b3 <= 0xBF:
                    L = 4
        if L > 0:
            vb += L
            ok_steps += 1
            i += L
        else:
            i += 1
    cov = vb / n if n else 0.0
    step_ratio = ok_steps / steps if steps else 0.0
    return cov, step_ratio


def strict_block_pass_rate(data: bytes, block: int = 128):
    if not data:
        return 0.0
    nb = len(data) // block
    if nb == 0:
        return 1.0 if utf8_valid_bytes(data)[0] == 1.0 else 0.0
    ok = sum(1 for i in range(nb) if utf8_valid_bytes(data[i*block:(i+1)*block])[0] == 1.0)
    return ok / nb


def byte_hist(data: bytes):
    c = [0] * 256
    for b in data:
        c[b] += 1
    tot = len(data) or 1
    return [v / tot for v in c]


def js_divergence(p, q, alpha=1e-3):
    """加 alpha 平滑（归一化后）的对称 Jensen-Shannon 散度（单位 nats，上界 ln2）。"""
    pp = [v + alpha for v in p]
    qq = [v + alpha for v in q]
    sp, sq = sum(pp), sum(qq)
    pp = [v / sp for v in pp]
    qq = [v / sq for v in qq]
    m = [(a + b) / 2.0 for a, b in zip(pp, qq)]
    klpm = sum(a * math.log(a / b) for a, b in zip(pp, m) if a > 0)
    klqm = sum(a * math.log(a / b) for a, b in zip(qq, m) if a > 0)
    return 0.5 * (klpm + klqm)


def eval_file(path: str, ref_path: str = None):
    data = open(path, "rb").read()
    cov, step_ratio = utf8_valid_bytes(data)
    blk = strict_block_pass_rate(data, 128)
    js = None
    if ref_path and os.path.exists(ref_path):
        ref = open(ref_path, "rb").read()
        js = js_divergence(byte_hist(data), byte_hist(ref))
    return {
        "bytes": len(data),
        "strict_byte_cov_pct": round(cov * 100, 4),
        "strict_block128_pass_pct": round(blk * 100, 4),
        "strict_scan_step_ratio_pct": round(step_ratio * 100, 4),
        "byte_js_nats_vs_ref": (round(js, 6) if js is not None else None),
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python collapse_metrics_strict.py <gen文件> <代编号k> [ref_bin] [csv路径]")
        sys.exit(1)
    gen_file, k = sys.argv[1], sys.argv[2]
    here = os.path.dirname(os.path.abspath(__file__))
    ref = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "t2_test.bin")
    csv_path = sys.argv[4] if len(sys.argv) > 4 else os.path.join(here, "collapse_metrics_strict.csv")
    r = eval_file(gen_file, ref)
    print(f"G{k}: bytes={r['bytes']} strict_byte_cov={r['strict_byte_cov_pct']}% "
          f"block128_pass={r['strict_block128_pass_pct']}% "
          f"(old-style scan step={r['strict_scan_step_ratio_pct']}%) byte_JS_vs_ref={r['byte_js_nats_vs_ref']}")
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["gen", "gen_file"] + list(r.keys()))
        if not exists:
            w.writeheader()
        w.writerow({"gen": f"G{k}", "gen_file": os.path.basename(gen_file), **r})
