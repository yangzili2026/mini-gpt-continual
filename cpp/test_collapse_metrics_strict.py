# -*- coding: utf-8 -*-
"""collapse_metrics_strict.py 与严格 UTF-8 口径的独立单元测试。
运行：python test_collapse_metrics_strict.py
"""
import math
import random
from collapse_metrics_strict import utf8_valid_bytes, strict_block_pass_rate, byte_hist, js_divergence


def run():
    # 1. 纯 ASCII 100% 合法
    assert utf8_valid_bytes(b"hello world")[0] == 1.0

    # 2. 完整中文（你好：每个 3 字节）覆盖率与步比率都是 1.0
    s = "你好".encode("utf-8")
    assert len(s) == 6
    cov, sr = utf8_valid_bytes(s)
    assert cov == 1.0 and sr == 1.0

    # 3. 严格区分“合法字节覆盖率”和“扫描步比率”：一个三字节汉字 + 一个非法字节
    # 合法字节数 = 3/4 = 75%；扫描步 = 合法1步 + 非法1步 => 1/2 = 50%
    d = "你".encode("utf-8") + b"\xff"
    cov, sr = utf8_valid_bytes(d)
    assert abs(cov - 0.75) < 1e-12
    assert abs(sr - 0.50) < 1e-12

    # 4. RFC 3629 非法序列拒绝测试
    for bad in [
        b"\xE0\x80\xAF",            # 超长编码
        b"\xED\xA0\x80",            # UTF-16 代理项 D800
        b"\xF4\x90\x80\x80",        # > U+10FFFF
        b"\xC0\xAF",                # 2字节超长
        b"\xC1\xBF",                # 2字节超长 C1
        b"\xF5\x80\x80\x80",        # > F4 引导字节
        b"\x80",                    # 孤立续字节
        b"\xE4\xB8",                # 文件末尾截断
    ]:
        cov, sr = utf8_valid_bytes(bad)
        assert cov == 0.0 and sr == 0.0, f"should reject {bad.hex()}"

    # 5. 第二字节在 0x80–0x9F 的常见汉字（如 的 = E7 9A 84）必须判为合法（回归测试）
    assert utf8_valid_bytes("的".encode("utf-8"))[0] == 1.0

    # 6. 128 字节整块通过率
    assert strict_block_pass_rate(b"a" * 256, 128) == 1.0
    assert strict_block_pass_rate(b"a" * 127 + b"\xff" + b"a" * 128, 128) == 0.5

    # 7. 字节直方图 JS 散度范围与非负性、对称性
    p = byte_hist(b"abcabc")
    q = byte_hist(b"abcabd")
    j1, j2 = js_divergence(p, q), js_divergence(q, p)
    assert abs(j1 - j2) < 1e-12
    assert 0.0 <= j1 <= math.log(2) + 1e-9
    assert abs(js_divergence(p, p)) < 1e-12

    # 8. 固定种子均匀随机字节基线（10 MB 精确值，跨平台一致）
    rng = random.Random(0)
    rand = bytes(rng.getrandbits(8) for _ in range(10_000_000))
    cov, sr = utf8_valid_bytes(rand)
    assert abs(cov - 0.570582) < 1e-4, cov
    assert abs(sr - 0.553934) < 1e-4, sr

    print("ALL 8 UNIT TESTS PASSED for collapse_metrics_strict.py")


if __name__ == "__main__":
    run()
