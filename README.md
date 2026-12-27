# mini-gpt-continual

From-scratch byte-level mini GPT in C++/CUDA and continual-learning / self-replay research.

从零开始用 C++/CUDA 实现的字节级迷你 GPT（T=128 模型精确参数量 **875,264**）以及持续学习 / 自回放研究。

---

## Audit Notice & Errata / 代码审计与勘误说明（2026-12-27，阅读与引用前必读）

外部审稿审计发现了存档代码 `cpp/lesson5_continual.cu` 中的多处实现缺陷。以下每条均已由仓库维护方对照本地源码和原始二进制语料独立复核确认。**存档版论文（v5 清洁版与英文版）中的核心因果结论不应作为已验证结果引用。**

### 1. 存档实现中已确认的缺陷（Confirmed implementation defects in `lesson5_continual.cu`）

1. **跨链混流采样（最关键）**：`gen_bytes`（L639–665，关键 L658）维护 16 个独立采样上下文，但向同一个输出数组写入的是**移位前上下文末尾的旧字节**，且按 `b=0..15` 轮流交错写入。相邻字节来自不同自回归链，每个 128 字节候选包含 16 条不同链各约 8 字节。模型在 G₀ 自采文件上的 NLL 为 9.26 nats，超过字节模型自采样期望 NLL（即熵）的理论上界 ln(256)=5.545 nats，即为跨链混流的直接铁证。
2. **B2 自困惑度打分名不副实**：`score_pool`（L720–733）每次对 16 个候选只算一次批平均 NLL，再把同一个值赋给全部 16 个候选；B2 并未对单候选独立打分。
3. **回放样本末尾目标恒为 NUL**：L939–940 仅写 `w[0..127]`，漏写监督目标位置 `w[128]`（`w[T]`），使每条池回放样本的第 128 个监督目标始终为 `0x00`。
4. **过滤器与协议描述不符**：B1 代码阈值为 `0.95f`（L912，非论文附录的 99%）；`REFRESH_EVERY` 未生效；D 组也做了与 B1 相同的过滤（L922），实际是“B1 + 正标量缩放”，不是“B0 + 手术”，且该缩放只缩步长不改梯度方向（非 PCGrad 投影、非 CPLUS 坐标掩码）。D 组还在冻结模型上多做一次 forward+backward（L967–968），与正文“无额外前向”矛盾。
5. **UTF-8 与崩塌指标失真**：`utf8_legality` 计算的是“扫描步比率”（接受一个三字节汉字只给分母加 1），不是合法字节覆盖率；旧 Python 版还放行超长编码与 UTF-16 代理项。旧稿“随机字节基线约 82%”不成立：10 MB 均匀随机字节的严格合法字节覆盖率实测为 **57.06%**（扫描步比率 **55.39%**）。字频 KL 用 `errors="ignore"` 静默丢弃非法字节，且自损失下降反映分布锐化而非外部流畅度。H₂（“结构有效性先于流畅度崩塌”）的协议与判据均不成立，**正式撤回**。
6. **T₃ 模板背诵与重叠**：`prep_domains.py` 对 500 条模板对话（共 153,956 B，仅 498 条唯一文本）先切 95% 训练 / 5% 测试（`t3_train.bin` = 146,259 B，`t3_test.bin` = 7,697 B，约 60 个不重叠窗口）。实测评估读取的 384 个窗口中 **348 个（90.6%）逐字出现在训练集中**，因此 T₃ 损失主要衡量模板背诵而非泛化可塑性。
7. **统计推断与新颖性**：
   - 过滤器增量应与不过滤自回放 B0（及同保留率随机丢弃对照 R）比。存档日志中 B1/B2/B3 对 B0 的配对 p 分别为 **0.397 / 0.754 / 0.440**，均不显著（B1 均值 3.20 还高于 B0 的 2.81）；B2 对 A 经 Holm 校正后 p=0.0706；所有自回放组向 C 的遗忘闭合率仅 15%–28%。
   - **新颖性收缩**：Marek et al. (2026, arXiv:2605.26097) 已在无任务奖励模型条件下研究自生成回放；Moon et al. (2026, arXiv:2606.14122) 已研究字节模型 UTF-8 合法性与困惑度脱钩，并指出 UTF-8 作为正则语言可用采样时 DFA 约束解码 100% 免费保证。本文不再声称“首次提出无奖励模型自回放”或“现有自回放都依赖奖励模型”。
   - 参考文献勘误（旧英文稿中）：Ref 7 `Marek, P.`→`Marek, M.`；Ref 8 `Chen, Z.`→`Chen, Y.`；Ref 9 `Cho, J.`→`Cho, D.`；Ref 14 `Huang, W.`→`Huang, J.`；Ref 15 `Zhang, R.`→`Zhang, X.`；Ref 17 应拆分为 FineWeb (arXiv:2406.17557) 与 Skywork (arXiv:2310.19341) 两条；补 De Lange et al. (2021)（TPAMI 44(7):3366–3385）、ByT5、PCGrad/GEM/A-GEM、Gerstgrasser et al. (2024) 等引用。
   - 当前公开下载的三份论文文件已删除个人手机号（保留通讯邮箱）。旧 git 历史提交中仍保留历史版本以便审计追溯。

### 2. 经复核“并非错误 / 已补全”的事项（What was verified or resolved）

- **原始均值与日志真实**：21 组主实验的 `F̄`、均值与标准差均可从提交的日志精确重算。问题出在实现伪影与统计解释，而非编造数字。
- **D 组梯度日志已补全且完全复现论文附录**：仓库现已补齐 `cpp/surg_D_s2.txt` 和 `cpp/surg_D_s3.txt`（此前仅上传了 s1，只能复算出 0.217/52.5%）。合并 s1+s2+s3（n=360）复算输出头组：**mean |s| = 0.343、负比例 = 46.4%**，与论文附录 C 完全一致。
- **G₀ 未混入 T₁/T₂，但三体确有 120 倍上采样**：实际生成 783.6 MB `g0_corpus.bin` 的脚本是 `build_corpus_g0.py`（配方：简体中文维基 + FineWeb-Edu 英文 score≥3 + 三体 I+III ×120 ≈ 210 MB），而不是旧课程脚本 `build_corpus.py`。全量 64 字节片段抽样核对显示四大名著与 SkyPile 现代文（T₂）在 G₀ 中命中均为 0/500，故 **T₂ 对 G₀ 是 zero-shot**。但旧稿“三体未单独上采样”表述错误（`SANTI_COPIES = 120`，三体 loss 最低不能作为未上采样的泛化证据），且 Table 1 中“学术问答”不在该 G₀ 脚本配方内。
- **精确参数量与架构**：持续学习模型（T=128）参数量为 **875,264**（README 早期写的 862K 对应 T=32 的 `lesson4` 原型 862,976 参数）。架构为 pre-LN、可学习位置嵌入、嵌入与输出矩阵不绑定、输出无偏置、ReLU FFN，并非 Vaswani 2017 原样的简单缩小。

### 3. P0 修复版代码与干净复现（Corrected P0 implementation）

原 `lesson5_continual.cu` 作为存档保留不改动，新增干净版 **`cpp/lesson5_clean.cu`**（编译后输出文件与池缓存全部带 `clean` 前缀，不覆盖存档）：

- **采样**：`gen_pool` 为每条链维护独立上下文与输出缓冲，仅写入新采样字节 `nxt`；每个候选来自**单一链连续生成的 T+1=129 字节**；坍缩 `gen` 模式输出每 512 字节一条连续单链段拼接并明确标注段边界。
- **打分与目标**：`score_pool_per_cand` 逐候选累加全部 T 个位置的交叉熵；所有回放与新域样本显式写满 `w[0..T]`。
- **严格指标**：`utf8_cov` 为严格 RFC 3629 合法字节覆盖率（拒绝超长、代理项、超范围码点）。新增 `cpp/collapse_metrics_strict.py`（报告严格字节覆盖率、128 字节整块严格通过率、对现代文留出测试集的无损字节直方图平滑 JS 散度）及独立测试 `cpp/test_collapse_metrics_strict.py`。
- **新增对照臂**：`R`（与 B1 相同保留候选数量的随机子集丢弃对照）与 `C-DFA`（采样时用 UTF-8 状态机约束解码、零拒绝保证严格合法）；B3 改为真正的池内 8-gram Jaccard 近似去重；C 组真实回放按过去领域严格均衡抽取。
- **公平性与可复现**：新域训练批次位置序列由独立 RNG 预生成（所有臂共享同一新域数据顺序）；原始候选池内容仅由共享生成器与 `(seed,k,r)` 决定并与磁盘缓存无关，所有过滤臂共享同一未过滤原始池；池刷新周期真实生效；Adam m/v 与步数通过 `.adam` 边车文件在跨阶段与断点续训间持久化；测试评测覆盖全测试集均匀窗口（不再只读前 48 KB，无取模回绕）。

**干净语料与池生成器约定（重跑必须遵守）**：
- 运行 `python cpp/prep_domains_clean.py` 生成带 `clean_` 前缀的训练/测试文件（旧 `t*.bin` 不动）：T1/T2 训练集沿用原 95% 前缀，测试集剔除与训练集有 **64 字节（约 21 汉字）连续重合**的窗口（不采用 13 字节过滤——13 字节在中文里只有约 4 个字，会误删 80%–90% 正常句式并扭曲测试分布；T1 在 64 字节口径下 3491/3491 窗口全保留，T2 保留 22,801/22,931 窗口即 99.4%）。
- T3 采用**话题族留出**：按固定种子 42 留出 `上班`、`减肥` 两个完整话题做测试集（95 条唯一对话，29 KB，与训练集 128 字节窗口逐字重合数为 **0/228**），其余 8 个话题的 403 条去重唯一对话做训练集（124 KB），彻底消除模板背诵泄漏。
- 共享候选池的生成器按域固定：D2 池统一从 `clean_t1_fork_s{seed}.bin` 采样，D3 池统一从参考组 A 训完 D2 时保存的 `clean_stage_D2_s{seed}.bin` 采样。因此任何过滤臂先跑后跑、命中缓存与否，看到的池字节完全一致。
- B1 过滤器采用**无超参严格候选语法通过规则**：候选内所有完整汉字序列严格合法、中途零非法字节（仅允许末尾 ≤2 字节切半个汉字）。R 随机子集数量与 B1 实际幸存数一致。
- **冒烟测试已发现的干净事实**：模型 T1 分叉的干净单链候选平均严格字节覆盖率已达 99.1%–99.5%，94%–97% 的候选本身就严格语法通过。因此任何按 0.95 设阈值的 UTF-8 过滤器都是“不过滤”（100% 保留，B1 与 B0 曲线完全相同）——旧稿中“近半数候选非法、过滤可大量捞回”的场景是混流 bug 伪影。这也让干净实验真正检验“句法有效性 ≠ 记忆保持”的解耦命题。
- 全 9 组（A, B0, R, B1, B2, B3, C-DFA, C, D）在隔离目录各跑 30 步（NCAND=32 冒烟配置）全部通过，共享池缓存、Adam `.adam` 边车持久化、干净结果文件与阶段快照均正常生成。

**自检与测试结果**：
- `lesson5_clean.exe selftest gpt6_g0.bin`：**全部通过（0 失败）**（原始日志见 `cpp/selftest_clean_final.txt`）。在真实 G₀ 上干净单链自采池平均 self-NLL 为 **2.13 nats**（远低于 ln256=5.545）、平均严格 UTF-8 字节覆盖率为 **99.42%**（证明 G₀ 本身生成质量正常，旧 24% 为混流伪影）；DFA 池全部候选至末尾汉字边界 100% 严格合法（仅末尾允许 ≤2 字节汉字截断，中途 0 非法字节）。
- `python test_collapse_metrics_strict.py`：**8 项单元测试全部通过**。

重新编译（Windows + CUDA + Visual Studio）：
```bat
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler /openmp lesson5_clean.cu -o lesson5_clean.exe
```
（若机器因卸载/修改导致 `C:\Program Files (x86)\Windows Kits` 缺少 Include/Lib，无需管理员安装：可用微软官方 NuGet 包 `Microsoft.Windows.SDK.CPP` 与 `Microsoft.Windows.SDK.CPP.x64` 解压到头文件和 `ucrt/x64`、`um/x64` 库目录，通过 `-Xcompiler /I...` 与 `-Xlinker /LIBPATH:...` 传给 `nvcc`。）

一键运行干净核心对照（含 A / B0 / R / B1 / C-DFA / C，可断点续跑）：
```bash
bash run_clean_core.sh "1 2 3 4 5" 1200 1.0
# 注意：必须先跑组 A（脚本默认顺序第一个就是 A），它在训完 D2 时保存共享生成器快照 clean_stage_D2_s{seed}.bin，供 D3 所有池臂共享。
```

---

## About / 简介

A byte-level mini GPT written from scratch in C++/CUDA — no ML frameworks, just linear algebra and hand-written backpropagation with Adam. Progression across lessons 1–4:

用 C++ 从零实现的字节级迷你 GPT——不使用 PyTorch 等深度学习框架，只有线性代数、手写反向传播和 Adam 优化器。第 1–4 课的演进路线：

1. **Byte counting** — token/byte statistics over a UTF-8 corpus / 在 UTF-8 语料上做字节统计
2. **Bigram** — a simple 256×256 byte-level bigram model / 简单的 256×256 字节级 bigram 模型
3. **Attention** — single-head causal self-attention from scratch / 从零实现单头因果自注意力
4. **Full GPT** — complete transformer (T=32 prototype: 862,976 params) with hand-written backpropagation + Adam / 完整 Transformer（T=32 原型 862,976 参数；持续学习主模型 T=128 为 875,264 参数）

## Roadmap / 路线图

- P0 代码修复已完成并通过单元测试（`lesson5_clean.cu`）；干净协议下的重跑脚本已就绪（`run_clean_core.sh`），正式重跑待启动
- H3 and six ablation studies: not run; future work / H3 与六组消融实验：尚未运行，列入后续工作

## Authors / 作者

- **Zili Yang（杨子立）** — first author and corresponding author / 第一作者兼通讯作者
- **Maowei Yang（杨茂巍）** — second author / 第二作者

Contact / 联系方式：yangzili_2026@foxmail.com

## Project structure / 项目结构

```
cpp/                    全部 C++/CUDA 源码与实验脚本
  lesson5_continual.cu  【存档版，含已确认缺陷】原持续学习实验台（保留供审计追溯）
  lesson5_clean.cu      【P0 修复版】独立链采样、逐候选NLL、严格UTF-8、DFA约束、R/C-DFA对照
  prep_domains_clean.py 干净语料构建（T3按话题族留出，T2剔除64B重合测试窗口）
  collapse_metrics.py   【存档版】旧坍缩指标（扫描步比率口径，有误）
  collapse_metrics_strict.py  严格 RFC 3629 合法字节覆盖率 + 128B整块通过率 + 平滑JS散度
  test_collapse_metrics_strict.py  严格指标 Python 单元测试
  run_clean_core.sh     干净核心实验一键驱动脚本（断点续跑、共享池、计时日志）
  surg_D_s1/s2/s3.txt   梯度余弦原始日志（三个种子均已上传）
根目录                  prep_domains.py（旧三域95/5切分）、build_corpus_g0.py（G0真实配方）、论文与报告
```

## Data sources / 数据来源（大语料不入库，按配方重建）

- FineWeb-Edu sample-10BT（英文）：HuggingFace / ModelScope 镜像
- 天工 Skywork / SkyPile 中文网页语料：ModelScope（昆仑万维 Skywork）
- 四大名著、三体：公开文本；唠嗑模板语料：项目内 `generate_corpus.py` 生成
- G₀ 实际预训练配方见 `build_corpus_g0.py`；旧 T₁/T₂/T₃ 切分见 `prep_domains.py`，干净重跑用 `cpp/prep_domains_clean.py`（早期 `build_corpus.py`、`build_corpus_cn.py` 为旧课程混合脚本，非最终 783.6 MB G₀ 配方）

## Paper / 论文（存档版，结论受上方审计声明约束）

**Current archived version / 存档版本：v5 中文清洁版与英文版（2026-12-27 去手机号版）。**

Authors / 作者：**Zili Yang（杨子立）**、**Maowei Yang（杨茂巍）**。

中文题目：《没有奖励模型，AI 还能自我复习吗？——字节级微型语言模型中的免费结构验证器、自我回放与逐代坍缩》

English title: *Can AI Rehearse Itself Without a Reward Model? Free Structural Verifiers, Self-Replay, and Recursive Model Collapse in Byte-Level Miniature Language Models*

### Download / 下载

- [English version — PDF](./Self_Rehearsal_Without_a_Reward_Model_EN.pdf) — PDF 排版版（已删手机号）
- [English version — DOCX](./Self_Rehearsal_Without_a_Reward_Model_EN.docx) — Full English editable version（已删手机号）
- [中文清洁版（DOCX）](./论文_免费验证器_v5_中文清洁版_杨子立_杨茂巍.docx) — 中文清洁版（已删手机号）

> 注意：以上论文正文仍保留审计前的 H1/H2 表述，仅为完整保留研究过程而公开存档；请勿在未阅读上方 **Audit Notice & Errata** 的情况下引用其核心因果结论。干净重跑完成后将发布正式修订版。
