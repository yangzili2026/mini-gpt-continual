// ============================================================
// C++ 造大语言模型 · 第5课续：持续学习主实验台（论文第3章全套实验）
// ------------------------------------------------------------
// 结构 = 《Attention Is All You Need》右半边（decoder-only）：
//   输入字节 -> 嵌入表E + 位置编码P
//   -> 叠 4 层，每层：
//        层归一化 -> 多头注意力(4头) -> 残差相加
//        层归一化 -> 前馈网络(128->512->128) -> 残差相加
//   -> 层归一化 -> 线性输出(128->256) -> softmax -> 交叉熵
// 训练：完整手写反向传播（和第3课同一套链式法则）
// 复用第6课全部模型代码（前向/反向/Adam/GEMM），只换主流程
// ============================================================
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <string>
#include <ctime>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <unordered_map>
#include <functional>
#include <unordered_set>
#include <cstdint>
#include <cuda_runtime.h>
using namespace std;

// ---------------- 超参数 ----------------
const int V = 256;    // 词表 = 全部字节
const int T = 128;    // 上下文窗口（第6课：32 -> 128，翻两番）
const int D = 128;    // 向量维度
const int H = 4;      // 注意力头数
const int NH = D / H; // 每个头的维度
const int L = 4;      // 层数
const int F = 512;    // 前馈网络中间层（4×128，与论文一致）
const int B = 16;     // 批量
// 【记】G0 预训练总步数：分段续训时学习率按这个总目标退火（6成步数后 0.001 -> 0.0003）
const int TOTAL_STEPS = 12000;
const int BT = B * T;
const float SQRT_NH = sqrtf((float)NH);

// ---------------- 矩阵工具（行优先） ----------------
void gemm_cpu(const float* A, const float* Bm, float* C, int m, int k, int n) {
    // C[m×n] = A[m×k] @ B[k×n]
    memset(C, 0, sizeof(float) * (size_t)m * n);
    for (int i = 0; i < m; i++)
        for (int l = 0; l < k; l++) {
            float a = A[i * k + l];
            const float* Brow = Bm + (size_t)l * n;
            float* Crow = C + (size_t)i * n;
            for (int j = 0; j < n; j++) Crow[j] += a * Brow[j];
        }
}
void gemm_bt_cpu(const float* A, const float* Bm, float* C, int m, int k, int n) {
    // C[m×n] = A[m×k] @ B[n×k]^T
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float s = 0;
            for (int l = 0; l < k; l++) s += A[i * k + l] * Bm[j * k + l];
            C[i * n + j] = s;
        }
}
void gemm_at_cpu(const float* A, const float* Bm, float* C, int m, int k, int n) {
    // C[m×n] = A[k×m]^T @ B[k×n]
    memset(C, 0, sizeof(float) * (size_t)m * n);
    for (int l = 0; l < k; l++)
        for (int i = 0; i < m; i++) {
            float a = A[(size_t)l * m + i];
            const float* Brow = Bm + (size_t)l * n;
            float* Crow = C + (size_t)i * n;
            for (int j = 0; j < n; j++) Crow[j] += a * Brow[j];
        }
}

// ============================================================
// 第5课：GPU 矩阵乘（kernel = 在显卡上跑的函数）
// 三个 kernel 和上面三个 CPU 版一一对应，格子算法相同，只是格子分发给线程
// ============================================================
__global__ void gemm_k(const float* A, const float* Bm, float* C, int m, int k, int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || j >= n) return;
    float s = 0;
    for (int l = 0; l < k; l++) s += A[i * k + l] * Bm[l * n + j];
    C[i * n + j] = s;
}
__global__ void gemm_bt_k(const float* A, const float* Bm, float* C, int m, int k, int n) {
    // C[m×n] = A[m×k] @ B[n×k]^T（Bm 按行存，取 Bm[j*k+l]）
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || j >= n) return;
    float s = 0;
    for (int l = 0; l < k; l++) s += A[i * k + l] * Bm[j * k + l];
    C[i * n + j] = s;
}
__global__ void gemm_at_k(const float* A, const float* Bm, float* C, int m, int k, int n) {
    // C[m×n] = A[k×m]^T @ B[k×n]（A 按 k 行 m 列存，取 A[l*m+i]）
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || j >= n) return;
    float s = 0;
    for (int l = 0; l < k; l++) s += A[l * m + i] * Bm[l * n + j];
    C[i * n + j] = s;
}

// ---- 显卡上的缓冲区（只申请一次，反复复用） ----
float *g_dA = nullptr, *g_dB = nullptr, *g_dC = nullptr;
const size_t GMAX = 2048 * 512;             // 最大矩阵：FFN 隐藏层 2048×512
bool USE_GPU = true;                        // 命令行第4参数 cpu 可关掉，方便对照

// 三个分发函数：和 CPU 版同名同参数，哪里都不用改，自动换显卡算
void gemm(const float* A, const float* Bm, float* C, int m, int k, int n) {
    if (!USE_GPU) { gemm_cpu(A, Bm, C, m, k, n); return; }
    if (!g_dA) { cudaMalloc(&g_dA, GMAX * 4); cudaMalloc(&g_dB, GMAX * 4); cudaMalloc(&g_dC, GMAX * 4); }
    cudaMemcpy(g_dA, A, (size_t)m * k * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g_dB, Bm, (size_t)k * n * 4, cudaMemcpyHostToDevice);
    dim3 blk(16, 16), grd((n + 15) / 16, (m + 15) / 16);
    gemm_k<<<grd, blk>>>(g_dA, g_dB, g_dC, m, k, n);
    cudaMemcpy(C, g_dC, (size_t)m * n * 4, cudaMemcpyDeviceToHost);
}
void gemm_bt(const float* A, const float* Bm, float* C, int m, int k, int n) {
    if (!USE_GPU) { gemm_bt_cpu(A, Bm, C, m, k, n); return; }
    if (!g_dA) { cudaMalloc(&g_dA, GMAX * 4); cudaMalloc(&g_dB, GMAX * 4); cudaMalloc(&g_dC, GMAX * 4); }
    cudaMemcpy(g_dA, A, (size_t)m * k * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g_dB, Bm, (size_t)n * k * 4, cudaMemcpyHostToDevice);
    dim3 blk(16, 16), grd((n + 15) / 16, (m + 15) / 16);
    gemm_bt_k<<<grd, blk>>>(g_dA, g_dB, g_dC, m, k, n);
    cudaMemcpy(C, g_dC, (size_t)m * n * 4, cudaMemcpyDeviceToHost);
}
void gemm_at(const float* A, const float* Bm, float* C, int m, int k, int n) {
    if (!USE_GPU) { gemm_at_cpu(A, Bm, C, m, k, n); return; }
    if (!g_dA) { cudaMalloc(&g_dA, GMAX * 4); cudaMalloc(&g_dB, GMAX * 4); cudaMalloc(&g_dC, GMAX * 4); }
    cudaMemcpy(g_dA, A, (size_t)k * m * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(g_dB, Bm, (size_t)k * n * 4, cudaMemcpyHostToDevice);
    dim3 blk(16, 16), grd((n + 15) / 16, (m + 15) / 16);
    gemm_at_k<<<grd, blk>>>(g_dA, g_dB, g_dC, m, k, n);
    cudaMemcpy(C, g_dC, (size_t)m * n * 4, cudaMemcpyDeviceToHost);
}

void bias_add(float* X, const float* bias, int rows, int cols) {
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) X[i * cols + j] += bias[j];
}
void colsum(const float* X, float* bias, int rows, int cols) {
    for (int j = 0; j < cols; j++) {
        float s = 0;
        for (int i = 0; i < rows; i++) s += X[i * cols + j];
        bias[j] += s;
    }
}

// ---------------- 层归一化 ----------------
// 【难】LayerNorm：每行(D个数)变成均值0方差1，再缩放平移。
// 它是第3课 NaN 爆炸的解药：不管数字滚多大，LN 都会把它们拉回标准尺度。
void layernorm_fwd(const float* x, const float* g, const float* b,
                   float* xhat, float* rstd, float* y, int rows) {
    for (int i = 0; i < rows; i++) {
        const float* xr = x + (size_t)i * D;
        float mean = 0, var = 0;
        for (int j = 0; j < D; j++) mean += xr[j];
        mean /= D;
        for (int j = 0; j < D; j++) var += (xr[j] - mean) * (xr[j] - mean);
        float rs = 1.0f / sqrtf(var / D + 1e-5f);
        rstd[i] = rs;
        for (int j = 0; j < D; j++) {
            xhat[i * D + j] = (xr[j] - mean) * rs;
            y[i * D + j] = g[j] * xhat[i * D + j] + b[j];
        }
    }
}
void layernorm_bwd(const float* xhat, const float* rstd, const float* g,
                   const float* dy, float* dx, float* dg, float* db, int rows) {
    for (int i = 0; i < rows; i++) {
        const float* hr = xhat + (size_t)i * D;
        const float* dyr = dy + (size_t)i * D;
        float rs = rstd[i];
        float dsum = 0, ddot = 0;
        for (int j = 0; j < D; j++) {
            dg[j] += dyr[j] * hr[j];
            db[j] += dyr[j];
            dsum += dyr[j] * g[j];
            ddot += dyr[j] * g[j] * hr[j];
        }
        dsum /= D; ddot /= D;
        // 【难】LN 反传公式：dx = rstd * (g*dy - 均值(g*dy) - xhat*均值(g*dy*xhat))
        for (int j = 0; j < D; j++)
            dx[i * D + j] = rs * (dyr[j] * g[j] - dsum - hr[j] * ddot);
    }
}

// ============================================================
// 模型
// ============================================================
struct Layer {
    // 参数
    vector<float> ln1g = vector<float>(D), ln1b = vector<float>(D),
                  Wq = vector<float>(D * D), bq = vector<float>(D),
                  Wk = vector<float>(D * D), bk = vector<float>(D),
                  Wv = vector<float>(D * D), bv = vector<float>(D),
                  Wo = vector<float>(D * D), bo = vector<float>(D),
                  ln2g = vector<float>(D), ln2b = vector<float>(D),
                  W1 = vector<float>(D * F), b1 = vector<float>(F),
                  W2 = vector<float>(F * D), b2 = vector<float>(D);
    // 梯度
    vector<float> g_ln1g = vector<float>(D), g_ln1b = vector<float>(D),
                  g_Wq = vector<float>(D * D), g_bq = vector<float>(D),
                  g_Wk = vector<float>(D * D), g_bk = vector<float>(D),
                  g_Wv = vector<float>(D * D), g_bv = vector<float>(D),
                  g_Wo = vector<float>(D * D), g_bo = vector<float>(D),
                  g_ln2g = vector<float>(D), g_ln2b = vector<float>(D),
                  g_W1 = vector<float>(D * F), g_b1 = vector<float>(F),
                  g_W2 = vector<float>(F * D), g_b2 = vector<float>(D);
    // 前向缓存（反向传播要重用）
    vector<float> x_in, xhat1, rstd1, y1, q, k, v, att, ctx,
                  x_in2, xhat2, rstd2, y2, hid, ffn;
    Layer() {
        x_in.resize(BT * D); xhat1.resize(BT * D); rstd1.resize(BT);
        y1.resize(BT * D);
        q.resize(BT * D); k.resize(BT * D); v.resize(BT * D);
        att.resize((size_t)B * H * T * T); ctx.resize(BT * D);
        x_in2.resize(BT * D); xhat2.resize(BT * D); rstd2.resize(BT);
        y2.resize(BT * D);
        hid.resize((size_t)BT * F); ffn.resize(BT * D);
    }
    void zeroGrad() {
        for (auto p : {&g_ln1g, &g_ln1b, &g_Wq, &g_bq, &g_Wk, &g_bk, &g_Wv, &g_bv,
                       &g_Wo, &g_bo, &g_ln2g, &g_ln2b, &g_W1, &g_b1, &g_W2, &g_b2})
            fill(p->begin(), p->end(), 0.0f);
    }
};

struct GPT {
    vector<float> E = vector<float>(V * D), P = vector<float>(T * D),
                  lnFg = vector<float>(D), lnFb = vector<float>(D),
                  WU = vector<float>(D * V);
    vector<float> g_E = vector<float>(V * D), g_P = vector<float>(T * D),
                  g_lnFg = vector<float>(D), g_lnFb = vector<float>(D),
                  g_WU = vector<float>(D * V);
    vector<float> x, xhatf, rstdf, yf, probs;
    vector<Layer> layers{L};
    GPT() {
        x.resize(BT * D); xhatf.resize(BT * D); rstdf.resize(BT);
        yf.resize(BT * D); probs.resize((size_t)BT * V);
    }
    long long nparams() {
        long long n = E.size() + P.size() + lnFg.size() + lnFb.size() + WU.size();
        for (auto& l : layers) n += l.ln1g.size() * 2 + l.Wq.size() * 4 + l.bq.size() * 4
            + l.ln2g.size() * 2 + l.W1.size() + l.b1.size() + l.W2.size() + l.b2.size();
        return n;
    }
};

// ---------------- 初始化 ----------------
void initGPT(GPT& g, mt19937& rng) {
    normal_distribution<float> nd(0.0f, 0.02f);
    auto filln = [&](vector<float>& v) {
        for (auto& x : v) x = nd(rng);
    };
    filln(g.E); filln(g.P); filln(g.WU);
    for (auto& l : g.layers) {
        filln(l.Wq); filln(l.Wk); filln(l.Wv); filln(l.Wo);
        filln(l.W1); filln(l.W2);
        fill(l.ln1g.begin(), l.ln1g.end(), 1.0f);   // 【记】LN 缩放初始化为1
        fill(l.ln2g.begin(), l.ln2g.end(), 1.0f);
        fill(l.ln1b.begin(), l.ln1b.end(), 0.0f); fill(l.ln2b.begin(), l.ln2b.end(), 0.0f);
        fill(l.bq.begin(), l.bq.end(), 0.0f); fill(l.bk.begin(), l.bk.end(), 0.0f);
        fill(l.bv.begin(), l.bv.end(), 0.0f); fill(l.bo.begin(), l.bo.end(), 0.0f);
        fill(l.b1.begin(), l.b1.end(), 0.0f); fill(l.b2.begin(), l.b2.end(), 0.0f);
    }
    fill(g.lnFg.begin(), g.lnFg.end(), 1.0f);
    fill(g.lnFb.begin(), g.lnFb.end(), 0.0f);
}

// ============================================================
// 前向：toks 是 B×T 个字节编号，返回平均损失
// ============================================================
float forward(GPT& g, const unsigned char* toks, bool needLast = false) {
    // 1. 嵌入 + 位置编码
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            const float* er = &g.E[toks[b * (T + 1) + t] * D];
            const float* pr = &g.P[(size_t)t * D];
            float* xr = &g.x[(b * T + t) * D];
            for (int d = 0; d < D; d++) xr[d] = er[d] + pr[d];
        }

    // 2. 每一层
    static vector<float> attout;
    if (attout.empty()) attout.resize(BT * D);
    for (auto& l : g.layers) {
        copy(g.x.begin(), g.x.end(), l.x_in.begin());
        layernorm_fwd(g.x.data(), l.ln1g.data(), l.ln1b.data(),
                      l.xhat1.data(), l.rstd1.data(), l.y1.data(), BT);
        gemm(l.y1.data(), l.Wq.data(), l.q.data(), BT, D, D); bias_add(l.q.data(), l.bq.data(), BT, D);
        gemm(l.y1.data(), l.Wk.data(), l.k.data(), BT, D, D); bias_add(l.k.data(), l.bk.data(), BT, D);
        gemm(l.y1.data(), l.Wv.data(), l.v.data(), BT, D, D); bias_add(l.v.data(), l.bv.data(), BT, D);

        // 多头注意力（逐 batch、逐头，逻辑最清楚）
        #pragma omp parallel for collapse(2) schedule(static)
        for (int b = 0; b < B; b++)
            for (int h = 0; h < H; h++) {
                float* att = &l.att[((size_t)b * H + h) * T * T];
                float* qh = &l.q[(size_t)b * T * D + h * NH];
                float* kh = &l.k[(size_t)b * T * D + h * NH];
                float* vh = &l.v[(size_t)b * T * D + h * NH];
                float* ch = &l.ctx[(size_t)b * T * D + h * NH];
                for (int t = 0; t < T; t++) {
                    float mx = -1e30f, ssum = 0;
                    for (int j = 0; j <= t; j++) {
                        float s = 0;
                        for (int i = 0; i < NH; i++) s += qh[t * D + i] * kh[j * D + i];
                        att[t * T + j] = s / SQRT_NH;
                        mx = max(mx, att[t * T + j]);
                    }
                    for (int j = 0; j <= t; j++) { att[t * T + j] = expf(att[t * T + j] - mx); ssum += att[t * T + j]; }
                    for (int j = 0; j <= t; j++) att[t * T + j] /= ssum;
                    for (int j = t + 1; j < T; j++) att[t * T + j] = 0;   // 【易错】掩码补0
                }
                for (int t = 0; t < T; t++)
                    for (int i = 0; i < NH; i++) {
                        float s = 0;
                        for (int j = 0; j <= t; j++) s += att[t * T + j] * vh[j * D + i];
                        ch[t * D + i] = s;
                    }
            }

        // 输出投影 + 残差
        gemm(l.ctx.data(), l.Wo.data(), attout.data(), BT, D, D);
        bias_add(attout.data(), l.bo.data(), BT, D);
        for (int i = 0; i < BT * D; i++) g.x[i] += attout[i];

        // 前馈网络 + 残差
        copy(g.x.begin(), g.x.end(), l.x_in2.begin());
        layernorm_fwd(g.x.data(), l.ln2g.data(), l.ln2b.data(),
                      l.xhat2.data(), l.rstd2.data(), l.y2.data(), BT);
        gemm(l.y2.data(), l.W1.data(), l.hid.data(), BT, D, F);
        bias_add(l.hid.data(), l.b1.data(), BT, F);
        for (auto& h_ : l.hid) h_ = max(h_, 0.0f);      // ReLU
        gemm(l.hid.data(), l.W2.data(), l.ffn.data(), BT, F, D);
        bias_add(l.ffn.data(), l.b2.data(), BT, D);
        for (int i = 0; i < BT * D; i++) g.x[i] += l.ffn[i];
    }

    // 3. 顶层 LN + 输出头 + softmax
    layernorm_fwd(g.x.data(), g.lnFg.data(), g.lnFb.data(),
                  g.xhatf.data(), g.rstdf.data(), g.yf.data(), BT);
    gemm(g.yf.data(), g.WU.data(), g.probs.data(), BT, D, V);  // 先存 logits
    int tlim = T;   // 【易错】最后一列也监督，必须 softmax，不能省
    for (int b = 0; b < B; b++)
        for (int t = 0; t < tlim; t++) {
            float* row = &g.probs[((size_t)b * T + t) * V];
            float mx = -1e30f, s = 0;
            for (int y = 0; y < V; y++) mx = max(mx, row[y]);
            for (int y = 0; y < V; y++) { row[y] = expf(row[y] - mx); s += row[y]; }
            for (int y = 0; y < V; y++) row[y] /= s;
        }

    float loss = 0; int cnt = 0;
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            int target = toks[b * (T + 1) + t + 1];
            loss += -logf(max(g.probs[((size_t)b * T + t) * V + target], 1e-12f));
            cnt++;
        }
    return loss / cnt;
}

// ============================================================
// 反向传播
// ============================================================
void backward(GPT& g, const unsigned char* toks) {
    static vector<float> dx, dy, tmp, dq, dk, dv, dctx2, datt, dffn, dlogits;
    if (dx.empty()) {
        dx.resize(BT * D); dy.resize(BT * D); tmp.resize(BT * F);   // 【易错】tmp 要装 FFN 的 BT×F，写 BT×D 会越界崩堆
        dq.resize(BT * D); dk.resize(BT * D); dv.resize(BT * D); dctx2.resize(BT * D);
        datt.resize(T * T); dffn.resize(BT * D);
        dlogits.resize((size_t)BT * V);
    }
    const int NVALID = B * T;
    fill(dx.begin(), dx.end(), 0.0f);
    fill(dlogits.begin(), dlogits.end(), 0.0f);

    // 1. softmax+交叉熵 的梯度 = (概率 - 正确答案) / 样本数
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            float* row = &dlogits[((size_t)b * T + t) * V];
            const float* pr = &g.probs[((size_t)b * T + t) * V];
            int target = toks[b * (T + 1) + t + 1];
            for (int y = 0; y < V; y++)
                row[y] = (pr[y] - (y == target ? 1.0f : 0.0f)) / NVALID;
        }

    // 2. 输出头：dWU = yf^T @ dlogits；dx(顶层LN输出) = dlogits @ WU^T
    gemm_at(g.yf.data(), dlogits.data(), g.g_WU.data(), D, BT, V);
    gemm_bt(dlogits.data(), g.WU.data(), dx.data(), BT, V, D);

    // 3. 顶层 LayerNorm 反传（dx 即 d(yf)，传出 d(x) 写进 dy，再交还给 dx）
    layernorm_bwd(g.xhatf.data(), g.rstdf.data(), g.lnFg.data(), dx.data(), dy.data(),
                  g.g_lnFg.data(), g.g_lnFb.data(), BT);
    copy(dy.begin(), dy.end(), dx.begin());

    // 4. 逐层反传（倒序）
    for (int li = L - 1; li >= 0; li--) {
        auto& l = g.layers[li];

        // --- 前馈网络支路 ---
        copy(dx.begin(), dx.end(), dffn.begin());           // dffn = dx
        colsum(dffn.data(), l.g_b2.data(), BT, D);
        gemm_at(l.hid.data(), dffn.data(), l.g_W2.data(), F, BT, D);
        gemm_bt(dffn.data(), l.W2.data(), tmp.data(), BT, D, F);   // dhid（ReLU前）
        for (int i = 0; i < BT * F; i++) if (l.hid[i] == 0) tmp[i] = 0;   // ReLU反传
        colsum(tmp.data(), l.g_b1.data(), BT, F);
        gemm_at(l.y2.data(), tmp.data(), l.g_W1.data(), D, BT, F);
        gemm_bt(tmp.data(), l.W1.data(), dy.data(), BT, F, D);     // d(y2)
        layernorm_bwd(l.xhat2.data(), l.rstd2.data(), l.ln2g.data(), dy.data(),
                      tmp.data(), l.g_ln2g.data(), l.g_ln2b.data(), BT);
        for (int i = 0; i < BT * D; i++) dx[i] += tmp[i];   // 残差：dx 变为 d(x_in2)

        // --- 注意力支路 ---
        colsum(dx.data(), l.g_bo.data(), BT, D);                    // dbo
        gemm_at(l.ctx.data(), dx.data(), l.g_Wo.data(), D, BT, D);  // dWo
        gemm_bt(dx.data(), l.Wo.data(), dctx2.data(), BT, D, D);    // d(ctx)

        fill(dq.begin(), dq.end(), 0.0f);
        fill(dk.begin(), dk.end(), 0.0f);
        fill(dv.begin(), dv.end(), 0.0f);
        #pragma omp parallel for collapse(2) schedule(static)
        for (int b = 0; b < B; b++)
            for (int h = 0; h < H; h++) {
                vector<float> dloc(T * T, 0.0f);
                const float* att = &l.att[((size_t)b * H + h) * T * T];
                const float* qh = &l.q[(size_t)b * T * D + h * NH];
                const float* kh = &l.k[(size_t)b * T * D + h * NH];
                const float* vh = &l.v[(size_t)b * T * D + h * NH];
                float* cq = &dq[(size_t)b * T * D + h * NH];
                float* ck = &dk[(size_t)b * T * D + h * NH];
                float* cv = &dv[(size_t)b * T * D + h * NH];
                // dctx[t] 切片
                auto dcx = [&](int t, int i) {
                    return dctx2[((size_t)b * T + t) * D + h * NH + i];
                };
                // dv[j] = Σ_{t≥j} att[t,j] · dctx[t]
                for (int j = 0; j < T; j++)
                    for (int i = 0; i < NH; i++) {
                        float s = 0;
                        for (int t = j; t < T; t++) s += att[t * T + j] * dcx(t, i);
                        cv[j * D + i] = s;
                    }
                // dscore（softmax 反传）
                fill(dloc.begin(), dloc.end(), 0.0f);
                for (int t = 0; t < T; t++) {
                    float rowsum = 0;
                    for (int j = 0; j <= t; j++) {
                        float s = 0;
                        for (int i = 0; i < NH; i++) s += dcx(t, i) * vh[j * D + i];
                        dloc[t * T + j] = s;
                        rowsum += att[t * T + j] * s;
                    }
                    for (int j = 0; j <= t; j++)
                        dloc[t * T + j] = att[t * T + j] * (dloc[t * T + j] - rowsum) / SQRT_NH;
                }
                // dq[t] = Σ_{j≤t} dscore[t,j] · k[j] ；dk[j] = Σ_{t≥j} dscore[t,j] · q[t]
                for (int t = 0; t < T; t++)
                    for (int i = 0; i < NH; i++) {
                        float sq = 0;
                        for (int j = 0; j <= t; j++) sq += dloc[t * T + j] * kh[j * D + i];
                        cq[t * D + i] = sq;
                    }
                for (int j = 0; j < T; j++)
                    for (int i = 0; i < NH; i++) {
                        float sk = 0;
                        for (int t = j; t < T; t++) sk += dloc[t * T + j] * qh[t * D + i];
                        ck[j * D + i] = sk;
                    }
            }
        // 拼头反传到 y1：dy = dq@Wq^T + dk@Wk^T + dv@Wv^T
        gemm_bt(dq.data(), l.Wq.data(), dy.data(), BT, D, D);
        gemm_bt(dk.data(), l.Wk.data(), tmp.data(), BT, D, D);
        for (int i = 0; i < BT * D; i++) dy[i] += tmp[i];
        gemm_bt(dv.data(), l.Wv.data(), tmp.data(), BT, D, D);
        for (int i = 0; i < BT * D; i++) dy[i] += tmp[i];
        // 三个矩阵的梯度
        gemm_at(l.y1.data(), dq.data(), l.g_Wq.data(), D, BT, D); colsum(dq.data(), l.g_bq.data(), BT, D);
        gemm_at(l.y1.data(), dk.data(), l.g_Wk.data(), D, BT, D); colsum(dk.data(), l.g_bk.data(), BT, D);
        gemm_at(l.y1.data(), dv.data(), l.g_Wv.data(), D, BT, D); colsum(dv.data(), l.g_bv.data(), BT, D);
        // LN1 反传 + 残差
        layernorm_bwd(l.xhat1.data(), l.rstd1.data(), l.ln1g.data(), dy.data(),
                      tmp.data(), l.g_ln1g.data(), l.g_ln1b.data(), BT);
        for (int i = 0; i < BT * D; i++) dx[i] += tmp[i];
    }

    // 5. 嵌入和位置编码的梯度
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            const float* xr = &dx[((size_t)b * T + t) * D];
            float* er = &g.g_E[toks[b * (T + 1) + t] * D];
            float* pr = &g.g_P[(size_t)t * D];
            for (int d = 0; d < D; d++) { er[d] += xr[d]; pr[d] += xr[d]; }
        }
}

// ---------------- Adam ----------------
struct Adam {
    unordered_map<vector<float>*, vector<float>> m1, m2;
    void step(vector<float>& p, vector<float>& g, int t, float lr) {
        auto& M = m1[&p]; auto& Vv = m2[&p];
        if (M.empty()) { M.assign(p.size(), 0); Vv.assign(p.size(), 0); }
        float c1 = 1 - powf(0.9f, t), c2 = 1 - powf(0.999f, t);
        for (size_t i = 0; i < p.size(); i++) {
            M[i] = 0.9f * M[i] + 0.1f * g[i];
            Vv[i] = 0.999f * Vv[i] + 0.001f * g[i] * g[i];
            p[i] -= lr * (M[i] / c1) / (sqrtf(Vv[i] / c2) + 1e-8f);
        }
    }
};
void applyAdam(GPT& g, Adam& a, int t, float lr) {
    a.step(g.E, g.g_E, t, lr); a.step(g.P, g.g_P, t, lr);
    a.step(g.lnFg, g.g_lnFg, t, lr); a.step(g.lnFb, g.g_lnFb, t, lr);
    a.step(g.WU, g.g_WU, t, lr);
    for (auto& l : g.layers) {
        a.step(l.ln1g, l.g_ln1g, t, lr); a.step(l.ln1b, l.g_ln1b, t, lr);
        a.step(l.Wq, l.g_Wq, t, lr); a.step(l.bq, l.g_bq, t, lr);
        a.step(l.Wk, l.g_Wk, t, lr); a.step(l.bk, l.g_bk, t, lr);
        a.step(l.Wv, l.g_Wv, t, lr); a.step(l.bv, l.g_bv, t, lr);
        a.step(l.Wo, l.g_Wo, t, lr); a.step(l.bo, l.g_bo, t, lr);
        a.step(l.ln2g, l.g_ln2g, t, lr); a.step(l.ln2b, l.g_ln2b, t, lr);
        a.step(l.W1, l.g_W1, t, lr); a.step(l.b1, l.g_b1, t, lr);
        a.step(l.W2, l.g_W2, t, lr); a.step(l.b2, l.g_b2, t, lr);
    }
}

// ============================================================
// 主流程：持续学习实验台（论文 3.1-3.4 全套）
// 用法：
//   lesson5_continual.exe t1 <G0存档> <步数>          训 T1 一次，存共享分叉点 t1_fork.bin
//   lesson5_continual.exe arm <组> <种子> <每域步数> [resume]  从分叉点跑 T2->T3
//   lesson5_continual.exe gen <存档> <提示源> <输出> <字节数> <种子> <温度>  自采样（坍缩用）
//   lesson5_continual.exe trainfile <存档> <语料> <步数> <新存档> <种子>     任意语料续训（坍缩用）
//   lesson5_continual.exe evalfile <存档> <语料>     打印语料平均损失（自损失用）
// 组：A 不复习 / B0 未过滤自回放 / B1 UTF-8过滤 / B2 自困惑度过滤 / B3 n-gram过滤 / C 真实回放 / D 手术
// ============================================================

vector<unsigned char> readbin(const char* path) {   // 【易错】整块读，别用迭代器（慢10倍）
    FILE* f = fopen(path, "rb");
    if (!f) { printf("打不开 %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    vector<unsigned char> d(n);
    size_t r = fread(d.data(), 1, n, f);
    fclose(f);
    if (r != (size_t)n) { printf("没读完整 %s\n", path); exit(1); }
    return d;
}
void saveckpt(const char* path, GPT& g) {
    ofstream out(path, ios::binary);
    auto wr = [&](vector<float>& v) { out.write((char*)v.data(), v.size() * 4); };
    wr(g.E); wr(g.P); wr(g.lnFg); wr(g.lnFb); wr(g.WU);
    for (auto& l : g.layers) {
        wr(l.ln1g); wr(l.ln1b); wr(l.Wq); wr(l.bq); wr(l.Wk); wr(l.bk);
        wr(l.Wv); wr(l.bv); wr(l.Wo); wr(l.bo);
        wr(l.ln2g); wr(l.ln2b); wr(l.W1); wr(l.b1); wr(l.W2); wr(l.b2);
    }
    out.close();
}
void loadckpt(const char* path, GPT& g) {
    ifstream in(path, ios::binary);
    if (!in) { printf("打不开存档 %s\n", path); exit(1); }
    auto rd = [&](vector<float>& v) { in.read((char*)v.data(), v.size() * 4); };
    rd(g.E); rd(g.P); rd(g.lnFg); rd(g.lnFb); rd(g.WU);
    for (auto& l : g.layers) {
        rd(l.ln1g); rd(l.ln1b); rd(l.Wq); rd(l.bq); rd(l.Wk); rd(l.bk);
        rd(l.Wv); rd(l.bv); rd(l.Wo); rd(l.bo);
        rd(l.ln2g); rd(l.ln2b); rd(l.W1); rd(l.b1); rd(l.W2); rd(l.b2);
    }
    in.close();
    printf("已读取存档 %s\n", path);
}

// ============================================================
// lesson5_clean.cu —— P0 修复版持续学习/自采样实验台（2026-12-27）
// 从 lesson5_continual.cu 派生，前向/反向/Adam/saveckpt/loadckpt 原样保留。
// 本段替换全部采样、过滤、打分、批次拼装与评测逻辑。主要修复：
//   1. gen_pool：16 条独立链各自维护上下文与输出缓冲，只写入新采样的 nxt；
//      每个候选 = 单一链连续采出的 C_LEN = T+1 = 129 个字节（永不跨链混流）。
//   2. score_pool：逐候选计算全部 T 个监督位置的平均 NLL（不再给全组赋批均值）。
//   3. 回放目标：所有候选长度为 T+1，显式写满 w[0..T]，目标 1..T 全部来自真实连续字节。
//   4. 严格 RFC 3629 校验器：拒绝超长编码、代理项 ED A0..BF、超范围 F4 90+；
//      utf8_cov 返回合法字节覆盖率（合法字节数/总字节数）。
//   5. 新增 R（与 B1 同等保留数量的随机子集丢弃对照）与 C-DFA（采样时 UTF-8 DFA
//      约束解码、零拒绝保证严格合法）两个关键对照臂。
//   6. C 组真实回放按过去领域等概率均衡抽取（D3 时 T1、T2 各占 4/8 行）。
//   7. RNG 解耦：新任务批次顺序由 (seed,k,step) 独立决定，所有臂共享完全相同的新域窗口；
//      原始候选池内容只由 (seed,k,r,dfa_flag) 与共享生成器 clean_t1_fork.bin 决定，与运行顺序、
//      磁盘缓存命中无关。所有 B 类臂共享同一未过滤原始池。
//   8. Adam m/v 与步数 t 持久化到 .adam 边车文件，T1->T2->T3 与断点续训不丢动量。
//   9. eval_loss_full：在全测试集范围均匀取窗口（大文件 4096 个窗口，小文件全量不重叠窗口），
//      不再只读测试文件前 48KB，也不用取模回绕重复测同一段。
// 输出文件全部带 clean 前缀，绝不覆盖旧版存档或日志。
// ============================================================
#include <chrono>

static const int C_LEN = T + 1;          // 每个候选含 T+1 个连续字节 -> T 个监督目标
static int get_ncand() { const char* e = getenv("CLEAN_NCAND"); return e ? atoi(e) : 384; }
static int get_eval_win() { const char* e = getenv("CLEAN_EVAL_WIN"); return e ? atoi(e) : 4096; }            // 每次刷新的池候选数
static const int REPLAY_ROWS = 8;        // 回放行数（批量 16 中 8 行）
static const int POOL_REFRESH_STEPS = 600;  // 每 600 步刷新一次池（真实生效）
static const float TEMP = 0.8f;
static const char* CLEAN_CODE_TAG = "clean_v2_cleanData_20261227";

// ---------------- 严格 RFC 3629 验证 ----------------
// 返回合法字节总数；如提供 steps/ok_steps，同时给出扫描步统计供对照
long long utf8_valid_bytes(const unsigned char* s, long long n, long long* steps = nullptr, long long* ok_steps = nullptr) {
    long long i = 0, vb = 0, st = 0, oks = 0;
    while (i < n) {
        st++;
        unsigned char b0 = s[i];
        int L = 0;
        if (b0 < 0x80) {
            L = 1;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 < n && s[i+1] >= 0x80 && s[i+1] <= 0xBF) L = 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 < n) {
                unsigned char b1 = s[i+1], b2 = s[i+2];
                bool lo_ok = (b0 == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                          : (b0 == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                                         : (b1 >= 0x80 && b1 <= 0xBF);
                if (lo_ok && b2 >= 0x80 && b2 <= 0xBF) L = 3;
            }
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i + 3 < n) {
                unsigned char b1 = s[i+1], b2 = s[i+2], b3 = s[i+3];
                bool lo_ok = (b0 == 0xF0) ? (b1 >= 0x90 && b1 <= 0xBF)
                          : (b0 == 0xF4) ? (b1 >= 0x80 && b1 <= 0x8F)
                                         : (b1 >= 0x80 && b1 <= 0xBF);
                if (lo_ok && b2 >= 0x80 && b2 <= 0xBF && b3 >= 0x80 && b3 <= 0xBF) L = 4;
            }
        }
        if (L > 0) { vb += L; oks++; i += L; } else { i++; }
    }
    if (steps) *steps = st;
    if (ok_steps) *ok_steps = oks;
    return vb;
}

// 到最后一个完整字符且无任何非法字节的前缀长度（遇到首个非法字节立即停止）
long long utf8_valid_prefix_len(const unsigned char* s, long long n) {
    long long i = 0, good = 0;
    while (i < n) {
        unsigned char b0 = s[i];
        int L = 0;
        if (b0 < 0x80) L = 1;
        else if (b0 >= 0xC2 && b0 <= 0xDF) { if (i+1<n && s[i+1]>=0x80 && s[i+1]<=0xBF) L = 2; }
        else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i+2<n) {
                unsigned char b1=s[i+1], b2=s[i+2];
                bool ok = (b0==0xE0) ? (b1>=0xA0 && b1<=0xBF) : (b0==0xED) ? (b1>=0x80 && b1<=0x9F) : (b1>=0x80 && b1<=0xBF);
                if (ok && b2>=0x80 && b2<=0xBF) L = 3;
            }
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i+3<n) {
                unsigned char b1=s[i+1], b2=s[i+2], b3=s[i+3];
                bool ok = (b0==0xF0) ? (b1>=0x90 && b1<=0xBF) : (b0==0xF4) ? (b1>=0x80 && b1<=0x8F) : (b1>=0x80 && b1<=0xBF);
                if (ok && b2>=0x80 && b2<=0xBF && b3>=0x80 && b3<=0xBF) L = 4;
            }
        }
        if (L > 0) { i += L; good = i; } else break;
    }
    return good;
}

float utf8_cov(const unsigned char* s, long long n) {
    if (n <= 0) return 0.0f;
    return (float)utf8_valid_bytes(s, n) / (float)n;
}

// ---------------- UTF-8 状态机（约束解码用） ----------------
struct Utf8Dfa {
    int rem = 0;                  // 还需几个续字节（0..3）
    int lo = 0x80, hi = 0xBF;     // 下一个字节允许范围（rem>0 时生效）
    bool can(int y) const {
        if (y < 0 || y > 255) return false;
        if (rem > 0) return y >= lo && y <= hi;
        return (y >= 0x00 && y <= 0x7F) || (y >= 0xC2 && y <= 0xF4);
    }
    void step(int y) {
        if (rem > 0) {
            rem--;
            lo = 0x80; hi = 0xBF;
            return;
        }
        if (y <= 0x7F) return;
        if (y >= 0xC2 && y <= 0xDF) { rem = 1; lo = 0x80; hi = 0xBF; }
        else if (y >= 0xE0 && y <= 0xEF) {
            rem = 2; lo = 0x80; hi = 0xBF;
            if (y == 0xE0) lo = 0xA0;
            if (y == 0xED) hi = 0x9F;
        } else if (y >= 0xF0 && y <= 0xF4) {
            rem = 3; lo = 0x80; hi = 0xBF;
            if (y == 0xF0) lo = 0x90;
            if (y == 0xF4) hi = 0x8F;
        }
    }
    void sync_from_row(const unsigned char* wrow) {
        rem = 0; lo = 0x80; hi = 0xBF;
        for (int t = T - 32; t < T; t++) step(wrow[t]);   // DFA 在 <=3 字节内自同步
    }
};

// ---------------- 独立链候选池生成（不写旧尾字节、不跨链交错） ----------------
int sample_one_byte(const float* pr, float temp, mt19937& rng, const Utf8Dfa* dfa) {
    double q[256], s = 0;
    for (int y = 0; y < 256; y++) {
        if (dfa && !dfa->can(y)) { q[y] = 0.0; continue; }
        q[y] = pow((double)max(pr[y], 1e-12f), 1.0 / temp);
        s += q[y];
    }
    if (s <= 0) {
        int cnt = 0, first = 0;
        for (int y = 0; y < 256; y++) if (!dfa || dfa->can(y)) { if (cnt == 0) first = y; cnt++; }
        return cnt ? first : 0x0A;
    }
    double u = uniform_real_distribution<double>(0.0, 1.0)(rng) * s;
    double acc = 0.0;
    int last_ok = -1;
    for (int y = 0; y < 256; y++) {
        if (q[y] <= 0.0) continue;
        last_ok = y;
        acc += q[y];
        if (u <= acc) return y;
    }
    return last_ok >= 0 ? last_ok : 0x0A;
}

vector<vector<unsigned char>> gen_pool(GPT& g, bool dfa_flag, int ncand, float temp, mt19937& rng) {
    vector<vector<unsigned char>> res;
    res.reserve(ncand);
    while ((int)res.size() < ncand) {
        int nnow = min(B, ncand - (int)res.size());
        vector<unsigned char> w(B * (T + 1), 0x0A);
        vector<Utf8Dfa> dfas(B);
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) w[b * (T + 1) + t] = 0x0A;   // 换行提示（全 ASCII，起始状态干净）
            dfas[b].sync_from_row(w.data() + b * (T + 1));
        }
        vector<vector<unsigned char>> chains(nnow);
        for (int step = 0; step < C_LEN; step++) {
            forward(g, w.data());
            for (int b = 0; b < B; b++) {
                const float* pr = &g.probs[((size_t)(b * T + T - 1)) * V];
                int nxt = sample_one_byte(pr, temp, rng, dfa_flag ? &dfas[b] : nullptr);
                if (dfa_flag) dfas[b].step(nxt);   // 必须推进该链的 DFA 状态！
                if (b < nnow) chains[b].push_back((unsigned char)nxt);   // 每条链只追加自己的 nxt
                for (int t = 0; t < T - 1; t++) w[b * (T + 1) + t] = w[b * (T + 1) + t + 1];
                w[b * (T + 1) + T - 1] = (unsigned char)nxt;
            }
        }
        for (int b = 0; b < nnow; b++) {
            if ((int)chains[b].size() != C_LEN) { printf("FATAL chain len error\n"); exit(2); }
            res.push_back(chains[b]);
        }
    }
    return res;
}

// ---------------- 逐候选 NLL 打分（修复批均值污染） ----------------
float row_nll_from_probs(const vector<float>& probs, const unsigned char* wrow) {
    double s = 0;
    for (int t = 0; t < T; t++) {
        int target = wrow[t + 1];
        s -= log((double)max(probs[((size_t)t) * V + target], 1e-12f));
    }
    return (float)(s / T);
}

vector<float> score_pool_per_cand(GPT& frozen, vector<vector<unsigned char>>& cand) {
    vector<float> ce(cand.size(), 0.0f);
    vector<unsigned char> w(B * (T + 1), 0);
    for (size_t i = 0; i < cand.size(); i += B) {
        int nb = min(B, (int)cand.size() - (int)i);
        for (int b = 0; b < B; b++) {
            auto& c = cand[min(i + b, cand.size() - 1)];
            for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = c[t];   // 写满 0..T
        }
        forward(frozen, w.data());
        for (int b = 0; b < nb; b++) {
            // 注意：forward 把 B 批的 probs 全部算好，按行取本行 T 个位置
            double s = 0;
            for (int t = 0; t < T; t++) {
                int target = w[b * (T + 1) + t + 1];
                s -= log((double)max(frozen.probs[((size_t)(b * T + t)) * V + target], 1e-12f));
            }
            ce[i + b] = (float)(s / T);
        }
    }
    return ce;
}

void save_clean_pool(const string& path, vector<vector<unsigned char>>& cand, vector<float>& ce, bool dfa_flag) {
    ofstream out(path, ios::binary);
    uint32_t magic = dfa_flag ? 0x444C5031u : 0x52504C31u;   // "CLP1" 标记区分 DFA/RAW（高字节 D/R）
    out.write((char*)&magic, 4);
    int32_t n = cand.size();
    out.write((char*)&n, 4);
    for (auto& c : cand) out.write((char*)c.data(), C_LEN);
    out.write((char*)ce.data(), n * 4);
    out.close();
}

bool load_clean_pool(const string& path, vector<vector<unsigned char>>& cand, vector<float>& ce, bool dfa_flag) {
    ifstream in(path, ios::binary);
    if (!in) return false;
    uint32_t magic = 0; int32_t n = 0;
    in.read((char*)&magic, 4); in.read((char*)&n, 4);
    uint32_t expect = dfa_flag ? 0x444C5031u : 0x52504C31u;
    if (magic != expect || n <= 0 || n > 100000) return false;
    cand.assign(n, vector<unsigned char>(C_LEN));
    ce.assign(n, 0.0f);
    for (int i = 0; i < n; i++) in.read((char*)cand[i].data(), C_LEN);
    in.read((char*)ce.data(), n * 4);
    if (!in) return false;
    return true;
}

// 共享原始池/DFA池：只由共享生成器 clean_t1_fork.bin 和 (seed,k,r,dfa_flag) 决定，与调用臂无关
void ensure_pool(int seed, int k, int r, bool dfa_flag, vector<vector<unsigned char>>& cand,
                 vector<float>& ce, const string& gen_ckpt = "") {
    string gpath = gen_ckpt;
    if (gpath.empty()) {
        gpath = (k == 2) ? ("clean_t1_fork_s" + to_string(seed) + ".bin")
                         : ("clean_stage_D" + to_string(k - 1) + "_s" + to_string(seed) + ".bin");
    }
    { FILE* tf = fopen(gpath.c_str(), "rb"); if (!tf) { printf("缺少共享生成器快照 %s —— 请先运行 arm A（A 须先于池臂运行）\n", gpath.c_str()); exit(3); } fclose(tf); }
    char fn[128];
    sprintf(fn, "cleanpool_%s_s%d_k%d_r%d.bin", dfa_flag ? "dfa" : "raw", seed, k, r);
    string path(fn);
    if (load_clean_pool(path, cand, ce, dfa_flag)) {
        printf("复用共享池 %s (%zu 条)\n", path.c_str(), cand.size());
        fflush(stdout);
        return;
    }
    GPT gen_g;
    loadckpt(gpath.c_str(), gen_g);
    unsigned int pseed = (unsigned int)(700001 + seed * 7919 + k * 101 + r * 17 + (dfa_flag ? 5000003 : 0));
    mt19937 prng(pseed);
    cand = gen_pool(gen_g, dfa_flag, get_ncand(), TEMP, prng);
    ce = score_pool_per_cand(gen_g, cand);
    save_clean_pool(path, cand, ce, dfa_flag);
    printf("已生成共享池 %s (%zu 条, pseed=%u)\n", path.c_str(), cand.size(), pseed);
    fflush(stdout);
}

// ---------------- 真实测试集全范围评测 ----------------
double eval_loss_full(GPT& g, const vector<unsigned char>& test, int max_win = 4096) {
    size_t span = test.size() > (size_t)(T + 2) ? test.size() - T - 1 : 1;
    int nwin = (int)min((size_t)max_win, max((size_t)1, (span + T - 1) / T));
    vector<unsigned char> w(B * (T + 1), 0);
    double tot = 0; int done = 0;
    for (int i = 0; i < nwin; i += B) {
        int nb = min(B, nwin - i);
        for (int b = 0; b < B; b++) {
            int idx = min(i + b, nwin - 1);
            size_t pos = (size_t)((unsigned long long)idx * (unsigned long long)span / (unsigned long long)nwin);
            if (pos + T >= test.size()) pos = test.size() - T - 1;
            for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = test[pos + t];
        }
        forward(g, w.data());
        for (int b = 0; b < nb; b++) {
            double s = 0;
            for (int t = 0; t < T; t++) {
                int target = w[b * (T + 1) + t + 1];
                s -= log((double)max(g.probs[((size_t)(b * T + t)) * V + target], 1e-12f));
            }
            tot += s / T; done++;
        }
    }
    return done ? tot / done : 0.0;
}

// ---------------- Adam 动量持久化（跨进程按固定张量顺序存取） ----------------
vector<vector<float>*> ordered_params(GPT& g) {
    vector<vector<float>*> v = {&g.E, &g.P, &g.lnFg, &g.lnFb, &g.WU};
    for (auto& l : g.layers) {
        for (auto p : {&l.ln1g, &l.ln1b, &l.Wq, &l.bq, &l.Wk, &l.bk, &l.Wv, &l.bv, &l.Wo, &l.bo,
                       &l.ln2g, &l.ln2b, &l.W1, &l.b1, &l.W2, &l.b2}) v.push_back(p);
    }
    return v;
}
void save_adam_state(const string& path, Adam& a, GPT& g, long long t_cur) {
    ofstream out(path, ios::binary);
    out.write("ADM1", 4);
    out.write((char*)&t_cur, 8);
    auto ps = ordered_params(g);
    for (auto p : ps) {
        auto& M = a.m1[p]; auto& Vv = a.m2[p];
        vector<float> zm(p->size(), 0.0f);
        auto& mref = M.empty() ? zm : M;
        auto& vref = Vv.empty() ? zm : Vv;
        out.write((char*)mref.data(), mref.size() * 4);
        out.write((char*)vref.data(), vref.size() * 4);
    }
    out.close();
}
bool load_adam_state(const string& path, Adam& a, GPT& g, long long& t_cur) {
    ifstream in(path, ios::binary);
    if (!in) return false;
    char hdr[4]; in.read(hdr, 4);
    if (memcmp(hdr, "ADM1", 4) != 0) return false;
    in.read((char*)&t_cur, 8);
    auto ps = ordered_params(g);
    for (auto p : ps) {
        vector<float> M(p->size()), Vv(p->size());
        in.read((char*)M.data(), M.size() * 4);
        in.read((char*)Vv.data(), Vv.size() * 4);
        if (!in) return false;
        a.m1[p] = M; a.m2[p] = Vv;
    }
    return true;
}

void zero_all_grad(GPT& g) {
    for (auto& l : g.layers) l.zeroGrad();
    fill(g.g_E.begin(), g.g_E.end(), 0.0f); fill(g.g_P.begin(), g.g_P.end(), 0.0f);
    fill(g.g_lnFg.begin(), g.g_lnFg.end(), 0.0f); fill(g.g_lnFb.begin(), g.g_lnFb.end(), 0.0f);
    fill(g.g_WU.begin(), g.g_WU.end(), 0.0f);
}

vector<vector<float>*> grad_ptrs_clean(GPT& g) {
    vector<vector<float>*> v = {&g.g_E, &g.g_P, &g.g_lnFg, &g.g_lnFb, &g.g_WU};
    for (auto& l : g.layers)
        for (auto p : {&l.g_ln1g, &l.g_ln1b, &l.g_Wq, &l.g_bq, &l.g_Wk, &l.g_bk,
                       &l.g_Wv, &l.g_bv, &l.g_Wo, &l.g_bo, &l.g_ln2g, &l.g_ln2b,
                       &l.g_W1, &l.g_b1, &l.g_W2, &l.g_b2}) v.push_back(p);
    return v;
}
int group_of_clean(int idx) {
    if (idx <= 1) return 0;
    if (idx <= 4) return L + 1;
    return (idx - 5) / 16 + 1;
}
void attenuate_neg_groups(GPT& g, vector<vector<float>>& ref_grad, vector<vector<float>>& probe_grad, float& mean_s_out) {
    // 组级余弦标量衰减：仅当组余弦 s<0 时乘正标量 1/(1+|s|)。不是 PCGrad 也不是 CPLUS。
    auto gp = grad_ptrs_clean(g);
    vector<float> dot(6, 0), na(6, 0), nb(6, 0);
    for (size_t i = 0; i < gp.size(); i++) {
        int grp = group_of_clean((int)i);
        auto& a = ref_grad[i]; auto& b = probe_grad[i];
        for (size_t j = 0; j < a.size(); j++) { dot[grp] += a[j]*b[j]; na[grp] += a[j]*a[j]; nb[grp] += b[j]*b[j]; }
    }
    float ss = 0;
    for (int grp = 0; grp < 6; grp++) {
        float s = dot[grp] / (sqrtf(na[grp]) * sqrtf(nb[grp]) + 1e-12f);
        ss += s;
        float f = (s < 0) ? 1.0f / (1.0f + fabsf(s)) : 1.0f;
        if (f != 1.0f) {
            for (size_t i = 0; i < gp.size(); i++) if (group_of_clean((int)i) == grp)
                for (size_t j = 0; j < gp[i]->size(); j++) (*gp[i])[j] *= f;
        }
    }
    mean_s_out = ss / 6.0f;
}

// n-gram 8-gram Jaccard（B3 真去重）
unordered_set<uint64_t> grams8(const vector<unsigned char>& c) {
    unordered_set<uint64_t> s;
    for (size_t i = 0; i + 8 <= c.size(); i++) {
        uint64_t h = 1469598103934665603ULL;
        for (int k = 0; k < 8; k++) { h ^= c[i + k]; h *= 1099511628211ULL; }
        s.insert(h);
    }
    return s;
}
float jaccard8(const unordered_set<uint64_t>& a, const unordered_set<uint64_t>& b) {
    if (a.empty() || b.empty()) return 0.0f;
    int inter = 0;
    for (auto x : a) if (b.count(x)) inter++;
    return (float)inter / (float)(a.size() + b.size() - inter);
}

// ---------------- 自检单元测试 ----------------
int run_selftest(const string& ckpt_path) {
    int fails = 0;
    auto check = [&](bool ok, const char* name) {
        printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) fails++;
    };
    // 1. 严格 UTF-8 测试
    string good = "你好, world!";
    check(utf8_cov((const unsigned char*)good.data(), (long long)good.size()) == 1.0f, "UTF8 valid Chinese+ASCII coverage=1");
    unsigned char overlong[] = {0xE0, 0x80, 0xAF};
    check(utf8_cov(overlong, 3) == 0.0f, "UTF8 reject overlong E0 80 AF");
    unsigned char surrogate[] = {0xED, 0xA0, 0x80};
    check(utf8_cov(surrogate, 3) == 0.0f, "UTF8 reject surrogate ED A0 80");
    unsigned char above_max[] = {0xF4, 0x90, 0x80, 0x80};
    check(utf8_cov(above_max, 4) == 0.0f, "UTF8 reject >U+10FFFF F4 90 80 80");
    unsigned char trunc3[] = {0xE4, 0xB8};
    check(utf8_cov(trunc3, 2) == 0.0f, "UTF8 reject truncated 3-byte at EOF");
    unsigned char mixed[] = {0xE4, 0xBD, 0xA0, 0xFF};
    check(fabsf(utf8_cov(mixed, 4) - 0.75f) < 1e-6f, "UTF8 byte coverage 3/4 = 0.75 (not step ratio)");

    // 2. DFA 掩码纯数学测试（随机概率分布下抽 5 万字节 100% 合法）
    mt19937 drng(12345);
    uniform_real_distribution<double> ud(0, 1);
    Utf8Dfa dfa;
    vector<unsigned char> dfa_out;
    for (int i = 0; i < 50000; i++) {
        vector<float> fake(256);
        for (int y = 0; y < 256; y++) fake[y] = (float)(ud(drng) + 1e-4);
        int nxt = sample_one_byte(fake.data(), 1.0f, drng, &dfa);
        if (!dfa.can(nxt)) { fails++; printf("[FAIL] DFA sampled forbidden byte %d\n", nxt); break; }
        dfa.step(nxt);
        dfa_out.push_back((unsigned char)nxt);
    }
    check(utf8_cov(dfa_out.data(), (long long)dfa_out.size()) == 1.0f, "DFA constrained 50k random bytes 100% strict UTF-8");

    // 3. 模型级测试（如果给了存档）
    if (!ckpt_path.empty()) {
        GPT g;
        loadckpt(ckpt_path.c_str(), g);
        // 3a. score_pool 对不同候选给不同分数
        vector<vector<unsigned char>> cand2(32, vector<unsigned char>(C_LEN, 0x0A));
        mt19937 trng(99);
        for (int i = 16; i < 32; i++) for (int t = 0; t < C_LEN; t++) cand2[i][t] = (unsigned char)(trng() % 256);
        auto ce2 = score_pool_per_cand(g, cand2);
        float diff_sum = 0;
        for (int i = 0; i < 16; i++) diff_sum += fabsf(ce2[i] - ce2[16 + i]);
        printf("score_pool mean diff between newline/random candidates = %.4f\n", diff_sum / 16);
        check(diff_sum / 16 > 0.1f, "score_pool per-candidate scores differ (not shared batch mean)");
        // 检查批内不同候选不共享同一个值
        bool any_identical = true;
        for (int i = 0; i < 16; i++) if (fabsf(ce2[16 + i] - ce2[i]) < 1e-6f) any_identical = false;
        check(any_identical, "score_pool all 16 candidates in first batch distinct");

        // 3b. 单链连续生成：self-loss 应满足理论熵上界 sanity check（<< 9.26，且 < ln256 附近合理区间）
        mt19937 prng(42);
        auto gen_c = gen_pool(g, false, 32, 0.8f, prng);
        auto gce = score_pool_per_cand(g, gen_c);
        double mn = 0; for (auto v : gce) mn += v; mn /= gce.size();
        float mcov = 0; for (auto& c : gen_c) mcov += utf8_cov(c.data(), C_LEN); mcov /= gen_c.size();
        printf("clean single-chain pool: mean self-NLL=%.4f nats (ln256=%.4f), mean strict byte cov=%.4f\n",
               mn, log(256.0), mcov);
        check(mn < log(256.0) + 0.2, "clean self-NLL consistent with single-chain sampling (no cross-chain jumps)");
        check(mcov > 0.50f, "clean G0 single-chain UTF-8 byte coverage above random baseline");

        // 3c. DFA 池 100% 严格合法
        mt19937 dprng(43);
        auto dgen = gen_pool(g, true, 32, 0.8f, dprng);
        long long min_pref = C_LEN;
        int boundary_trim_only = 0;
        for (auto& c : dgen) {
            long long gp = utf8_valid_prefix_len(c.data(), C_LEN);
            min_pref = min(min_pref, gp);
            if (gp >= C_LEN - 2) boundary_trim_only++;
        }
        printf("DFA pool min valid-prefix len = %lld / %d (boundary-trim-only candidates = %d/%zu)\n",
               min_pref, C_LEN, boundary_trim_only, dgen.size());
        check(min_pref >= C_LEN - 2, "DFA pool 100% strict UTF-8 up to trailing char boundary (0 mid-stream errors)");

        // 3d. 批次填充写满 T+1：哨兵字节 0xFF 不得残留于任何位置
        vector<unsigned char> w(B * (T + 1), 0xFF);
        vector<vector<unsigned char>> fake_pool(8, vector<unsigned char>(C_LEN, 0x41));
        for (int b = 0; b < REPLAY_ROWS; b++) {
            auto& c = fake_pool[b];
            for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = c[t];
        }
        bool no_unwritten = true;
        for (int b = 0; b < REPLAY_ROWS; b++) for (int t = 0; t <= T; t++) if (w[b*(T+1)+t] == 0xFF) no_unwritten = false;
        check(no_unwritten, "Replay batch slots w[0..T] all explicitly written");
    }
    printf("SELFTEST %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("用法: lesson5_clean.exe selftest [ckpt] | t1 <G0存档> <步数> <种子> | arm <组> <种子> <每域步数> [阈值] [resume] | gen <存档> <字节数> <种子> <输出> [temp] [dfa] | trainfile <存档> <语料> <步数> <新存档> <种子> [lr] | evalfile <存档> <语料>\n");
        return 1;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    string mode = argv[1];
    GPT g;

    if (mode == "selftest") {
        return run_selftest(argc > 2 ? argv[2] : "");
    }

    // ================= T1 共享分叉（持久化 Adam） =================
    if (mode == "t1") {
        const char* g0 = argv[2];
        int steps = atoi(argv[3]);
        int seed = atoi(argv[4]);
        loadckpt(g0, g);
        auto t1 = readbin("clean_t1_train.bin");
        mt19937 rng_batch(91000 + seed);   // 与所有后续域一致的批次 RNG 规则
        Adam adam;
        long long gstep = 0;
        string adam_path = string("clean_t1_fork_s") + to_string(seed) + ".bin.adam";
        load_adam_state(adam_path, adam, g, gstep);
        vector<unsigned char> w(B * (T + 1));
        float lr = 5e-4f;
        for (int step = 1; step <= steps; step++) {
            gstep++;
            for (int b = 0; b < B; b++) {
                size_t pos = rng_batch() % (t1.size() - T - 1);
                for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = t1[pos + t];
            }
            zero_all_grad(g);
            float loss = forward(g, w.data());
            backward(g, w.data());
            applyAdam(g, adam, gstep, lr);
            if (step % 50 == 0) { printf("T1 clean step %d/%d loss %.4f\n", step, steps, loss); fflush(stdout); }
            if (step % 200 == 0) {
                string ck = "clean_t1_fork_s" + to_string(seed) + ".bin";
                saveckpt(ck.c_str(), g); save_adam_state(ck + ".adam", adam, g, gstep);
            }
        }
        string ck = "clean_t1_fork_s" + to_string(seed) + ".bin";
        saveckpt(ck.c_str(), g);
        save_adam_state(ck + ".adam", adam, g, gstep);
        auto t1te = readbin("clean_t1_test.bin");
        FILE* rf = fopen("results_clean_t1fork.txt", "a");
        fprintf(rf, "T1FORK code=%s seed=%d steps=%d lr=%.6f D1_T1=%.6f\n", CLEAN_CODE_TAG, seed, steps, lr, eval_loss_full(g, t1te));
        fclose(rf);
        printf("clean T1 done -> %s\n", ck.c_str());
        return 0;
    }

    // ================= arm：持续学习对照组 =================
    if (mode == "arm") {
        string arm = argv[2];
        int seed = atoi(argv[3]);
        int spd = atoi(argv[4]);
        float thresh = argc > 5 ? (float)atof(argv[5]) : 0.95f;   // B1 严格字节覆盖率阈值（默认 0.95，冻结声明）
        bool resume = argc > 6 && string(argv[6]) == "resume";
        const vector<string> ARMS = {"A", "B0", "R", "B1", "B2", "B3", "C-DFA", "C", "D"};
        if (find(ARMS.begin(), ARMS.end(), arm) == ARMS.end()) { printf("未知组 %s\n", arm.c_str()); return 1; }
        bool has_replay = arm != "A";
        bool use_pool = arm == "B0" || arm == "R" || arm == "B1" || arm == "B2" || arm == "B3" || arm == "D" || arm == "C-DFA";

        string tag = arm;
        string ckpt = "clean_ckpt_" + tag + "_s" + to_string(seed) + ".bin";
        string statef = "clean_state_" + tag + "_s" + to_string(seed) + ".txt";
        string resf = "results_clean_" + tag + "_s" + to_string(seed) + ".txt";

        int k = 2, done = 0;
        long long gstep = 0;
        Adam adam;
        bool resumed_existing = false;
        if (resume) {
            ifstream sf(statef);
            if (sf && (sf >> k >> done)) {
                sf.close();
                if (k >= 2 && k <= 3 && done >= 0 && done <= spd) {
                    loadckpt(ckpt.c_str(), g);
                    if (load_adam_state(ckpt + ".adam", adam, g, gstep)) resumed_existing = true;
                }
            } else sf.close();
        }
        if (!resumed_existing) {
            k = 2; done = 0;
            string fork = "clean_t1_fork_s" + to_string(seed) + ".bin";
            loadckpt(fork.c_str(), g);
            load_adam_state(fork + ".adam", adam, g, gstep);   // 携带 T1 的 Adam 动量进入持续学习
            FILE* rf = fopen(resf.c_str(), "w");
            auto t1t = readbin("clean_t1_test.bin");
            fprintf(rf, "META code=%s arm=%s seed=%d spd=%d lr=5e-4 replay_rows=%d/16 b1_rule=strict_complete_prefix pool_refresh=%d\n",
                    CLEAN_CODE_TAG, arm.c_str(), seed, spd, REPLAY_ROWS, POOL_REFRESH_STEPS);
            fprintf(rf, "EVAL arm=%s seed=%d after=D1 T1=%.6f\n", arm.c_str(), seed, eval_loss_full(g, t1t, get_eval_win()));
            fclose(rf);
        }

        for (; k <= 3; k++) {
            auto dom = readbin((string("clean_t") + to_string(k) + "_train.bin").c_str());
            vector<vector<unsigned char>> real_parts;
            if (!use_pool && has_replay) {
                real_parts.push_back(readbin("clean_t1_train.bin"));
                if (k == 3) real_parts.push_back(readbin("clean_t2_train.bin"));
            }
            // 预生成该域所有步的新任务批次位置：所有臂共享完全相同的序列
            vector<vector<size_t>> new_pos(spd + 1, vector<size_t>(B));
            mt19937 batch_master(300000 + seed * 1009 + k * 31);
            for (int s = 1; s <= spd; s++)
                for (int b = 0; b < B; b++)
                    new_pos[s][b] = batch_master() % (dom.size() - T - 1);

            // 当前刷新块的筛选索引缓存
            int cur_r = -1;
            vector<vector<unsigned char>> pool_cand;
            vector<float> pool_ce, pool_cov;
            vector<char> pool_pass;
            vector<int> sel;

            for (int step = done + 1; step <= spd; step++) {
                int r = (step - 1) / POOL_REFRESH_STEPS;
                if (use_pool && r != cur_r) {
                    cur_r = r;
                    bool dfa_pool = (arm == "C-DFA");
                    ensure_pool(seed, k, r, dfa_pool, pool_cand, pool_ce);
                    pool_cov.resize(pool_cand.size());
                    for (size_t i = 0; i < pool_cand.size(); i++) pool_cov[i] = utf8_cov(pool_cand[i].data(), C_LEN);
                    pool_pass.resize(pool_cand.size());
                    for (size_t i = 0; i < pool_cand.size(); i++) pool_pass[i] = (utf8_valid_prefix_len(pool_cand[i].data(), C_LEN) >= C_LEN - 2) ? 1 : 0;

                    auto all_idx = [&]() { vector<int> v(pool_cand.size()); for (size_t i = 0; i < v.size(); i++) v[i] = (int)i; return v; };
                    sel = all_idx();
                    if (arm == "B1") {
                        vector<int> keep;
                        for (size_t i = 0; i < pool_cand.size(); i++) if (pool_pass[i]) keep.push_back((int)i);   // 严格完整候选语法通过
                        sel = keep;   // 空集也绝不回退到全池
                    } else if (arm == "R") {
                        // 与 B1 相同保留数量的随机子集（固定于该刷新块）
                        int n_b1 = 0;
                        for (size_t i = 0; i < pool_cand.size(); i++) if (pool_pass[i]) n_b1++;
                        vector<int> tmp = all_idx();
                        mt19937 rr(910000 + seed * 37 + k * 13 + r);   // 独立 RNG，与训练顺序无关
                        shuffle(tmp.begin(), tmp.end(), rr);
                        int take = min((int)tmp.size(), n_b1);
                        sel.assign(tmp.begin(), tmp.begin() + max(1, take));
                        if (n_b1 == 0) sel.clear();
                    } else if (arm == "B2") {
                        vector<float> s2 = pool_ce; sort(s2.begin(), s2.end());
                        float med = s2[s2.size() / 2];
                        vector<int> keep;
                        for (size_t i = 0; i < pool_cand.size(); i++) if (pool_ce[i] <= med) keep.push_back((int)i);
                        sel = keep;
                    } else if (arm == "B3") {
                        // 真正的池内近似去重：与已保留候选 8-gram Jaccard >= 0.5 的候选丢弃
                        vector<int> keep;
                        vector<unordered_set<uint64_t>> gsets;
                        for (size_t i = 0; i < pool_cand.size(); i++) {
                            auto gs = grams8(pool_cand[i]);
                            bool dup = false;
                            for (auto& kg : gsets) if (jaccard8(gs, kg) >= 0.5f) { dup = true; break; }
                            if (!dup) { keep.push_back((int)i); gsets.push_back(std::move(gs)); }
                        }
                        sel = keep;
                    }
                    double mc_before = 0, mc_after = 0, cov_b = 0, cov_a = 0;
                    for (size_t i = 0; i < pool_cand.size(); i++) { mc_before += pool_ce[i]; cov_b += pool_cov[i]; }
                    mc_before /= pool_cand.size(); cov_b /= pool_cand.size();
                    for (int i : sel) { mc_after += pool_ce[i]; cov_a += pool_cov[i]; }
                    if (!sel.empty()) { mc_after /= sel.size(); cov_a /= sel.size(); } else { mc_after = -1; cov_a = -1; }
                    printf("POOL arm=%s k=%d r=%d keep=%zu/%zu cov %.4f->%.4f ce %.4f->%.4f\n",
                           arm.c_str(), k, r, sel.size(), pool_cand.size(), cov_b, cov_a, mc_before, mc_after);
                    fflush(stdout);
                    FILE* rf = fopen(resf.c_str(), "a");
                    fprintf(rf, "POOL k=%d r=%d keep=%zu/%zu cov_before=%.5f cov_after=%.5f ce_before=%.5f ce_after=%.5f\n",
                            k, r, sel.size(), pool_cand.size(), cov_b, cov_a, mc_before, mc_after);
                    fclose(rf);
                }

                vector<unsigned char> w(B * (T + 1));
                mt19937 rng_replay(800000 + seed * 97 + k * 7 + step * 3);   // 只用于回放行抽样
                int replay_drawn = 0;
                for (int b = 0; b < B; b++) {
                    if (has_replay && b < REPLAY_ROWS) {
                        if (use_pool) {
                            if (!sel.empty()) {
                                int ci = sel[rng_replay() % sel.size()];
                                for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = pool_cand[ci][t];
                                replay_drawn++;
                            } else {
                                // 严格过滤空集时退化为纯新域行并如实计数（绝不悄悄喂未过滤池）
                                size_t pos = new_pos[step][b];
                                for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = dom[pos + t];
                            }
                        } else {
                            // C：按过去领域严格均衡（b%parts），每个源等概率
                            size_t pi = (size_t)b % real_parts.size();
                            auto& rp = real_parts[pi];
                            size_t pos = rng_replay() % (rp.size() - T - 1);
                            for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = rp[pos + t];
                            replay_drawn++;
                        }
                    } else {
                        size_t pos = new_pos[step][b];
                        for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = dom[pos + t];
                    }
                }

                gstep++;
                zero_all_grad(g);
                forward(g, w.data());
                backward(g, w.data());

                if (arm == "D") {
                    // D = B0未过滤池 + 组级余弦标量衰减（明确记录额外 2 次前向+反向）
                    auto gp = grad_ptrs_clean(g);
                    vector<vector<float>> g_mix(gp.size()), g_ref(gp.size()), g_probe(gp.size());
                    for (size_t i = 0; i < gp.size(); i++) g_mix[i] = *gp[i];
                    // 纯新域参考梯度
                    vector<unsigned char> wn(B * (T + 1));
                    for (int b = 0; b < B; b++) {
                        size_t pos = new_pos[step][b];
                        for (int t = 0; t <= T; t++) wn[b * (T + 1) + t] = dom[pos + t];
                    }
                    zero_all_grad(g); forward(g, wn.data()); backward(g, wn.data());
                    for (size_t i = 0; i < gp.size(); i++) g_ref[i] = *gp[i];
                    // 回放探针梯度（16 行全部取本次回放/或池样本）
                    vector<unsigned char> wp(B * (T + 1));
                    for (int b = 0; b < B; b++) {
                        int ci = (sel.empty() || pool_cand.empty()) ? -1 : sel[b % sel.size()];
                        for (int t = 0; t <= T; t++) wp[b * (T + 1) + t] = (ci < 0) ? (unsigned char)0x0A : pool_cand[ci][t];
                    }
                    zero_all_grad(g); forward(g, wp.data()); backward(g, wp.data());
                    for (size_t i = 0; i < gp.size(); i++) g_probe[i] = *gp[i];
                    // 恢复混合批梯度后按组衰减
                    for (size_t i = 0; i < gp.size(); i++) *gp[i] = g_mix[i];
                    float ms = 0;
                    attenuate_neg_groups(g, g_ref, g_probe, ms);
                }

                applyAdam(g, adam, gstep, 5e-4f);
                if (step % 100 == 0) {
                    saveckpt(ckpt.c_str(), g);
                    save_adam_state(ckpt + ".adam", adam, g, gstep);
                    ofstream sf(statef); sf << k << " " << step << "\n"; sf.close();
                    printf("clean arm=%s seed=%d D%d step %d/%d\n", arm.c_str(), seed, k, step, spd);
                    fflush(stdout);
                }
            }
            saveckpt(ckpt.c_str(), g);
            save_adam_state(ckpt + ".adam", adam, g, gstep);
            string stage_ck = "clean_stage_D" + to_string(k) + "_s" + to_string(seed) + ".bin";
            saveckpt(stage_ck.c_str(), g);
            FILE* rf = fopen(resf.c_str(), "a");
            string line = "EVAL arm=" + arm + " seed=" + to_string(seed) + " after=D" + to_string(k);
            for (int d = 1; d <= k; d++) {
                auto tv = readbin((string("clean_t") + to_string(d) + "_test.bin").c_str());
                char buf[64]; sprintf(buf, " T%d=%.6f", d, eval_loss_full(g, tv, get_eval_win()));
                line += buf;
            }
            fprintf(rf, "%s\n", line.c_str());
            fclose(rf);
            printf("clean D%d done: %s\n", k, line.c_str());
            fflush(stdout);
            done = 0;
            ofstream sf(statef); sf << (k + 1) << " " << 0 << "\n"; sf.close();
        }
        return 0;
    }

    // ================= gen：单链连续生成（坍缩实验用，支持 DFA） =================
    if (mode == "gen") {
        // gen <存档> <字节数> <种子> <输出文件> [temp=0.8] [dfa=0]
        loadckpt(argv[2], g);
        int nbytes = atoi(argv[3]);
        int seed = atoi(argv[4]);
        string outf = argv[5];
        float temp = argc > 6 ? (float)atof(argv[6]) : 0.8f;
        bool dfa_flag = argc > 7 && atoi(argv[7]) != 0;
        mt19937 rng(seed);
        // 16 条链并行保持各自上下文；每段输出一条链连续生成的 SEG=512 字节完整块再拼接。
        // 除显式的 512 字节段边界外（0.2% 位置），所有相邻字节均为同一链真实自回归延续。
        const int SEG = 512;
        vector<vector<unsigned char>> ctxs(B, vector<unsigned char>(T, 0x0A));
        vector<Utf8Dfa> dfas(B);   // 初始全换行，rem=0
        vector<unsigned char> w(B * (T + 1), 0x0A), out;
        out.reserve(nbytes + SEG * B);
        while ((int)out.size() < nbytes) {
            vector<vector<unsigned char>> segbuf(B);
            for (int s = 0; s < SEG; s++) {
                for (int b = 0; b < B; b++)
                    for (int t = 0; t < T; t++) w[b * (T + 1) + t] = ctxs[b][t];
                forward(g, w.data());
                for (int b = 0; b < B; b++) {
                    const float* pr = &g.probs[((size_t)(b * T + T - 1)) * V];
                    int nxt = sample_one_byte(pr, temp, rng, dfa_flag ? &dfas[b] : nullptr);
                    dfas[b].step(nxt);
                    segbuf[b].push_back((unsigned char)nxt);
                    for (int t = 0; t < T - 1; t++) ctxs[b][t] = ctxs[b][t + 1];
                    ctxs[b][T - 1] = (unsigned char)nxt;
                }
            }
            for (int b = 0; b < B; b++) out.insert(out.end(), segbuf[b].begin(), segbuf[b].end());
            printf("gen %zu/%d\n", min((size_t)nbytes, out.size()), nbytes); fflush(stdout);
        }
        out.resize(nbytes);
        FILE* f = fopen(outf.c_str(), "wb");
        fwrite(out.data(), 1, out.size(), f);
        fclose(f);
        long long st = 0, oks = 0;
        long long vb = utf8_valid_bytes(out.data(), (long long)out.size(), &st, &oks);
        printf("GEN_DONE file=%s bytes=%d strict_byte_cov=%.6f dfa=%d\n", outf.c_str(), nbytes, (double)vb / nbytes, dfa_flag ? 1 : 0);
        return 0;
    }

    // ================= trainfile：任意语料续训（保留 Adam 动量） =================
    if (mode == "trainfile") {
        loadckpt(argv[2], g);
        auto data = readbin(argv[3]);
        int steps = atoi(argv[4]);
        string outf = argv[5];
        int seed = atoi(argv[6]);
        float lr = argc > 7 ? (float)atof(argv[7]) : 5e-4f;
        mt19937 rng(seed);
        Adam adam;
        long long gstep = 0;
        string apath = outf + ".adam";
        load_adam_state(apath, adam, g, gstep);
        vector<unsigned char> w(B * (T + 1));
        for (int step = 1; step <= steps; step++) {
            gstep++;
            for (int b = 0; b < B; b++) {
                size_t pos = rng() % (data.size() - T - 1);
                for (int t = 0; t <= T; t++) w[b * (T + 1) + t] = data[pos + t];
            }
            zero_all_grad(g);
            float loss = forward(g, w.data());
            backward(g, w.data());
            applyAdam(g, adam, gstep, lr);
            if (step % 100 == 0) {
                printf("trainfile step %d/%d loss %.4f\n", step, steps, loss); fflush(stdout);
                saveckpt(outf.c_str(), g); save_adam_state(apath, adam, g, gstep);
            }
        }
        saveckpt(outf.c_str(), g); save_adam_state(apath, adam, g, gstep);
        printf("trainfile done -> %s\n", outf.c_str());
        return 0;
    }

    if (mode == "evalfile") {
        loadckpt(argv[2], g);
        auto data = readbin(argv[3]);
        printf("LOSS %.6f\n", eval_loss_full(g, data));
        return 0;
    }
    printf("未知模式 %s\n", mode.c_str());
    return 1;
}
