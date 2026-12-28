#pragma once
// Dense fp32 tensor + CPU reference ops. This is the correctness oracle for
// every accelerator backend; all ops are deterministic.
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace trellis {

// Deterministic RNG (splitmix64 + Box-Muller). Same seed => same stream on
// every platform, which the parity tests rely on.
struct Rng {
  uint64_t state = 0;
  explicit Rng(uint64_t seed = 42) { state = seed + 0x9E3779B97F4A7C15ull; }
  uint64_t nextU64() {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return (nextU64() >> 11) * (1.0 / 9007199254740992.0); }  // [0,1)
  float normal() {
    double u1 = std::max(uniform(), 1e-12), u2 = uniform();
    return (float)std::sqrt(-2.0 * std::log(u1)) * (float)std::cos(2.0 * 3.141592653589793 * u2);
  }
};

struct Tensor {
  std::vector<int64_t> shape;
  std::vector<float> data;  // row-major, contiguous

  Tensor() = default;
  Tensor(std::vector<int64_t> s, float fill = 0.f) : shape(std::move(s)) {
    data.assign(numel(), fill);
  }
  static Tensor zeros(std::vector<int64_t> s) { return Tensor(std::move(s), 0.f); }
  static Tensor ones(std::vector<int64_t> s) { return Tensor(std::move(s), 1.f); }
  static Tensor randomNormal(std::vector<int64_t> s, Rng& rng, float scale = 1.f) {
    Tensor t(std::move(s));
    for (auto& x : t.data) x = rng.normal() * scale;
    return t;
  }
  int64_t numel() const {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return shape.empty() ? 1 : n;
  }
  int ndim() const { return (int)shape.size(); }
  int64_t dim(int i) const { return shape.at((size_t)i); }
  bool empty() const { return data.empty(); }
  size_t offset(std::vector<int64_t> idx) const {
    size_t off = 0;
    for (size_t i = 0; i < idx.size(); ++i) off = off * (size_t)shape[i] + (size_t)idx[i];
    return off;
  }
  float& at(std::vector<int64_t> idx) { return data[offset(std::move(idx))]; }
  float at(std::vector<int64_t> idx) const { return data[offset(std::move(idx))]; }
  Tensor reshape(std::vector<int64_t> s) const {
    Tensor t; t.shape = std::move(s); t.data = data; return t;
  }
  Tensor clone() const { return *this; }
  std::string toString() const;
};

namespace ops {
// Elementwise / reduction ops.
Tensor add(const Tensor& a, const Tensor& b);          // broadcast (trailing dims)
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor addScalar(const Tensor& a, float s);
Tensor mulScalar(const Tensor& a, float s);
Tensor neg(const Tensor& a);
Tensor relu(const Tensor& a);
Tensor gelu(const Tensor& a);    // exact erf form (matches PyTorch default)
Tensor silu(const Tensor& a);
Tensor sigmoid(const Tensor& a);
Tensor tanh_(const Tensor& a);
Tensor softmax(const Tensor& a, int dim);  // numerically stable, last-dim default
Tensor layernorm(const Tensor& a, const Tensor* weight, const Tensor* bias, int dim, float eps);
Tensor meanDim(const Tensor& a, int dim, bool keepdim);  // dim = -1 -> all dims
float sumAll(const Tensor& a);
Tensor maxPool2d(const Tensor& a, int kernel, int stride);  // NCHW

// Linear / matmul. matmul requires 2-D operands (batch via loop in callers).
Tensor matmul(const Tensor& a, const Tensor& b);       // [M,K] x [K,N]
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr);  // x: [..., in], weight: [out, in]

// Embedding lookup: ids (int64 values stored as float in a 1-D tensor) -> rows.
Tensor embedding(const Tensor& ids, const Tensor& table);

// Multi-head scaled dot-product attention on [B, T, D] with separate q/k/v
// projections. Optional causal mask. Returns [B, T, D] after out_proj.
Tensor attention(const Tensor& x, const Tensor& wq, const Tensor& wk, const Tensor& wv,
                 const Tensor& wo, int numHeads, bool causal = false);
Tensor attentionWithMask(const Tensor& q, const Tensor& k, const Tensor& v, int numHeads,
                         bool causal);  // q,k,v already projected, [B,T,D]

// Convolutions (CPU dense reference; sparse conv falls back to dense grids).
// conv2d: input [N,C,H,W], weight [OC,IC,kH,kW], bias [OC] optional.
Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr,
              int stride = 1, int pad = 0);
Tensor convTranspose2d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr,
                       int stride = 1, int pad = 0, int outputPad = 0);
// conv3d: input [N,C,D,H,W], weight [OC,IC,kD,kH,kW].
Tensor conv3d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr,
              int stride = 1, int pad = 0);
Tensor convTranspose3d(const Tensor& x, const Tensor& weight, const Tensor* bias = nullptr,
                       int stride = 1, int pad = 0, int outputPad = 0);

// Interpolation: bilinear (NCHW) and trilinear (NCDHW), align_corners=true.
Tensor interpolateBilinear(const Tensor& x, int64_t outH, int64_t outW);
Tensor interpolateTrilinear(const Tensor& x, int64_t outD, int64_t outH, int64_t outW);

// Scatter/gather: gather along dim from index tensor (float-encoded ints).
Tensor gather(const Tensor& x, const Tensor& index, int dim);
Tensor scatterAdd(const Tensor& base, const Tensor& index, const Tensor& src, int dim);

// Sinusoidal timestep embedding (matches DiT / TRELLIS flow models).
Tensor sinusoidalEmbedding(float t, int dim);

// Normalization helpers used by the pipeline.
Tensor normalizeLatent(const Tensor& x, const std::vector<float>& mean, const std::vector<float>& std);
Tensor denormalizeLatent(const Tensor& x, const std::vector<float>& mean, const std::vector<float>& std);
}  // namespace ops
}  // namespace trellis
