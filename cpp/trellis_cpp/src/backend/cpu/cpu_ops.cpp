#include "trellis/tensor.h"
#include "trellis/blas.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace trellis {

std::string Tensor::toString() const {
  std::string s = "Tensor[";
  for (size_t i = 0; i < shape.size(); ++i) { if (i) s += ","; s += std::to_string(shape[i]); }
  s += "] {";
  for (size_t i = 0; i < std::min<size_t>(data.size(), 8); ++i) {
    if (i) s += ", ";
    char buf[32]; std::snprintf(buf, sizeof(buf), "%.6g", data[i]); s += buf;
  }
  if (data.size() > 8) s += ", ...";
  return s + "}";
}

namespace ops {
namespace {

void checkSameShape(const Tensor& a, const Tensor& b, const char* what) {
  if (a.shape != b.shape) throw std::runtime_error(std::string(what) + ": shape mismatch");
}
Tensor elementwise(const Tensor& a, const Tensor& b, float (*fn)(float, float)) {
  checkSameShape(a, b, "elementwise");
  Tensor out(a.shape);
  for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = fn(a.data[i], b.data[i]);
  return out;
}
template <typename F>
Tensor unary(const Tensor& a, F&& fn) {
  Tensor out(a.shape);
  for (size_t i = 0; i < a.data.size(); ++i) out.data[i] = fn(a.data[i]);
  return out;
}
// Broadcast a (smaller) against shape of b: only trailing-dim broadcasting,
// with a's dims aligned to the right (PyTorch rules for our use cases).
Tensor broadcastTo(const Tensor& a, const std::vector<int64_t>& target) {
  if (a.shape == target) return a;
  Tensor out(target);
  int rankDiff = (int)target.size() - (int)a.shape.size();
  std::vector<int64_t> strides(a.shape.size()), tstrides(target.size());
  int64_t acc = 1;
  for (int i = (int)a.shape.size() - 1; i >= 0; --i) { strides[(size_t)i] = acc; acc *= a.shape[(size_t)i]; }
  acc = 1;
  for (int i = (int)target.size() - 1; i >= 0; --i) { tstrides[(size_t)i] = acc; acc *= target[(size_t)i]; }
  for (int64_t flat = 0; flat < out.numel(); ++flat) {
    int64_t rem = flat, src = 0;
    for (int i = 0; i < (int)target.size(); ++i) {
      int64_t coord = rem / tstrides[(size_t)i]; rem -= coord * tstrides[(size_t)i];
      int ai = i - rankDiff;
      if (ai >= 0 && a.shape[(size_t)ai] != 1) src += coord * strides[(size_t)ai];
    }
    out.data[(size_t)flat] = a.data[(size_t)src];
  }
  return out;
}
Tensor binaryBroadcast(const Tensor& a, const Tensor& b, float (*fn)(float, float)) {
  if (a.shape == b.shape) return elementwise(a, b, fn);
  if (a.numel() <= b.numel()) { Tensor ba = broadcastTo(a, b.shape); return elementwise(ba, b, fn); }
  Tensor bb = broadcastTo(b, a.shape); return elementwise(a, bb, fn);
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b) { return binaryBroadcast(a, b, [](float x, float y) { return x + y; }); }
Tensor sub(const Tensor& a, const Tensor& b) { return binaryBroadcast(a, b, [](float x, float y) { return x - y; }); }
Tensor mul(const Tensor& a, const Tensor& b) { return binaryBroadcast(a, b, [](float x, float y) { return x * y; }); }
Tensor addScalar(const Tensor& a, float s) { return unary(a, [s](float x) { return x + s; }); }
Tensor mulScalar(const Tensor& a, float s) { return unary(a, [s](float x) { return x * s; }); }
Tensor neg(const Tensor& a) { return unary(a, [](float x) { return -x; }); }
Tensor relu(const Tensor& a) { return unary(a, [](float x) { return x > 0.f ? x : 0.f; }); }
Tensor gelu(const Tensor& a) {
  return unary(a, [](float x) { return 0.5f * x * (1.f + std::erf(x * 0.7071067811865475f)); });
}
Tensor silu(const Tensor& a) { return unary(a, [](float x) { return x / (1.f + std::exp(-x)); }); }
Tensor sigmoid(const Tensor& a) { return unary(a, [](float x) { return 1.f / (1.f + std::exp(-x)); }); }
Tensor tanh_(const Tensor& a) { return unary(a, [](float x) { return std::tanh(x); }); }

Tensor softmax(const Tensor& a, int dim) {
  int d = dim < 0 ? (int)a.shape.size() + dim : dim;
  Tensor out(a.shape);
  std::vector<int64_t> outer, inner;
  int64_t stride = 1;
  for (int i = (int)a.shape.size() - 1; i > d; --i) { inner.push_back(a.shape[(size_t)i]); stride *= a.shape[(size_t)i]; }
  int64_t dimSize = a.shape[(size_t)d];
  int64_t outerSize = a.numel() / (dimSize * stride);
  for (int64_t o = 0; o < outerSize; ++o) {
    for (int64_t i = 0; i < stride; ++i) {
      int64_t base = o * dimSize * stride + i;
      float mx = -std::numeric_limits<float>::infinity();
      for (int64_t k = 0; k < dimSize; ++k) mx = std::max(mx, a.data[(size_t)(base + k * stride)]);
      float sum = 0.f;
      for (int64_t k = 0; k < dimSize; ++k) { float e = std::exp(a.data[(size_t)(base + k * stride)] - mx); out.data[(size_t)(base + k * stride)] = e; sum += e; }
      for (int64_t k = 0; k < dimSize; ++k) out.data[(size_t)(base + k * stride)] /= sum;
    }
  }
  return out;
}

Tensor layernorm(const Tensor& a, const Tensor* weight, const Tensor* bias, int dim, float eps) {
  int d = dim < 0 ? (int)a.shape.size() + dim : dim;
  int64_t dimSize = a.shape[(size_t)d];
  int64_t stride = 1;
  for (int i = (int)a.shape.size() - 1; i > d; --i) stride *= a.shape[(size_t)i];
  int64_t outerSize = a.numel() / (dimSize * stride);
  Tensor out(a.shape);
  for (int64_t o = 0; o < outerSize; ++o) {
    for (int64_t i = 0; i < stride; ++i) {
      int64_t base = o * dimSize * stride + i;
      double mean = 0;
      for (int64_t k = 0; k < dimSize; ++k) mean += a.data[(size_t)(base + k * stride)];
      mean /= (double)dimSize;
      double var = 0;
      for (int64_t k = 0; k < dimSize; ++k) { double diff = a.data[(size_t)(base + k * stride)] - mean; var += diff * diff; }
      var /= (double)dimSize;
      double inv = 1.0 / std::sqrt(var + (double)eps);
      for (int64_t k = 0; k < dimSize; ++k) {
        double y = (a.data[(size_t)(base + k * stride)] - mean) * inv;
        if (weight) y *= weight->data[(size_t)k];
        if (bias) y += bias->data[(size_t)k];
        out.data[(size_t)(base + k * stride)] = (float)y;
      }
    }
  }
  return out;
}

Tensor meanDim(const Tensor& a, int dim, bool keepdim) {
  if (dim == -2) {  // all dims -> scalar
    Tensor out({1});
    double s = 0; for (float x : a.data) s += x;
    out.data[0] = (float)(s / (double)a.data.size());
    return out;
  }
  int d = dim < 0 ? (int)a.shape.size() + dim : dim;
  int64_t dimSize = a.shape[(size_t)d];
  int64_t stride = 1;
  for (int i = (int)a.shape.size() - 1; i > d; --i) stride *= a.shape[(size_t)i];
  int64_t outerSize = a.numel() / (dimSize * stride);
  std::vector<int64_t> outShape = a.shape;
  if (keepdim) outShape[(size_t)d] = 1; else outShape.erase(outShape.begin() + d);
  Tensor out(outShape);
  for (int64_t o = 0; o < outerSize; ++o)
    for (int64_t i = 0; i < stride; ++i) {
      double s = 0;
      for (int64_t k = 0; k < dimSize; ++k) s += a.data[(size_t)(o * dimSize * stride + i + k * stride)];
      int64_t pos = keepdim ? o * stride + i : o * stride + i;  // stride layout identical when dim removed? no:
      // Recompute output offset directly: outer block o, inner i.
      int64_t outOff;
      if (keepdim) outOff = o * stride + i;
      else {  // flatten outer/inner into remaining dims: index = o*stride + i works because
              // removing a middle dim keeps outer-major, inner-minor order.
        outOff = o * stride + i;
      }
      (void)pos;
      out.data[(size_t)outOff] = (float)(s / (double)dimSize);
    }
  return out;
}

float sumAll(const Tensor& a) { double s = 0; for (float x : a.data) s += x; return (float)s; }

Tensor matmul(const Tensor& a, const Tensor& b) {
  if (a.ndim() != 2 || b.ndim() != 2) throw std::runtime_error("matmul: 2-D only");
  Tensor accelerated;
  if (nativeBlasMatmul(a, b, accelerated)) return accelerated;
  int64_t M = a.dim(0), K = a.dim(1), N = b.dim(1);
  if (b.dim(0) != K) throw std::runtime_error("matmul: inner dims mismatch");
  Tensor out({M, N});
  // Blocked ikj loop for cache friendliness.
  const int64_t BK = 32;
  for (int64_t i0 = 0; i0 < M; i0 += BK)
    for (int64_t k0 = 0; k0 < K; k0 += BK)
      for (int64_t j0 = 0; j0 < N; j0 += BK) {
        int64_t i1 = std::min(i0 + BK, M), k1 = std::min(k0 + BK, K), j1 = std::min(j0 + BK, N);
        for (int64_t i = i0; i < i1; ++i)
          for (int64_t k = k0; k < k1; ++k) {
            float aik = a.data[(size_t)(i * K + k)];
            if (aik == 0.f) continue;
            for (int64_t j = j0; j < j1; ++j) out.data[(size_t)(i * N + j)] += aik * b.data[(size_t)(k * N + j)];
          }
      }
  return out;
}

Tensor linear(const Tensor& x, const Tensor& weight, const Tensor* bias) {
  // x: [..., in], weight: [out, in] -> [..., out]
  if (weight.ndim() != 2) throw std::runtime_error("linear: weight must be 2-D");
  Tensor accelerated;
  if (nativeBlasLinear(x, weight, bias, accelerated)) return accelerated;
  int64_t outDim = weight.dim(0), inDim = weight.dim(1);
  std::vector<int64_t> lead(x.shape.begin(), x.shape.end() - 1);
  int64_t rows = 1;
  for (auto d : lead) rows *= d;
  Tensor x2 = x.reshape({rows, inDim});
  Tensor wT({inDim, outDim});
  for (int64_t i = 0; i < inDim; ++i)
    for (int64_t j = 0; j < outDim; ++j) wT.data[(size_t)(i * outDim + j)] = weight.data[(size_t)(j * inDim + i)];
  Tensor y = matmul(x2, wT);
  if (bias) {
    if (bias->numel() != outDim) throw std::runtime_error("linear: bias size mismatch");
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < outDim; ++c) y.data[(size_t)(r * outDim + c)] += bias->data[(size_t)c];
  }
  std::vector<int64_t> outShape = lead;
  outShape.push_back(outDim);
  return y.reshape(std::move(outShape));
}

Tensor embedding(const Tensor& ids, const Tensor& table) {
  if (ids.ndim() != 1 || table.ndim() != 2) throw std::runtime_error("embedding: bad shapes");
  Tensor out({ids.dim(0), table.dim(1)});
  for (int64_t i = 0; i < ids.dim(0); ++i) {
    int64_t row = (int64_t)std::llround(ids.data[(size_t)i]);
    if (row < 0 || row >= table.dim(0)) throw std::runtime_error("embedding: index out of range");
    std::memcpy(&out.data[(size_t)(i * table.dim(1))], &table.data[(size_t)(row * table.dim(1))],
                sizeof(float) * (size_t)table.dim(1));
  }
  return out;
}

Tensor attentionWithMask(const Tensor& q, const Tensor& k, const Tensor& v, int numHeads, bool causal) {
  // q,k,v: [B, T, D]; split into heads, scaled dot-product attention.
  if (q.ndim() != 3 || q.shape != k.shape || q.shape != v.shape) throw std::runtime_error("attention: shape mismatch");
  int64_t B = q.dim(0), T = q.dim(1), D = q.dim(2);
  if (D % numHeads != 0) throw std::runtime_error("attention: D not divisible by heads");
  int64_t Hd = D / numHeads;
  float scale = 1.f / std::sqrt((float)Hd);
  Tensor out(q.shape);
  std::vector<float> scores((size_t)T * T);
  for (int64_t b = 0; b < B; ++b) {
    for (int h = 0; h < numHeads; ++h) {
      // scores[i*T + j] = q_i . k_j * scale
      for (int64_t i = 0; i < T; ++i) {
        for (int64_t j = 0; j < T; ++j) {
          if (causal && j > i) { scores[(size_t)(i * T + j)] = -std::numeric_limits<float>::infinity(); continue; }
          float s = 0;
          for (int64_t d = 0; d < Hd; ++d)
            s += q.data[(size_t)((b * T + i) * D + h * Hd + d)] * k.data[(size_t)((b * T + j) * D + h * Hd + d)];
          scores[(size_t)(i * T + j)] = s * scale;
        }
      }
      // softmax rows
      for (int64_t i = 0; i < T; ++i) {
        float mx = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < T; ++j) mx = std::max(mx, scores[(size_t)(i * T + j)]);
        float sum = 0;
        for (int64_t j = 0; j < T; ++j) { scores[(size_t)(i * T + j)] = std::exp(scores[(size_t)(i * T + j)] - mx); sum += scores[(size_t)(i * T + j)]; }
        for (int64_t j = 0; j < T; ++j) scores[(size_t)(i * T + j)] /= sum;
      }
      for (int64_t i = 0; i < T; ++i)
        for (int64_t d = 0; d < Hd; ++d) {
          float acc = 0;
          for (int64_t j = 0; j < T; ++j) acc += scores[(size_t)(i * T + j)] * v.data[(size_t)((b * T + j) * D + h * Hd + d)];
          out.data[(size_t)((b * T + i) * D + h * Hd + d)] = acc;
        }
    }
  }
  return out;
}

Tensor attention(const Tensor& x, const Tensor& wq, const Tensor& wk, const Tensor& wv,
                 const Tensor& wo, int numHeads, bool causal) {
  Tensor q = linear(x, wq), k = linear(x, wk), v = linear(x, wv);
  Tensor attended = attentionWithMask(q, k, v, numHeads, causal);
  return linear(attended, wo);
}

Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor* bias, int stride, int pad) {
  if (x.ndim() != 4 || weight.ndim() != 4) throw std::runtime_error("conv2d: bad rank");
  int64_t N = x.dim(0), IC = x.dim(1), H = x.dim(2), W = x.dim(3);
  int64_t OC = weight.dim(0), kH = weight.dim(2), kW = weight.dim(3);
  if (weight.dim(1) != IC) throw std::runtime_error("conv2d: channel mismatch");
  int64_t OH = (H + 2 * pad - kH) / stride + 1, OW = (W + 2 * pad - kW) / stride + 1;
  Tensor out({N, OC, OH, OW});
  for (int64_t n = 0; n < N; ++n)
    for (int64_t oc = 0; oc < OC; ++oc)
      for (int64_t oh = 0; oh < OH; ++oh)
        for (int64_t ow = 0; ow < OW; ++ow) {
          double acc = bias ? bias->data[(size_t)oc] : 0.0;
          for (int64_t ic = 0; ic < IC; ++ic)
            for (int64_t kh = 0; kh < kH; ++kh)
              for (int64_t kw = 0; kw < kW; ++kw) {
                int64_t ih = oh * stride - pad + kh, iw = ow * stride - pad + kw;
                if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                acc += (double)x.data[(size_t)(((n * IC + ic) * H + ih) * W + iw)] *
                       weight.data[(size_t)(((oc * IC + ic) * kH + kh) * kW + kw)];
              }
          out.data[(size_t)(((n * OC + oc) * OH + oh) * OW + ow)] = (float)acc;
        }
  return out;
}

Tensor convTranspose2d(const Tensor& x, const Tensor& weight, const Tensor* bias, int stride, int pad, int outputPad) {
  // PyTorch convention: weight is [IC, OC, kH, kW] for transposed conv.
  if (x.ndim() != 4 || weight.ndim() != 4) throw std::runtime_error("convTranspose2d: bad rank");
  int64_t N = x.dim(0), IC = x.dim(1), H = x.dim(2), W = x.dim(3);
  int64_t OC = weight.dim(1), kH = weight.dim(2), kW = weight.dim(3);
  int64_t OH = (H - 1) * stride - 2 * pad + kH + outputPad;
  int64_t OW = (W - 1) * stride - 2 * pad + kW + outputPad;
  Tensor out({N, OC, OH, OW});
  if (bias)
    for (int64_t n = 0; n < N; ++n)
      for (int64_t oc = 0; oc < OC; ++oc)
        for (int64_t i = 0; i < OH * OW; ++i) out.data[(size_t)(((n * OC + oc) * OH) * OW + i)] = bias->data[(size_t)oc];
  for (int64_t n = 0; n < N; ++n)
    for (int64_t ic = 0; ic < IC; ++ic)
      for (int64_t ih = 0; ih < H; ++ih)
        for (int64_t iw = 0; iw < W; ++iw) {
          float xv = x.data[(size_t)(((n * IC + ic) * H + ih) * W + iw)];
          for (int64_t oc = 0; oc < OC; ++oc)
            for (int64_t kh = 0; kh < kH; ++kh)
              for (int64_t kw = 0; kw < kW; ++kw) {
                int64_t oh = ih * stride - pad + kh, ow = iw * stride - pad + kw;
                if (oh < 0 || oh >= OH || ow < 0 || ow >= OW) continue;
                out.data[(size_t)(((n * OC + oc) * OH + oh) * OW + ow)] +=
                    xv * weight.data[(size_t)(((ic * OC + oc) * kH + kh) * kW + kw)];
              }
        }
  return out;
}

Tensor conv3d(const Tensor& x, const Tensor& weight, const Tensor* bias, int stride, int pad) {
  if (x.ndim() != 5 || weight.ndim() != 5) throw std::runtime_error("conv3d: bad rank");
  int64_t N = x.dim(0), IC = x.dim(1), D = x.dim(2), H = x.dim(3), W = x.dim(4);
  int64_t OC = weight.dim(0), kD = weight.dim(2), kH = weight.dim(3), kW = weight.dim(4);
  if (weight.dim(1) != IC) throw std::runtime_error("conv3d: channel mismatch");
  int64_t OD = (D + 2 * pad - kD) / stride + 1, OH = (H + 2 * pad - kH) / stride + 1, OW = (W + 2 * pad - kW) / stride + 1;

  if (nativeBlasReady() && OD > 0 && OH > 0 && OW > 0) {
    // im2col tiles turn each convolution into a GEMM.  The weight's native
    // [OC,IC,kD,kH,kW] layout is already the required GEMM layout, so no
    // full-weight transpose/copy is needed.
    const int64_t K = IC * kD * kH * kW;
    const int64_t outputVoxels = OD * OH * OW;
    const int64_t targetRows = std::max<int64_t>(1, (16 * 1024 * 1024) / std::max<int64_t>(1, K));
    const int64_t tile = std::min(outputVoxels, targetRows);
    Tensor nativeOut({N, OC, OD, OH, OW});
    bool ok = true;
    for (int64_t n = 0; n < N && ok; ++n) {
      for (int64_t begin = 0; begin < outputVoxels && ok; begin += tile) {
        const int64_t rows = std::min(tile, outputVoxels - begin);
        Tensor col({rows, K});
        for (int64_t r = 0; r < rows; ++r) {
          const int64_t flat = begin + r;
          const int64_t od = flat / (OH * OW), rem = flat % (OH * OW);
          const int64_t oh = rem / OW, ow = rem % OW;
          for (int64_t ic = 0; ic < IC; ++ic)
            for (int64_t kd = 0; kd < kD; ++kd)
              for (int64_t kh = 0; kh < kH; ++kh)
                for (int64_t kw = 0; kw < kW; ++kw) {
                  const int64_t id = od * stride - pad + kd;
                  const int64_t ih = oh * stride - pad + kh;
                  const int64_t iw = ow * stride - pad + kw;
                  float value = 0.f;
                  if (id >= 0 && id < D && ih >= 0 && ih < H && iw >= 0 && iw < W)
                    value = x.data[(size_t)(((n * IC + ic) * D + id) * H + ih) * W + iw];
                  col.data[(size_t)(r * K + ((ic * kD + kd) * kH + kh) * kW + kw)] = value;
                }
        }
        Tensor y;
        if (!nativeBlasLinear(col, weight, bias, y)) { ok = false; break; }
        for (int64_t r = 0; r < rows; ++r) {
          const int64_t flat = begin + r;
          const int64_t od = flat / (OH * OW), rem = flat % (OH * OW);
          const int64_t oh = rem / OW, ow = rem % OW;
          for (int64_t oc = 0; oc < OC; ++oc)
            nativeOut.data[(size_t)(((n * OC + oc) * OD + od) * OH + oh) * OW + ow] =
                y.data[(size_t)(r * OC + oc)];
        }
      }
    }
    if (ok) return nativeOut;
  }

  Tensor out({N, OC, OD, OH, OW});
  for (int64_t n = 0; n < N; ++n)
    for (int64_t oc = 0; oc < OC; ++oc)
      for (int64_t od = 0; od < OD; ++od)
        for (int64_t oh = 0; oh < OH; ++oh)
          for (int64_t ow = 0; ow < OW; ++ow) {
            double acc = bias ? bias->data[(size_t)oc] : 0.0;
            for (int64_t ic = 0; ic < IC; ++ic)
              for (int64_t kd = 0; kd < kD; ++kd)
                for (int64_t kh = 0; kh < kH; ++kh)
                  for (int64_t kw = 0; kw < kW; ++kw) {
                    int64_t id = od * stride - pad + kd, ih = oh * stride - pad + kh, iw = ow * stride - pad + kw;
                    if (id < 0 || id >= D || ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                    acc += (double)x.data[(size_t)(((n * IC + ic) * D + id) * H + ih) * W + iw] *
                           weight.data[(size_t)(((oc * IC + ic) * kD + kd) * kH + kh) * kW + kw];
                  }
            out.data[(size_t)(((n * OC + oc) * OD + od) * OH + oh) * OW + ow] = (float)acc;
          }
  return out;
}

Tensor convTranspose3d(const Tensor& x, const Tensor& weight, const Tensor* bias, int stride, int pad, int outputPad) {
  if (x.ndim() != 5 || weight.ndim() != 5) throw std::runtime_error("convTranspose3d: bad rank");
  int64_t N = x.dim(0), IC = x.dim(1), D = x.dim(2), H = x.dim(3), W = x.dim(4);
  int64_t OC = weight.dim(1), kD = weight.dim(2), kH = weight.dim(3), kW = weight.dim(4);
  int64_t OD = (D - 1) * stride - 2 * pad + kD + outputPad;
  int64_t OH = (H - 1) * stride - 2 * pad + kH + outputPad;
  int64_t OW = (W - 1) * stride - 2 * pad + kW + outputPad;
  Tensor out({N, OC, OD, OH, OW});
  if (bias)
    for (int64_t n = 0; n < N; ++n)
      for (int64_t oc = 0; oc < OC; ++oc)
        for (int64_t i = 0; i < OD * OH * OW; ++i) out.data[(size_t)(((n * OC + oc) * OD) * OH * OW + i)] = bias->data[(size_t)oc];
  for (int64_t n = 0; n < N; ++n)
    for (int64_t ic = 0; ic < IC; ++ic)
      for (int64_t id = 0; id < D; ++id)
        for (int64_t ih = 0; ih < H; ++ih)
          for (int64_t iw = 0; iw < W; ++iw) {
            float xv = x.data[(size_t)(((n * IC + ic) * D + id) * H + ih) * W + iw];
            for (int64_t oc = 0; oc < OC; ++oc)
              for (int64_t kd = 0; kd < kD; ++kd)
                for (int64_t kh = 0; kh < kH; ++kh)
                  for (int64_t kw = 0; kw < kW; ++kw) {
                    int64_t od = id * stride - pad + kd, oh = ih * stride - pad + kh, ow = iw * stride - pad + kw;
                    if (od < 0 || od >= OD || oh < 0 || oh >= OH || ow < 0 || ow >= OW) continue;
                    out.data[(size_t)(((n * OC + oc) * OD + od) * OH + oh) * OW + ow] +=
                        xv * weight.data[(size_t)(((ic * OC + oc) * kD + kd) * kH + kh) * kW + kw];
                  }
          }
  return out;
}

Tensor interpolateBilinear(const Tensor& x, int64_t outH, int64_t outW) {
  if (x.ndim() != 4) throw std::runtime_error("interpolateBilinear: NCHW expected");
  int64_t N = x.dim(0), C = x.dim(1), H = x.dim(2), W = x.dim(3);
  Tensor out({N, C, outH, outW});
  auto sample = [&](int64_t n, int64_t c, double h, double w) {
    int64_t h0 = (int64_t)std::floor(h), w0 = (int64_t)std::floor(w);
    double fh = h - h0, fw = w - w0;
    auto at = [&](int64_t hh, int64_t ww) -> float {
      hh = std::max<int64_t>(0, std::min(hh, H - 1)); ww = std::max<int64_t>(0, std::min(ww, W - 1));
      return x.data[(size_t)(((n * C + c) * H + hh) * W + ww)];
    };
    return (float)((1 - fh) * (1 - fw) * at(h0, w0) + (1 - fh) * fw * at(h0, w0 + 1) +
                   fh * (1 - fw) * at(h0 + 1, w0) + fh * fw * at(h0 + 1, w0 + 1));
  };
  for (int64_t n = 0; n < N; ++n)
    for (int64_t c = 0; c < C; ++c)
      for (int64_t oh = 0; oh < outH; ++oh)
        for (int64_t ow = 0; ow < outW; ++ow) {
          double h = (outH > 1) ? oh * (double)(H - 1) / (double)(outH - 1) : 0.0;
          double w = (outW > 1) ? ow * (double)(W - 1) / (double)(outW - 1) : 0.0;
          out.data[(size_t)(((n * C + c) * outH + oh) * outW + ow)] = sample(n, c, h, w);
        }
  return out;
}

Tensor interpolateTrilinear(const Tensor& x, int64_t outD, int64_t outH, int64_t outW) {
  if (x.ndim() != 5) throw std::runtime_error("interpolateTrilinear: NCDHW expected");
  int64_t N = x.dim(0), C = x.dim(1), D = x.dim(2), H = x.dim(3), W = x.dim(4);
  Tensor out({N, C, outD, outH, outW});
  auto at = [&](int64_t n, int64_t c, int64_t d, int64_t h, int64_t w) {
    d = std::max<int64_t>(0, std::min(d, D - 1)); h = std::max<int64_t>(0, std::min(h, H - 1)); w = std::max<int64_t>(0, std::min(w, W - 1));
    return x.data[(size_t)(((n * C + c) * D + d) * H + h) * W + w];
  };
  for (int64_t n = 0; n < N; ++n)
    for (int64_t c = 0; c < C; ++c)
      for (int64_t od = 0; od < outD; ++od)
        for (int64_t oh = 0; oh < outH; ++oh)
          for (int64_t ow = 0; ow < outW; ++ow) {
            double d = outD > 1 ? od * (double)(D - 1) / (double)(outD - 1) : 0.0;
            double h = outH > 1 ? oh * (double)(H - 1) / (double)(outH - 1) : 0.0;
            double w = outW > 1 ? ow * (double)(W - 1) / (double)(outW - 1) : 0.0;
            int64_t d0 = (int64_t)std::floor(d), h0 = (int64_t)std::floor(h), w0 = (int64_t)std::floor(w);
            double fd = d - d0, fh = h - h0, fw = w - w0;
            double acc = 0;
            for (int dz = 0; dz <= 1; ++dz)
              for (int hz = 0; hz <= 1; ++hz)
                for (int wz = 0; wz <= 1; ++wz) {
                  double wt = (dz ? fd : 1 - fd) * (hz ? fh : 1 - fh) * (wz ? fw : 1 - fw);
                  acc += wt * at(n, c, d0 + dz, h0 + hz, w0 + wz);
                }
            out.data[(size_t)(((n * C + c) * outD + od) * outH + oh) * outW + ow] = (float)acc;
          }
  return out;
}

Tensor gather(const Tensor& x, const Tensor& index, int dim) {
  if (x.ndim() != index.ndim()) throw std::runtime_error("gather: rank mismatch");
  std::vector<int64_t> outShape = index.shape;
  Tensor out(outShape);
  std::vector<int64_t> strides(x.shape.size()), istrides(index.shape.size());
  int64_t acc = 1;
  for (int i = (int)x.shape.size() - 1; i >= 0; --i) { strides[(size_t)i] = acc; acc *= x.shape[(size_t)i]; }
  acc = 1;
  for (int i = (int)index.shape.size() - 1; i >= 0; --i) { istrides[(size_t)i] = acc; acc *= index.shape[(size_t)i]; }
  for (int64_t flat = 0; flat < out.numel(); ++flat) {
    int64_t rem = flat, srcOff = 0;
    for (int i = 0; i < (int)index.shape.size(); ++i) {
      int64_t coord = rem / istrides[(size_t)i]; rem -= coord * istrides[(size_t)i];
      if (i == dim) coord = (int64_t)std::llround(index.data[(size_t)flat]);
      srcOff += coord * strides[(size_t)i];
    }
    out.data[(size_t)flat] = x.data[(size_t)srcOff];
  }
  return out;
}

Tensor scatterAdd(const Tensor& base, const Tensor& index, const Tensor& src, int dim) {
  Tensor out = base;
  // index and src share shape; src values accumulate into out at index positions.
  std::vector<int64_t> strides(out.shape.size()), istrides(index.shape.size());
  int64_t acc = 1;
  for (int i = (int)out.shape.size() - 1; i >= 0; --i) { strides[(size_t)i] = acc; acc *= out.shape[(size_t)i]; }
  acc = 1;
  for (int i = (int)index.shape.size() - 1; i >= 0; --i) { istrides[(size_t)i] = acc; acc *= index.shape[(size_t)i]; }
  for (int64_t flat = 0; flat < index.numel(); ++flat) {
    int64_t rem = flat, dstOff = 0;
    for (int i = 0; i < (int)index.shape.size(); ++i) {
      int64_t coord = rem / istrides[(size_t)i]; rem -= coord * istrides[(size_t)i];
      if (i == dim) coord = (int64_t)std::llround(index.data[(size_t)flat]);
      dstOff += coord * strides[(size_t)i];
    }
    out.data[(size_t)dstOff] += src.data[(size_t)flat];
  }
  return out;
}

Tensor sinusoidalEmbedding(float t, int dim) {
  Tensor out({1, dim});
  for (int i = 0; i < dim / 2; ++i) {
    double freq = std::exp(-std::log(10000.0) * (2 * i) / std::max(1, dim - 2));
    out.data[(size_t)(2 * i)] = (float)std::sin(t * freq);
    if (2 * i + 1 < dim) out.data[(size_t)(2 * i + 1)] = (float)std::cos(t * freq);
  }
  return out;
}

Tensor normalizeLatent(const Tensor& x, const std::vector<float>& mean, const std::vector<float>& std) {
  Tensor out = x;
  int64_t c = x.shape.size() >= 2 ? x.dim(1) : 1;  // [N,C,...]
  int64_t stride = 1;
  for (size_t i = 2; i < x.shape.size(); ++i) stride *= x.shape[i];
  for (int64_t n = 0; n < x.dim(0); ++n)
    for (int64_t ch = 0; ch < c; ++ch) {
      float m = (size_t)ch < mean.size() ? mean[(size_t)ch] : 0.f;
      float s = (size_t)ch < std.size() ? std[(size_t)ch] : 1.f;
      for (int64_t i = 0; i < stride; ++i)
        out.data[(size_t)((n * c + ch) * stride + i)] = (x.data[(size_t)((n * c + ch) * stride + i)] - m) / s;
    }
  return out;
}
Tensor denormalizeLatent(const Tensor& x, const std::vector<float>& mean, const std::vector<float>& std) {
  Tensor out = x;
  int64_t c = x.shape.size() >= 2 ? x.dim(1) : 1;
  int64_t stride = 1;
  for (size_t i = 2; i < x.shape.size(); ++i) stride *= x.shape[i];
  for (int64_t n = 0; n < x.dim(0); ++n)
    for (int64_t ch = 0; ch < c; ++ch) {
      float m = (size_t)ch < mean.size() ? mean[(size_t)ch] : 0.f;
      float s = (size_t)ch < std.size() ? std[(size_t)ch] : 1.f;
      for (int64_t i = 0; i < stride; ++i)
        out.data[(size_t)((n * c + ch) * stride + i)] = x.data[(size_t)((n * c + ch) * stride + i)] * s + m;
    }
  return out;
}

}  // namespace ops
}  // namespace trellis
