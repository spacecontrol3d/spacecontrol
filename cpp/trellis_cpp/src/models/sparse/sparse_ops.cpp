#include "trellis/sparse_ops.h"
#include "trellis/blas.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace trellis {
namespace {

uint64_t coordKey(const SparseCoord& c) {
  return ((uint64_t)(uint32_t)c[0] << 42) | ((uint64_t)(uint32_t)c[1] << 21) |
         (uint64_t)(uint32_t)c[2];
}

void checkFeatures(const SparseTensor& x) {
  if (x.feats.ndim() != 2 || x.feats.dim(0) != (int64_t)x.coords.size())
    throw std::runtime_error("sparse tensor: feats must be [points,channels] matching coords");
}

SparseTensor withFeatures(const SparseTensor& x, Tensor feats) {
  SparseTensor out = x;
  out.feats = std::move(feats);
  return out;
}

}  // namespace

SparseTensor sparseLinear(const SparseTensor& x, const Tensor& weight, const Tensor* bias) {
  checkFeatures(x);
  return withFeatures(x, ops::linear(x.feats, weight, bias));
}

SparseTensor sparseConvSubm(const SparseTensor& x, const Tensor& weight, const Tensor* bias) {
  checkFeatures(x);
  if (weight.ndim() != 5 || weight.dim(1) != weight.dim(2) || weight.dim(1) != weight.dim(3) ||
      (weight.dim(1) != 1 && weight.dim(1) != 3) || weight.dim(4) != x.feats.dim(1))
    throw std::runtime_error("sparseConvSubm: expected [OC,1/3,1/3,1/3,IC] spconv weight, got " +
                             weight.toString() + " for input " + x.feats.toString());
  const int64_t T = x.coords.size(), C = x.feats.dim(1), OC = weight.dim(0);
  const int k = (int)weight.dim(2), K = k * k * k * C;
  std::unordered_map<uint64_t, int32_t> lookup;
  lookup.reserve(x.coords.size() * 2);
  for (size_t i = 0; i < x.coords.size(); ++i) lookup[coordKey(x.coords[i])] = (int32_t)i;
  std::vector<int32_t> neighbors((size_t)T * k * k * k, -1);
  for (int64_t i = 0; i < T; ++i) {
    int ki = 0;
    for (int kd = 0; kd < k; ++kd)
      for (int kh = 0; kh < k; ++kh)
        for (int kw = 0; kw < k; ++kw) {
          const int off = k == 3 ? 1 : 0;
          SparseCoord nc{x.coords[i][0] + kd - off, x.coords[i][1] + kh - off,
                         x.coords[i][2] + kw - off};
          if (nc[0] >= 0 && nc[1] >= 0 && nc[2] >= 0) {
            auto it = lookup.find(coordKey(nc));
            if (it != lookup.end()) neighbors[(size_t)i * k * k * k + ki] = it->second;
          }
          ++ki;
        }
  }

  if (nativeBlasReady() && T > 0) {
    Tensor col({T, K});
    for (int64_t i = 0; i < T; ++i) {
      int ki = 0;
      for (int kd = 0; kd < k; ++kd)
        for (int kh = 0; kh < k; ++kh)
          for (int kw = 0; kw < k; ++kw) {
            const int32_t ni = neighbors[(size_t)i * k * k * k + ki];
            for (int64_t c = 0; c < C; ++c) {
              const size_t dst = (size_t)(i * K + ((ki * C) + c));
              col.data[dst] = ni >= 0 ? x.feats.data[(size_t)(ni * C + c)] : 0.f;
            }
            ++ki;
          }
    }
    Tensor y;
    if (nativeBlasLinear(col, weight, bias, y)) return withFeatures(x, std::move(y));
  }

  Tensor out({T, OC});
  for (int64_t i = 0; i < T; ++i) {
    for (int64_t oc = 0; oc < OC; ++oc) {
      float acc = bias ? bias->data[(size_t)oc] : 0.f;
      int ki = 0;
      for (int kd = 0; kd < k; ++kd)
        for (int kh = 0; kh < k; ++kh)
          for (int kw = 0; kw < k; ++kw) {
            const int32_t ni = neighbors[(size_t)i * k * k * k + ki];
            if (ni >= 0)
              for (int64_t c = 0; c < C; ++c) {
                const size_t wi = (size_t)((((oc * k + kd) * k + kh) * k + kw) * C + c);
                acc += x.feats.data[(size_t)(ni * C + c)] * weight.data[wi];
              }
            ++ki;
          }
      out.data[(size_t)(i * OC + oc)] = acc;
    }
  }
  return withFeatures(x, std::move(out));
}

SparseTensor sparseDownsample2(const SparseTensor& x) {
  checkFeatures(x);
  const int64_t T = x.coords.size(), C = x.feats.dim(1);
  std::vector<SparseCoord> down(T);
  std::vector<int32_t> order(T);
  for (int64_t i = 0; i < T; ++i) {
    down[(size_t)i] = {x.coords[i][0] / 2, x.coords[i][1] / 2, x.coords[i][2] / 2};
    order[(size_t)i] = (int32_t)i;
  }
  std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return down[a] < down[b]; });
  auto cache = std::make_shared<SparseDownsampleCache>();
  cache->originalCoords = x.coords;
  cache->originalResolution = x.resolution;
  cache->inverse.assign(T, -1);
  SparseTensor out;
  out.resolution = std::max(1, x.resolution / 2);
  out.downsampleCache = cache;
  int32_t group = -1;
  SparseCoord previous{-1, -1, -1};
  for (int32_t original : order) {
    if (group < 0 || down[original] != previous) {
      ++group;
      previous = down[original];
      out.coords.push_back(previous);
    }
    cache->inverse[original] = group;
  }
  // Accumulate in a second pass so each original feature contributes to its
  // downsampled coordinate exactly once.
  std::vector<double> sums;
  std::vector<int32_t> counts;
  sums.assign((size_t)(group + 1) * C, 0.0);
  counts.assign(group + 1, 0);
  for (int64_t i = 0; i < T; ++i) {
    const int32_t g = cache->inverse[i];
    ++counts[g];
    for (int64_t c = 0; c < C; ++c) sums[(size_t)g * C + c] += x.feats.data[(size_t)(i * C + c)];
  }
  out.feats = Tensor({group + 1, C});
  for (int32_t g = 0; g <= group; ++g)
    for (int64_t c = 0; c < C; ++c)
      // Upstream SparseDownsample uses scatter_reduce's default
      // include_self=True on a zero-initialized tensor.  PyTorch therefore
      // includes that zero in the mean denominator (count + 1).
      out.feats.data[(size_t)(g * C + c)] =
          (float)(sums[(size_t)g * C + c] / (counts[g] + 1));
  return out;
}

SparseTensor sparseUpsample2(const SparseTensor& x) {
  checkFeatures(x);
  if (!x.downsampleCache) throw std::runtime_error("sparseUpsample2: missing downsample cache");
  const auto& cache = *x.downsampleCache;
  if (cache.inverse.size() != cache.originalCoords.size())
    throw std::runtime_error("sparseUpsample2: invalid cache");
  const int64_t C = x.feats.dim(1), T = cache.originalCoords.size();
  SparseTensor out = x;
  out.coords = cache.originalCoords;
  out.resolution = cache.originalResolution;
  out.feats = Tensor({T, C});
  for (int64_t i = 0; i < T; ++i) {
    const int32_t g = cache.inverse[i];
    if (g < 0 || g >= x.feats.dim(0)) throw std::runtime_error("sparseUpsample2: inverse index out of range");
    for (int64_t c = 0; c < C; ++c)
      out.feats.data[(size_t)(i * C + c)] = x.feats.data[(size_t)(g * C + c)];
  }
  return out;
}

Tensor sparseRmsNormHeads(const Tensor& x, const Tensor& gamma, int heads, int headDim) {
  if (x.ndim() != 2 || x.dim(1) != heads * headDim || gamma.numel() != (int64_t)heads * headDim)
    throw std::runtime_error("sparseRmsNormHeads: invalid shape");
  const int64_t T = x.dim(0), D = x.dim(1);
  Tensor out(x.shape);
  const double scale = std::sqrt((double)headDim);
  for (int64_t i = 0; i < T; ++i)
    for (int h = 0; h < heads; ++h) {
      double norm = 0.0;
      for (int d = 0; d < headDim; ++d) {
        const float v = x.data[(size_t)(i * D + h * headDim + d)];
        norm += (double)v * v;
      }
      norm = std::sqrt(norm);
      const double denom = std::max(norm, 1e-12);
      for (int d = 0; d < headDim; ++d) {
        const size_t off = (size_t)(i * D + h * headDim + d);
        out.data[off] = (float)((double)x.data[off] / denom * gamma.data[(size_t)(h * headDim + d)] * scale);
      }
    }
  return out;
}

Tensor sparseGeluTanh(const Tensor& x) {
  Tensor out(x.shape);
  const float c = 0.7978845608028654f;
  for (size_t i = 0; i < x.data.size(); ++i) {
    const float v = x.data[i];
    out.data[i] = 0.5f * v * (1.f + std::tanh(c * (v + 0.044715f * v * v * v)));
  }
  return out;
}

Tensor sparseFullAttention(const Tensor& q, const Tensor& k, const Tensor& v, int heads) {
  if (heads <= 0 || q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2 || q.dim(1) != k.dim(1) ||
      q.dim(1) != v.dim(1) || k.dim(0) != v.dim(0) || q.dim(1) % heads != 0 || k.dim(0) <= 0)
    throw std::runtime_error("sparseFullAttention: invalid shapes");
  const int64_t L = q.dim(0), Lk = k.dim(0), D = q.dim(1);
  const int headDim = (int)(D / heads);
  const float scale = 1.f / std::sqrt((float)headDim);
  Tensor out(q.shape);
  if (L == 0) return out;

  if (nativeBlasReady()) {
    bool ok = true;
    for (int h = 0; h < heads && ok; ++h) {
      Tensor qh({L, headDim}), khT({headDim, Lk}), vh({Lk, headDim});
      for (int64_t i = 0; i < L; ++i)
        for (int d = 0; d < headDim; ++d)
          qh.data[(size_t)(i * headDim + d)] = q.data[(size_t)(i * D + h * headDim + d)];
      for (int64_t j = 0; j < Lk; ++j)
        for (int d = 0; d < headDim; ++d) {
          khT.data[(size_t)(d * Lk + j)] = k.data[(size_t)(j * D + h * headDim + d)];
          vh.data[(size_t)(j * headDim + d)] = v.data[(size_t)(j * D + h * headDim + d)];
        }
      Tensor scores, attended;
      if (!nativeBlasMatmul(qh, khT, scores)) { ok = false; break; }
      for (int64_t i = 0; i < L; ++i) {
        float* row = scores.data.data() + i * Lk;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < Lk; ++j) { row[j] *= scale; maximum = std::max(maximum, row[j]); }
        float sum = 0.f;
        for (int64_t j = 0; j < Lk; ++j) { row[j] = std::exp(row[j] - maximum); sum += row[j]; }
        for (int64_t j = 0; j < Lk; ++j) row[j] /= sum;
      }
      if (!nativeBlasMatmul(scores, vh, attended)) { ok = false; break; }
      for (int64_t i = 0; i < L; ++i)
        for (int d = 0; d < headDim; ++d)
          out.data[(size_t)(i * D + h * headDim + d)] = attended.data[(size_t)(i * headDim + d)];
    }
    if (ok) return out;
    out = Tensor(q.shape);
  }

  std::vector<float> scores((size_t)Lk);
  for (int h = 0; h < heads; ++h)
    for (int64_t i = 0; i < L; ++i) {
      float maximum = -std::numeric_limits<float>::infinity();
      for (int64_t j = 0; j < Lk; ++j) {
        float dot = 0.f;
        for (int d = 0; d < headDim; ++d)
          dot += q.data[(size_t)(i * D + h * headDim + d)] * k.data[(size_t)(j * D + h * headDim + d)];
        scores[j] = dot * scale;
        maximum = std::max(maximum, scores[j]);
      }
      float sum = 0.f;
      for (int64_t j = 0; j < Lk; ++j) { scores[j] = std::exp(scores[j] - maximum); sum += scores[j]; }
      for (int64_t j = 0; j < Lk; ++j) scores[j] /= sum;
      for (int d = 0; d < headDim; ++d) {
        float acc = 0.f;
        for (int64_t j = 0; j < Lk; ++j)
          acc += scores[j] * v.data[(size_t)(j * D + h * headDim + d)];
        out.data[(size_t)(i * D + h * headDim + d)] = acc;
      }
    }
  return out;
}

Tensor sparseWindowedAttention(const Tensor& q, const Tensor& k, const Tensor& v,
                               const std::vector<SparseCoord>& coords, int heads,
                               int windowSize, int shift) {
  if (q.ndim() != 2 || q.shape != k.shape || q.shape != v.shape ||
      coords.size() != (size_t)q.dim(0) || windowSize <= 0)
    throw std::runtime_error("sparseWindowedAttention: invalid shapes");
  const int64_t T = q.dim(0), C = q.dim(1);
  if (T == 0) return Tensor(q.shape);
  std::vector<SparseCoord> shifted = coords;
  std::array<int64_t, 3> maximum{0, 0, 0};
  for (auto& c : shifted) {
    for (int d = 0; d < 3; ++d) {
      c[d] += shift;
      if (c[d] < 0) throw std::runtime_error("sparseWindowedAttention: negative shifted coordinate");
      maximum[d] = std::max<int64_t>(maximum[d], c[d]);
    }
  }
  std::array<int64_t, 3> windows{};
  for (int d = 0; d < 3; ++d) windows[d] = (maximum[d] + 1 + windowSize - 1) / windowSize;
  const int64_t offsets[3] = {windows[1] * windows[2], windows[2], 1};
  struct Item { int64_t key; int32_t original; };
  std::vector<Item> items;
  items.reserve(T);
  for (int64_t i = 0; i < T; ++i) {
    const int64_t key = ((int64_t)(shifted[i][0] / windowSize) * offsets[0] +
                         (int64_t)(shifted[i][1] / windowSize) * offsets[1] +
                         (int64_t)(shifted[i][2] / windowSize) * offsets[2]);
    items.push_back({key, (int32_t)i});
  }
  std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
    return a.key != b.key ? a.key < b.key : a.original < b.original;
  });
  Tensor sq({T, C}), sk({T, C}), sv({T, C});
  for (int64_t i = 0; i < T; ++i) {
    const int32_t original = items[i].original;
    for (int64_t c = 0; c < C; ++c) {
      sq.data[(size_t)(i * C + c)] = q.data[(size_t)(original * C + c)];
      sk.data[(size_t)(i * C + c)] = k.data[(size_t)(original * C + c)];
      sv.data[(size_t)(i * C + c)] = v.data[(size_t)(original * C + c)];
    }
  }
  Tensor out({T, C});
  int64_t begin = 0;
  while (begin < T) {
    int64_t end = begin + 1;
    while (end < T && items[end].key == items[begin].key) ++end;
    const int64_t len = end - begin;
    Tensor qg({len, C}), kg({len, C}), vg({len, C});
    for (int64_t i = 0; i < len; ++i)
      for (int64_t c = 0; c < C; ++c) {
        qg.data[(size_t)(i * C + c)] = sq.data[(size_t)((begin + i) * C + c)];
        kg.data[(size_t)(i * C + c)] = sk.data[(size_t)((begin + i) * C + c)];
        vg.data[(size_t)(i * C + c)] = sv.data[(size_t)((begin + i) * C + c)];
      }
    Tensor attended = sparseFullAttention(qg, kg, vg, heads);
    for (int64_t i = 0; i < len; ++i) {
      const int32_t original = items[begin + i].original;
      for (int64_t c = 0; c < C; ++c)
        out.data[(size_t)(original * C + c)] = attended.data[(size_t)(i * C + c)];
    }
    begin = end;
  }
  return out;
}

Tensor absolutePositionEmbedding(const std::vector<SparseCoord>& coords, int channels) {
  if (channels <= 0) throw std::runtime_error("absolutePositionEmbedding: invalid channels");
  const int freqDim = channels / 3 / 2;
  Tensor out({(int64_t)coords.size(), channels});
  if (freqDim <= 0) return out;  // upstream pads an empty sinusoidal embedding with zeros
  for (size_t i = 0; i < coords.size(); ++i)
    for (int d = 0; d < 3; ++d)
      for (int f = 0; f < freqDim; ++f) {
        const double freq = 1.0 / std::pow(10000.0, (double)f / (double)freqDim);
        const double arg = coords[i][d] * freq;
        const size_t base = (size_t)i * channels + d * 2 * freqDim + f;
        out.data[base] = (float)std::sin(arg);
        out.data[base + freqDim] = (float)std::cos(arg);
      }
  return out;
}

}  // namespace trellis
