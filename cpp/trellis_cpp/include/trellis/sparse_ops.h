#pragma once
// Coordinate-aware sparse tensor primitives used by the strict TRELLIS slat
// flow and mesh decoder ports.  Batch size is one, as in the text-to-3D CLI.
#include "trellis/tensor.h"
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace trellis {

using SparseCoord = std::array<int32_t, 3>;  // d,h,w

struct SparseDownsampleCache {
  std::vector<SparseCoord> originalCoords;
  std::vector<int32_t> inverse;  // original point -> downsampled point
  int originalResolution = 0;
};

struct SparseTensor {
  std::vector<SparseCoord> coords;
  Tensor feats;  // [numPoints,channels]
  int resolution = 0;
  std::shared_ptr<SparseDownsampleCache> downsampleCache;
};

SparseTensor sparseLinear(const SparseTensor& x, const Tensor& weight, const Tensor* bias = nullptr);
// Submanifold 3x3x3 or 1x1x1 convolution.  spconv checkpoint weights are
// [outChannels,kD,kH,kW,inChannels], which is also the GEMM column order.
SparseTensor sparseConvSubm(const SparseTensor& x, const Tensor& weight, const Tensor* bias = nullptr);
SparseTensor sparseDownsample2(const SparseTensor& x);
SparseTensor sparseUpsample2(const SparseTensor& x);

Tensor sparseRmsNormHeads(const Tensor& x, const Tensor& gamma, int heads, int headDim);
Tensor sparseGeluTanh(const Tensor& x);
// q/k/v are [points,channels], with heads contiguous in the channel axis.
Tensor sparseFullAttention(const Tensor& q, const Tensor& k, const Tensor& v, int heads);
// Swin partition: coordinates determine variable-length windows.  shift is
// added to every spatial coordinate before partition (upstream swin uses 0/4).
Tensor sparseWindowedAttention(const Tensor& q, const Tensor& k, const Tensor& v,
                               const std::vector<SparseCoord>& coords, int heads,
                               int windowSize, int shift);
Tensor absolutePositionEmbedding(const std::vector<SparseCoord>& coords, int channels);

}  // namespace trellis
