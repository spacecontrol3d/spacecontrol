#pragma once
// Optional native BLAS acceleration for the C++ CPU reference implementation.
// No Python interpreter or Python runtime is used.  The library is loaded
// dynamically and the scalar C++ implementation remains the fallback.
#include "trellis/tensor.h"
#include <string>

namespace trellis {

// Load a native OpenBLAS-compatible cblas_sgemm library.  Passing an empty
// path reads TRELLIS_OPENBLAS.  Returns false with a diagnostic on failure.
bool initializeNativeBlas(const std::string& path = "", std::string* error = nullptr);
bool nativeBlasReady();
std::string nativeBlasDescription();
void setNativeBlasThreads(int threads);

// These return false when BLAS is unavailable or a dimension is unsupported;
// callers then use the portable scalar implementation.
bool nativeBlasMatmul(const Tensor& a, const Tensor& b, Tensor& out);
bool nativeBlasLinear(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& out);

}  // namespace trellis
