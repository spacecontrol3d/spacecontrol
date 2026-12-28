#include "trellis/blas.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace trellis {
namespace {

using SgemmFn = void (*)(int, int, int, int, int, int, float, const float*, int,
                         const float*, int, float, float*, int);
using SetThreadsFn = void (*)(int);

struct BlasState {
  void* library = nullptr;
  SgemmFn sgemm = nullptr;
  SetThreadsFn setThreads = nullptr;
  std::string path;
  int threads = 0;
  bool attempted = false;
};
BlasState g_blas;
std::mutex g_blasMutex;

void* loadLibrary(const char* name) {
#if defined(_WIN32)
  return (void*)LoadLibraryA(name);
#else
  return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}
void* getProc(void* library, const char* name) {
#if defined(_WIN32)
  return (void*)GetProcAddress((HMODULE)library, name);
#else
  return dlsym(library, name);
#endif
}

void closeLibrary(void* library) {
  if (!library) return;
#if defined(_WIN32)
  FreeLibrary((HMODULE)library);
#else
  dlclose(library);
#endif
}

bool initializeLocked(const std::string& requested, std::string* error) {
  if (g_blas.sgemm) return true;
  std::string path = requested;
  if (path.empty()) {
    const char* env = std::getenv("TRELLIS_OPENBLAS");
    if (env) path = env;
  }
  if (path.empty()) {
    if (error) *error = "native BLAS path is empty (set TRELLIS_OPENBLAS or use --blas)";
    return false;
  }
  void* library = loadLibrary(path.c_str());
  if (!library) {
    if (error) *error = "cannot load native BLAS library: " + path;
    return false;
  }
  auto sgemm = (SgemmFn)getProc(library, "cblas_sgemm");
  auto setThreads = (SetThreadsFn)getProc(library, "openblas_set_num_threads");
  // Some OpenBLAS builds use the ILP64 suffix.  We deliberately do not guess
  // its ABI: only the standard 32-bit-cblas ABI is accepted here.
  if (!sgemm) {
    closeLibrary(library);
    if (error) *error = "native BLAS library does not export cblas_sgemm: " + path;
    return false;
  }
  g_blas.library = library;
  g_blas.sgemm = sgemm;
  g_blas.setThreads = setThreads;
  g_blas.path = path;
  g_blas.attempted = true;
  int threads = 14;
  if (const char* env = std::getenv("TRELLIS_BLAS_THREADS")) {
    int parsed = std::atoi(env);
    if (parsed > 0) threads = parsed;
  } else {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc > 0) threads = (int)std::min<unsigned>(hc, 20);
  }
  g_blas.threads = threads;
  if (g_blas.setThreads) g_blas.setThreads(threads);
  return true;
}

bool dimensionsFit(int64_t m, int64_t n, int64_t k) {
  return m > 0 && n > 0 && k > 0 && m <= std::numeric_limits<int>::max() &&
         n <= std::numeric_limits<int>::max() && k <= std::numeric_limits<int>::max();
}

}  // namespace

bool initializeNativeBlas(const std::string& path, std::string* error) {
  std::lock_guard<std::mutex> lock(g_blasMutex);
  return initializeLocked(path, error);
}

bool nativeBlasReady() {
  std::lock_guard<std::mutex> lock(g_blasMutex);
  return g_blas.sgemm != nullptr;
}

std::string nativeBlasDescription() {
  std::lock_guard<std::mutex> lock(g_blasMutex);
  if (!g_blas.sgemm) return "scalar C++ CPU";
  return "native OpenBLAS cblas_sgemm (" + g_blas.path + ", threads=" + std::to_string(g_blas.threads) + ")";
}

void setNativeBlasThreads(int threads) {
  std::lock_guard<std::mutex> lock(g_blasMutex);
  if (threads <= 0) return;
  g_blas.threads = threads;
  if (g_blas.setThreads) g_blas.setThreads(threads);
}

bool nativeBlasMatmul(const Tensor& a, const Tensor& b, Tensor& out) {
  if (a.ndim() != 2 || b.ndim() != 2 || a.dim(1) != b.dim(0)) return false;
  const int64_t M = a.dim(0), K = a.dim(1), N = b.dim(1);
  if (!dimensionsFit(M, N, K)) return false;
  {
    std::lock_guard<std::mutex> lock(g_blasMutex);
    if (!g_blas.sgemm) return false;
  }
  Tensor result({M, N});
  // Row-major C = A * B, with no transposition.
  g_blas.sgemm(101, 111, 111, (int)M, (int)N, (int)K, 1.f,
               a.data.data(), (int)K, b.data.data(), (int)N, 0.f,
               result.data.data(), (int)N);
  out = std::move(result);
  return true;
}

bool nativeBlasLinear(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& out) {
  if (x.ndim() < 2 || weight.ndim() < 2) return false;
  const int64_t outDim = weight.dim(0);
  int64_t inDim = 1;
  for (int i = 1; i < weight.ndim(); ++i) inDim *= weight.dim(i);
  if (x.dim(x.ndim() - 1) != inDim) return false;
  int64_t rows = 1;
  for (int i = 0; i + 1 < x.ndim(); ++i) rows *= x.dim(i);
  if (!dimensionsFit(rows, outDim, inDim)) return false;
  {
    std::lock_guard<std::mutex> lock(g_blasMutex);
    if (!g_blas.sgemm) return false;
  }
  Tensor result;
  result.shape = x.shape;
  result.shape.back() = outDim;
  result.data.resize((size_t)(rows * outDim));
  // weight is [out,in].  Transposing it in cblas avoids a host-side copy:
  // C [rows,out] = X [rows,in] * weight^T [in,out].
  g_blas.sgemm(101, 111, 112, (int)rows, (int)outDim, (int)inDim, 1.f,
               x.data.data(), (int)inDim, weight.data.data(), (int)inDim, 0.f,
               result.data.data(), (int)outDim);
  if (bias) {
    if (bias->numel() != outDim) return false;
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < outDim; ++c)
        result.data[(size_t)(r * outDim + c)] += bias->data[(size_t)c];
  }
  out = std::move(result);
  return true;
}

}  // namespace trellis
