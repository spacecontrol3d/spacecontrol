#pragma once
// FlowEulerGuidanceIntervalSampler -- exact port of
// trellis/pipelines/samplers/flow_euler.py (+ guidance-interval mixin):
// rescaled t-sequence, Euler update x <- x - (t - t_prev) * v, CFG only
// inside cfg_interval, and the SpaceControl `t0` control blend
// (sample = noise*t0 + control*(1-t0), skipping steps with t > t0).
#include "trellis/config.h"
#include "trellis/tensor.h"
#include <functional>
#include <vector>

namespace trellis {

// Velocity model: given noisy x at time t (t in [0,1]) and conditioning,
// return predicted velocity v with the same shape as x.
using VelocityFn = std::function<Tensor(const Tensor& x, float t, const Tensor& cond)>;

struct SampleResult {
  Tensor samples;
  std::vector<Tensor> predXT;
  std::vector<Tensor> predX0;
};

class EulerGuidanceIntervalSampler {
 public:
  explicit EulerGuidanceIntervalSampler(float sigmaMin = 1e-5f) : sigmaMin_(sigmaMin) {}

  // v -> (x_0, eps) conversions from the Python reference.
  static void vToXstartEps(const Tensor& x, float t, float sigmaMin, const Tensor& v,
                           Tensor& x0, Tensor& eps);

  SampleResult sample(const VelocityFn& model, const Tensor& noise, const Tensor& cond,
                      const Tensor& negCond, const SamplerParams& params,
                      const Tensor* control = nullptr, float t0 = 0.f) const;
  // Rescaled time grid (linspace(1,0,steps+1) then rescale_t transform).
  static std::vector<float> timeGrid(int steps, float rescaleT);

 private:
  float sigmaMin_;
};

}  // namespace trellis
