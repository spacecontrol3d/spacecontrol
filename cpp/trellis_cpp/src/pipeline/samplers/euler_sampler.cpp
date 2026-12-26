#include "trellis/euler_sampler.h"
#include <stdexcept>

namespace trellis {

std::vector<float> EulerGuidanceIntervalSampler::timeGrid(int steps, float rescaleT) {
  std::vector<float> seq;
  for (int i = 0; i <= steps; ++i) {
    float t = 1.f - (float)i / (float)steps;  // linspace(1, 0, steps+1)
    seq.push_back(rescaleT * t / (1.f + (rescaleT - 1.f) * t));
  }
  return seq;
}

void EulerGuidanceIntervalSampler::vToXstartEps(const Tensor& x, float t, float sigmaMin,
                                                const Tensor& v, Tensor& x0, Tensor& eps) {
  if (x.shape != v.shape) throw std::runtime_error("vToXstartEps: shape mismatch");
  x0 = Tensor(x.shape);
  eps = Tensor(x.shape);
  float sigma = sigmaMin + (1.f - sigmaMin) * t;
  for (size_t i = 0; i < x.data.size(); ++i) {
    eps.data[i] = (1.f - t) * v.data[i] + x.data[i];
    x0.data[i] = (1.f - sigmaMin) * x.data[i] - sigma * v.data[i];
  }
}

SampleResult EulerGuidanceIntervalSampler::sample(const VelocityFn& model, const Tensor& noise,
                                                  const Tensor& cond, const Tensor& negCond,
                                                  const SamplerParams& params, const Tensor* control,
                                                  float t0) const {
  if (params.steps <= 0) throw std::runtime_error("sampler: steps must be positive");
  auto grid = timeGrid(params.steps, params.rescaleT);
  Tensor sample = noise;
  if (control) {
    if (control->shape != noise.shape) throw std::runtime_error("sampler: control shape mismatch");
    for (size_t i = 0; i < sample.data.size(); ++i)
      sample.data[i] = noise.data[i] * t0 + control->data[i] * (1.f - t0);
  }
  SampleResult ret;
  for (int i = 0; i < params.steps; ++i) {
    float t = grid[(size_t)i], tPrev = grid[(size_t)i + 1];
    if (control && t > t0) continue;  // SpaceControl: skip steps above t0
    Tensor predV;
    if (t >= params.cfgIntervalLo && t <= params.cfgIntervalHi) {
      Tensor vCond = model(sample, t, cond);
      Tensor vNeg = model(sample, t, negCond);
      predV = Tensor(sample.shape);
      for (size_t j = 0; j < sample.data.size(); ++j)
        predV.data[j] = (1.f + params.cfgStrength) * vCond.data[j] - params.cfgStrength * vNeg.data[j];
    } else {
      predV = model(sample, t, cond);
    }
    Tensor x0, eps;
    vToXstartEps(sample, t, sigmaMin_, predV, x0, eps);
    Tensor next(sample.shape);
    for (size_t j = 0; j < sample.data.size(); ++j)
      next.data[j] = sample.data[j] - (t - tPrev) * predV.data[j];
    sample = next;
    ret.predXT.push_back(sample);
    ret.predX0.push_back(std::move(x0));
  }
  ret.samples = sample;
  return ret;
}

}  // namespace trellis
