#include "trellis/config.h"
#include <fstream>
#include <sstream>

namespace trellis {
namespace {
SamplerParams parseSampler(const Json& root, const std::string& key, const SamplerParams& dflt) {
  SamplerParams p = dflt;
  const Json* s = root.find(key);
  if (!s || !s->isObject()) return p;
  p.name = s->getString("name", p.name);
  const Json* args = s->find("args");
  if (args) p.sigmaMin = (float)args->getNum("sigma_min", p.sigmaMin);
  const Json* params = s->find("params");
  if (params) {
    p.steps = (int)params->getInt("steps", p.steps);
    p.cfgStrength = (float)params->getNum("cfg_strength", p.cfgStrength);
    p.rescaleT = (float)params->getNum("rescale_t", p.rescaleT);
    const Json* interval = params->find("cfg_interval");
    if (interval && interval->isArray() && interval->asArray().size() == 2) {
      p.cfgIntervalLo = (float)interval->asArray()[0].asNum();
      p.cfgIntervalHi = (float)interval->asArray()[1].asNum();
    }
  }
  return p;
}
}  // namespace

bool PipelineConfig::load(const std::string& path, PipelineConfig& out, std::string* error) {
  std::ifstream in(path);
  if (!in) { if (error) *error = "cannot open pipeline config: " + path; return false; }
  std::stringstream ss; ss << in.rdbuf();
  Json root; std::string jerr;
  if (!parseJson(ss.str(), root, &jerr)) { if (error) *error = "bad JSON in " + path + ": " + jerr; return false; }
  const Json* args = root.find("args");
  if (!args || !args->isObject()) { if (error) *error = "pipeline config missing \"args\""; return false; }
  out.name = root.getString("name", out.name);
  // A manifest replaces, rather than appends to, the built-in values.  In
  // particular, loading into PipelineConfig::defaults() must leave exactly
  // eight normalization entries, not sixteen.
  out.models.clear();
  out.slatMean.clear();
  out.slatStd.clear();
  const Json* models = args->find("models");
  if (models && models->isObject())
    for (auto& kv : models->asObject())
      if (kv.second.isString()) out.models[kv.first] = kv.second.asString();
  out.ssSampler = parseSampler(*args, "sparse_structure_sampler", out.ssSampler);
  out.slatSampler = parseSampler(*args, "slat_sampler", out.slatSampler);
  const Json* norm = args->find("slat_normalization");
  if (norm) {
    const Json* mean = norm->find("mean");
    const Json* std = norm->find("std");
    if (mean && mean->isArray()) for (auto& e : mean->asArray()) out.slatMean.push_back((float)e.asNum());
    if (std && std->isArray()) for (auto& e : std->asArray()) out.slatStd.push_back((float)e.asNum());
  }
  out.textCondModel = args->getString("text_cond_model", out.textCondModel);
  out.imageCondModel = args->getString("image_cond_model", out.imageCondModel);
  return true;
}

PipelineConfig PipelineConfig::defaults() {
  PipelineConfig c;
  c.models = {
      {"sparse_structure_decoder", "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"},
      {"sparse_structure_encoder", "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"},
      {"sparse_structure_flow_model", "microsoft/TRELLIS-text-xlarge/ckpts/ss_flow_txt_dit_XL_16l8_fp16"},
      {"slat_decoder_gs", "microsoft/TRELLIS-image-large/ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16"},
      {"slat_decoder_rf", "microsoft/TRELLIS-image-large/ckpts/slat_dec_rf_swin8_B_64l8r16_fp16"},
      {"slat_decoder_mesh", "microsoft/TRELLIS-image-large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16"},
      {"slat_flow_model_text", "microsoft/TRELLIS-text-xlarge/ckpts/slat_flow_txt_dit_XL_64l8p2_fp16"},
      {"slat_flow_model_image", "microsoft/TRELLIS-image-large/ckpts/slat_flow_img_dit_L_64l8p2_fp16"},
  };
  c.slatMean = {-2.1687546f, -0.00434705f, -0.13352349f, -0.08418073f, -0.52712065f,
                0.72386891f, -1.1414450f, 1.2039363f};
  c.slatStd = {2.3776507f, 2.3863783f, 2.1244180f, 2.1748552f, 2.6639447f,
               2.3711922f, 2.6217446f, 2.6845231f};
  return c;
}

}  // namespace trellis
