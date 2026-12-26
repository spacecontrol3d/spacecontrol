// trellis-gui: C++ HTTP server + HTML/JS client (plan section 4 fallback;
// no Python runtime, browser is only a client). Features: text prompt,
// superquadric editor (shape/scale sliders -> scpr CSV -> spatial control),
// t0 slider, Generate, progress/log view, GLB download.
//   trellis-gui [--port 8765] [--weights DIR] [--tokenizer DIR] [--demo]
#include "trellis/http_server.h"
#include "trellis/json.h"
#include "trellis/pipeline.h"
#include "trellis/vulkan_backend.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {
const char* kHtml = R"HTML(<!doctype html>
<html><head><meta charset="utf-8"><title>TRELLIS C++ GUI</title>
<style>body{font-family:sans-serif;max-width:860px;margin:2em auto}label{display:block;margin:.6em 0}input,select{width:100%}button{padding:.6em 1.2em}#log{background:#111;color:#0f0;padding:1em;height:180px;overflow:auto;white-space:pre-wrap}</style>
</head><body>
<h1>TRELLIS (C++ runtime)</h1>
<label>Text prompt <input id="prompt" value="a red wooden chair"></label>
<label>Steps <input id="steps" type="number" value="4"></label>
<label>CFG strength <input id="cfg" type="number" step="0.1" value="7.5"></label>
<label>t0 (spatial control) <input id="t0" type="range" min="0" max="0.9" step="0.05" value="0"></label>
<label>Superquadrics (id, scale xyz, e1, e2, translation xyz) -- one per line
<textarea id="prims" rows="4">0, 0.4, 0.4, 0.4, 2.0, 2.0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1</textarea></label>
<label>Shape e1 <input id="e1" type="range" min="0.5" max="6" step="0.1" value="2"></label>
<label>Scale <input id="scale" type="range" min="0.1" max="1" step="0.05" value="0.4"></label>
<button id="gen">Generate</button> <a id="dl" href="/output.glb" download>Download GLB</a>
<div id="log"></div>
<script>
document.getElementById('gen').onclick = async () => {
  const log = document.getElementById('log');
  log.textContent = 'Generating...';
  const body = { text: prompt.value, steps: +steps.value, cfg: +cfg.value, t0: +t0.value,
                 primitives: prims.value };
  const r = await fetch('/generate', {method:'POST', headers:{'Content-Type':'application/json'},
                                      body: JSON.stringify(body)});
  const j = await r.json();
  log.textContent = JSON.stringify(j, null, 2);
};
</script></body></html>)HTML";

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
}  // namespace

int main(int argc, char** argv) {
  int port = 8765;
  std::string weightsDir, tokenizerDir, pipelineJson;
  bool demo = true;  // GUI defaults to demo config for responsiveness
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
    else if (a == "--weights" && i + 1 < argc) weightsDir = argv[++i];
    else if (a == "--tokenizer" && i + 1 < argc) tokenizerDir = argv[++i];
    else if (a == "--pipeline" && i + 1 < argc) pipelineJson = argv[++i];
    else if (a == "--full") demo = false;
    else if (a == "--help") { std::cout << "trellis-gui [--port N] [--weights DIR] [--tokenizer DIR] [--pipeline FILE] [--full]\n"; return 0; }
  }
  std::string lastLog;
  trellis::HttpServer server("127.0.0.1", port);
  auto handler = [&](const trellis::HttpRequest& req, std::string* ct, int* status) -> std::string {
    if (req.method == "GET" && req.path == "/") { *ct = "text/html"; return kHtml; }
    if (req.method == "GET" && req.path == "/health") return "{\"status\":\"ok\"}";
    if (req.method == "GET" && req.path == "/output.glb") {
      *ct = "model/gltf-binary";
      std::string data = readFile("gui_output.glb");
      if (data.empty()) { *status = 404; return "{\"error\":\"no output yet\"}"; }
      return data;
    }
    if (req.method == "GET" && req.path == "/devices") {
      trellis::VulkanBackend backend;
      std::string out = "[";
      bool first = true;
      for (auto& d : backend.enumerate()) {
        if (!first) out += ",";
        first = false;
        out += "{\"ordinal\":" + std::to_string(d.ordinal) + ",\"name\":\"" + d.name + "\"}";
      }
      return out + "]";
    }
    if (req.method == "POST" && req.path == "/generate") {
      trellis::Json body;
      std::string err;
      if (!trellis::parseJson(req.body, body, &err)) { *status = 400; return "{\"error\":\"bad json\"}"; }
      trellis::PipelineOptions opts;
      opts.text = body.getString("text", "");
      opts.demo = demo;
      opts.ssSteps = (int)body.getInt("steps", demo ? 4 : 25);
      opts.slatSteps = opts.ssSteps;
      opts.cfgStrength = (float)body.getNum("cfg", 7.5);
      opts.t0 = (float)body.getNum("t0", 0.0);
      opts.weightsDir = weightsDir;
      opts.tokenizerDir = tokenizerDir;
      opts.pipelineJson = pipelineJson;
      opts.outputPath = "gui_output.glb";
      std::string prims = body.getString("primitives", "");
      if (!prims.empty() && opts.t0 > 0.f) {
        std::ofstream csv("gui_control.csv");
        csv << prims << "\n";
        csv.close();
        opts.controlCsv = "gui_control.csv";
      }
      opts.log = [&](const std::string& m) { lastLog = m; std::cout << "[gui] " << m << "\n"; };
      auto stats = trellis::runPipeline(opts);
      trellis::Json resp;
      resp.set("ok", trellis::Json(stats.ok));
      resp.set("message", trellis::Json(stats.message));
      resp.set("vertices", trellis::Json(stats.vertices));
      resp.set("triangles", trellis::Json(stats.triangles));
      resp.set("syntheticWeights", trellis::Json(stats.syntheticWeights));
      resp.set("download", trellis::Json("/output.glb"));
      if (!stats.ok) *status = 500;
      return trellis::dumpJson(resp, true);
    }
    *status = 404;
    return "{\"error\":\"not found\"}";
  };
  return server.serve(handler, [] { return false; }) ? 0 : 1;
}
