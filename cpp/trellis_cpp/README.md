# trellis_cpp — C++ TRELLIS / CLIP runtime

This directory contains a C++17 text-to-3D runtime with separate **strict
real-checkpoint** and **explicit synthetic-demo** modes.  Python is not used
at inference time.  The real text path executes CLIP/tokenizer, SS flow,
SS decoder, slat flow, slat mesh decoder, sparse FlexiCubes extraction, and
GLB output using external weights.

## Build and test

```bash
./build.sh          # trellis-cli.exe, trellis-gui.exe, test_trellis.exe
./build.sh test     # build and run the complete test suite
# or:
cmake -S . -B build/cmake -G Ninja && cmake --build build/cmake -j4
```

The host build uses MSYS2 ucrt64 g++ and Vulkan SDK headers.  Vulkan is
loaded dynamically; no import library is required.  The CPU implementation
is the reference path.  Optional OpenBLAS acceleration can be selected with
`--blas FILE` or `TRELLIS_OPENBLAS`.

## Real text-to-3D

```bash
./trellis-cli.exe \
  --text "a pelican" \
  --weights ./weights \
  --tokenizer ./weights/clip \
  --pipeline ./assets/pipeline.json \
  --out ./build/pelican_real.glb
```

`--weights` implies real mode.  `--real`/`--real-weights` also selects it,
but still requires `--weights DIR`.  The tokenizer directory must contain
`vocab.json` and `merges.txt`.  Checkpoint files are discovered recursively
under the published `text_xlarge`/`image_large`/`clip` layout; ambiguous or
missing files are errors.  Incomplete/truncated payloads, duplicate tensor
names across roles, missing/mismatched required tensors, and unsupported
tensor dtypes are rejected rather than replaced with synthetic values.

The manifest's default sampler settings are 25 steps for each flow stage,
CFG strength 7.5, CFG interval `[0.5, 0.95]`, and `rescale_t=3`.  For a small
real smoke run, `--steps 5` overrides both stages.  The final asset and its
exact command/log are recorded in `docs/REAL_RUN.md` and
`assets/PROVENANCE.md`.

Real output uses the mesh decoder's decoded RGB attributes as glTF
`COLOR_0` vertex colors.  It does **not** claim xatlas parametrization or
upstream multiview texture baking.  The synthetic demo retains its separate
marching-tetrahedra/texture-atlas path.

## Synthetic demo (explicit only)

```bash
./trellis-cli.exe --text "a red wooden chair" --demo --out out.glb
```

`--demo` is synthetic-only and cannot be combined with `--weights` or
`--real`.  With neither real weights nor `--demo`, the CLI now returns an
error instead of silently generating synthetic output.  Demo output is a
shape/IO smoke test, never evidence of real TRELLIS generation.

## Checkpoint inspection

```bash
./trellis-cli.exe --inspect-weights FILE.safetensors
./trellis-cli.exe --ss-flow-check FILE --ss-flow-config FILE.json
./trellis-cli.exe --slat-flow-check FILE --slat-flow-config FILE.json
./trellis-cli.exe --ss-dec-check FILE --ss-dec-config FILE.json
./trellis-cli.exe --mesh-dec-check FILE --mesh-dec-config FILE.json
```

These commands validate names/shapes from headers without reading tensor
payloads.  A successful metadata check is not, by itself, an inference test.

## Backend and supported scope

- CPU fp32 reference operations and optional native OpenBLAS GEMM.
- Vulkan dynamic loader, device enumeration/selection, and a parity-tested
  **matmul kernel only**.  Full-pipeline Vulkan execution is not claimed.
- Real text conditioning is implemented.  Real image conditioning and
  Gaussian/radiance-field representations are not implemented.
- FP32 computation is not bit-identical to the upstream FP16/CUDA path.
- No Python, spconv, flash-attn, xatlas, or CUDA runtime is required for the
  C++ inference path.  Python scripts under `tests/data` are development-
  time oracle generators only.

See `docs/SUPPORTED.md`, `docs/ARCHITECTURE.md`, `docs/REAL_RUN.md`, and
`assets/PROVENANCE.md` for the detailed status, limitations, weights, and
backend provenance.
