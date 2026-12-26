# Supported subset and explicit limitations

## Real CPU text-to-3D path

The strict real path is implemented for the published text checkpoints:

1. Byte-level BPE tokenizer and CLIP ViT-L/14 text tower.
2. Dense SS flow (`SparseStructureFlowModel`) and Euler/CFG-interval sampling.
3. Dense 3D-convolution SS decoder and positive-logit occupancy extraction.
4. Coordinate-aware sparse slat flow (`SLatFlowModel`), including IO residual
   blocks, downsample/upsample caches, self/cross attention, modulation, and
   latent denormalization.
5. Sparse slat mesh decoder (`SLatMeshDecoder`), including Swin/windowed
   attention, group norms, subdivision, and sparse convolutions.
6. Sparse FlexiCubes extraction with learned dual-vertex weights and decoded
   RGB/normal attributes, followed by a glTF 2.0 GLB writer.

Real loading is strict.  Missing files, incomplete downloads (including
`.incomplete` payloads), duplicate tensor names across checkpoint roles,
missing or mismatched required tensors, and unsupported dtypes are errors.
There is no real-mode synthetic fallback.  Each checkpoint role has its own
`WeightStore`, preventing names such as `blocks.0...` from colliding.

The real path currently supports text prompts only.  It rejects image
conditioning and does not silently ignore spatial-control options.

## Numerical verification

- CLIP: external-tokenizer ID comparisons against Hugging Face and a full
  external CLIP text-forward comparison (maximum absolute error `4.7e-5`).
  A causal-prefix invariance test guards against future-token leakage.
- SS flow: independent small forward fixture plus a medium multi-block,
  patchified upstream-PyTorch check.
- SS decoder: independent upstream-PyTorch forward oracle plus a medium
  multi-stage check.
- Slat flow: upstream-PyTorch CPU oracle with a real-name 66-tensor fixture,
  including downsample/upsample and transformer/residual blocks.
- Slat mesh neural output: upstream-PyTorch CPU oracle with a 44-tensor
  fixture and `[192,101]` output, before representation extraction.
- FlexiCubes: upstream-PyTorch oracles covering sparse boundary cubes,
  inactive defaults, learned weights, colors, vertices, topology, and a
  larger adjacent-ambiguous-case regression fixture.
- Demo end-to-end, strict mode separation, GLB structure, and Vulkan matmul
  parity tests.

The Python files in `tests/data` are development-time oracle generators;
they are not needed by the C++ runtime.

## Backend

- CPU fp32 reference operations are always available.
- Optional native OpenBLAS `cblas_sgemm` acceleration is available through
  `--blas` or `TRELLIS_OPENBLAS`; scalar C++ remains the fallback.
- Vulkan dynamic loading, enumeration, device selection, and matmul parity
  are implemented and tested.  **Only matmul is Vulkan-accelerated; the full
  generation pipeline is CPU-only.**

## Explicit demo-only fallbacks

The following belong to the separate `--demo` path and must not be presented
as real-model behavior:

- deterministic name-seeded synthetic weights;
- hash-tokenizer fallback when tokenizer files are absent;
- dense/demo DiT prefixes and marching-tetrahedra extraction;
- flat per-face texture-atlas baking.

No implicit no-weight synthetic fallback is allowed: use `--demo` explicitly.

## Not implemented / not claimed

- Full Vulkan generation or Vulkan execution of the other operators.
- Real image/DINOv2 conditioning or the image slat-flow checkpoint.
- Gaussian and radiance-field decoders.
- xatlas UV parametrization, pymeshfix repair, and upstream multiview texture
  baking for real output (real GLB uses decoded `COLOR_0` attributes).
- Bit-identical FP16/CUDA numerics; the C++ reference computes in fp32.
- PNG/JPEG input (the demo image reader accepts PPM only).
- Unicode command-line arguments on Windows are subject to the console ACP;
  use ASCII/UTF-8-safe input for deterministic prompts.  The required pelican
  prompt and the tested ASCII tokenizer cases match HF exactly.
- Native ImGui GUI; the GUI is a C++ HTTP server with an HTML client.

See `assets/PROVENANCE.md` for exact weight hashes and `docs/REAL_RUN.md` for
the real-run command and artifact validation.
