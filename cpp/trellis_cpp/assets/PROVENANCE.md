# Weight and backend provenance (trellis_cpp)

No model parameters are compiled into `trellis-cli.exe` or `trellis-gui.exe`.
The real pipeline reads external safetensors files and tokenizer data from
`weights/`.  The synthetic demo is a separate, explicitly selected mode and
uses no checkpoint files.

Verification date: **2026-12-26 UTC** (host clock).  SHA-256 values below were
computed from the local files, not copied from HF's Git blob metadata.  HF
uses Git blob IDs for ordinary files such as JSON/tokenizer files; those are
not SHA-256 values.

## Real checkpoints and tokenizer

| Role | HF source | Local file | Bytes | SHA-256 |
|---|---|---|---:|---|
| CLIP text encoder | `openai/clip-vit-large-patch14` | `weights/clip/model.safetensors` | 1,710,540,580 | `a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb` |
| CLIP vocabulary | same repository | `weights/clip/vocab.json` | 961,143 | `3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69` |
| CLIP BPE merges | same repository | `weights/clip/merges.txt` | 524,619 | `9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a` |
| SS flow XL | `microsoft/TRELLIS-text-xlarge` | `weights/text_xlarge/ckpts/ss_flow_txt_dit_XL_16l8_fp16.safetensors` | 1,976,327,512 | `154317b61e89f97270a1d34cfee52c1ce1d07c831f533b5c878a3a0e991dfc05` |
| SS decoder | `microsoft/TRELLIS-image-large` | `weights/image_large/ckpts/ss_dec_conv3d_16l8_fp16.safetensors` | 147,591,972 | `1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a` |
| Slat flow XL | `microsoft/TRELLIS-text-xlarge` | `weights/text_xlarge/ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.safetensors` | 2,151,142,688 | `4819e388063d58f3a7f0939836ec435fed262cd8a0565226ce8e43da1bbfa55e` |
| Slat mesh decoder | `microsoft/TRELLIS-image-large` | `weights/image_large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors` | 181,903,412 | `3e87aba94b5786407eb06d0502c1ed0885a0027a3f2b8537bfe15b0a92c01859` |

The corresponding sidecar JSON files are stored next to each checkpoint and
are required by the strict loaders.  Their local SHA-256 values are:

- SS flow: `ea7e5e823ea0dd3151c96fcbc75866ff302b0ec94a212048de9f62522ca0c0e8`
- SS decoder: `646781293f1cda74720de85d1cef50a957fb4aebd9a4bd014e454e32f2330ac5`
- Slat flow: `73aec1b1d9f6a0cc04e3234786dadec4a85895c44559714eb2fca8e1df930541`
- Slat mesh decoder: `293900795cb69cc972d1a20a4940ee12f7e007952c2ae92d128dda91b96ac317`

Licences: CLIP is distributed under the OpenAI CLIP MIT licence.  The
upstream TRELLIS/SpaceControl source is MIT-licensed; model-weight terms are
those published by the respective Hugging Face model cards and are not
re-licensed by this repository.  SpaceControl primitives are MIT-licensed
code in `cpp/spacecontrol_primitives`.

## Metadata validation performed

The strict real-name/shape maps reported:

- SS flow: **625/625** tensors.
- Slat flow: **624/624** tensors.
- SS decoder: **74/74** tensors.
- Slat mesh decoder: **120/120** tensors.

These are header/shape checks, not substitutes for forward-pass tests.  The
test suite additionally contains independent upstream-PyTorch CPU oracles
for the SS decoder, slat flow, slat mesh neural output, and FlexiCubes, plus
an independent SS-flow fixture and demo/Vulkan-matmul tests.

## Backend provenance

- Final real inference is C++-only and runs on the CPU.  The optional
  `cblas_sgemm` path uses the SciPy-bundled OpenBLAS DLL when `--blas` or
  `TRELLIS_OPENBLAS` is supplied; scalar C++ is the fallback.
- Vulkan enumeration and the Vulkan **matmul kernel** were tested on AMD
  Radeon RX 9070 XT and RX 6900 XT.  This is not evidence of full-pipeline
  Vulkan execution; no full Vulkan generation is claimed.
- No DINOv2 image encoder weights were downloaded or used for the pelican
  text run.  Gaussian and radiance-field decoders, xatlas, and the upstream
  multiview texture-baking/postprocessing stack are not used.

## Real pelican artifact (structural validation only; not production-approved)

- File: `cpp/trellis_cpp/build/pelican_real.glb`
- Bytes: 13,436,876
- SHA-256: `774de7bcab0eeecbf32ec18b5dfa6dc7f7d45b3c55aab5e5b61b6fd792371cda`
- Provenance: full 25-step `a pelican` run using the checkpoints above,
  CPU C++ inference and native OpenBLAS; see `docs/REAL_RUN.md` for the exact
  command, log, independent forward-pass comparisons, and validation metrics.
- The artifact contains decoded `COLOR_0` vertex colors, not baked textures.
