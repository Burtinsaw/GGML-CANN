# GGML CANN Backend (Experimental)

This directory contains an experimental backend that maps GGML operations to
Huawei Ascend NPUs via the CANN (Compute Architecture for Neural Networks)
runtime. It is intended to be consumed by projects that embed GGML, such as
Ollama, when running on Ascend 310B/310B1 devices.

> **Status:** Implementation is feature-complete for the operators currently
> required by our Ollama fork, but the hardware in our OrangePi AI Pro testbed
> remains in an **Alarm** state due to an LPM sensor fault. As a result, none of
the changes below have been validated on a healthy NPU yet. All unit and
integration testing to date falls back to the CPU path.

## Highlights

- Adds a standalone `ggml-cann` static library that is built whenever the CANN
  toolkit is detected under `/usr/local/Ascend/ascend-toolkit/latest`.
- Provides wrappers for the ACLNN operator surface used by the GGML compute
  graph (matmul, softmax, layer norm, group norm, etc.).
- Implements CPU fallbacks for operators that are still missing from current
  ACLNN drops (notably RMSNorm and ROPE) so higher-level code can continue to
  run without crashing.
- Extends the root `CMakeLists.txt` to install the resulting library and capture
  the Ascend runtime dependencies via `RUNTIME_DEPENDENCIES`.

## Build Instructions

1. Install the Ascend CANN toolkit (>= 7.3.7) under the default `/usr/local`
   prefix.
2. Configure your GGML consumer (e.g. Ollama) with CMake as usual. The build
   system now auto-detects the toolkit and compiles `ggml-cann`.
3. Use `LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/lib64` (or add
   it via your system loader configuration) when running the final binary.

## Known Limitations

- Missing operators: some GGML ops are still routed through CPU fallbacks until
  Huawei releases the corresponding ACLNN kernels.
- Tensor alignment: Ascend allocators occasionally return buffers with relaxed
  alignment. We currently warn and proceed instead of aborting when this is
  detected while sharing buffers with GGML CPU backends.
- **Hardware Validation:** The OrangePi AI Pro 20T board we use for
development shows persistent `0x80E3A203` LPM faults, so the NPU cannot be
scheduled. All testing was therefore restricted to CPU fallbacks.

## Test Environment

- **Board:** OrangePi AI Pro 20T running openEuler 22.03
- **CPU:** Quad-core aarch64 (reported by `lscpu`: 4 cores @ 96 BogoMIPS)
- **Firmware:Ascend310B-firmware-7.3.t10.0.b528-rc(-signed-opiaipro-12t-1.6ghz-20240605.run)
- **System RAM:** 11 GiB (plus 2 GiB swap) as reported by `free -h`
- **NPU:** Ascend 310B1 (`npu-smi` health = Alarm, memory 11 577 MB, temp ≈55 °C)
- **Diagnostic Note:** `npu-smi` and `/var/log/npu/slog` record recurring
  `PowerDrvStormHandle 32] Get soc power failed` with fault codes `0x80E3A203 /
  0x10E3A203`, preventing queue submission. MindSpore `context.set_context(...,
  device_target='Ascend')` also aborts with an Ascend runtime import failure
  once the fault is raised.

## Next Steps

- Re-run the operator test matrix on a healthy Ascend device once the RMA
  process for the faulty board is complete.
- Tighten error handling and add unit tests that exercise failure paths for each
  ACLNN call.
- Upstream missing operator implementations (or replace fallbacks with native
  kernels) as new ACLNN releases become available.
