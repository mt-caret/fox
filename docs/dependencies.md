# Native dependencies

[OpenXLA](../vendor/openxla) is the only Git submodule. It owns the
[dependency versions](https://github.com/openxla/xla/blob/25f63e49ed7293224653c586f8542d587f1db061/MODULE.bazel), archive checksums,
patches and Bazel rules. For example, the
[LLVM rule](https://github.com/openxla/xla/blob/25f63e49ed7293224653c586f8542d587f1db061/third_party/llvm/workspace.bzl) specifies
a source revision and four patches. Bazel's
[archive rule](https://github.com/openxla/xla/blob/25f63e49ed7293224653c586f8542d587f1db061/third_party/repo.bzl) verifies and unpacks
the sources, applies the listed patches and links in build files. Keeping a
second set of submodules for these libraries would duplicate the pins.

## What takes up space

These are approximate unpacked sizes from the Linux x86-64 preparation
workspaces. The amounts transferred over the network depend on compression
and cache contents. Some repositories supply build tools or metadata only.

| Inputs | Unpacked size | Purpose |
| --- | ---: | --- |
| LLVM 22 toolchain | 12.2 GB | Host Clang compiler, linker and tools |
| LLVM project sources | 2.5 GB | LLVM and MLIR components compiled into XLA |
| Other CPU inputs | 1 GB | Libraries, Python, Linux sysroot and Bazel rules |
| Additional CUDA inputs | 9.5 GB | GPU compiler dependencies, headers and runtime libraries |

The two LLVM inputs serve different purposes. A local Clang installation can
replace the host compiler. XLA still builds its pinned LLVM and MLIR sources.
The default uses the upstream toolchain so all builds use the same compiler.

## Library inventory

- Compiler and tensor libraries include StableHLO, Shardy, Eigen, oneDNN,
  XNNPACK, Slinky, DUCC and ml_dtypes.
- CPU support includes cpuinfo, hwloc and Highway.
- C++ utilities and serialization include Abseil, Protobuf, gRPC, BoringSSL, RE2,
  JSONcpp, Riegeli, FarmHash and HighwayHash.
- Compression dependencies include zlib, Zstandard, Brotli, Snappy and XZ.
- Tooling includes Bazel, the Linux sysroot, Python 3.11, GoogleTest, Bazel
  Skylib, rules_cc, rules_python, rules_ml_toolchain and their dependencies.
- CUDA adds the CUDA toolkit, CCCL, cuBLAS, cuDNN and its frontend, cuFFT,
  cuRAND, cuSOLVER, cuSPARSE, CUPTI, NVRTC, NVTX, nvJitLink, Triton, CUDA
  Tile, TensorIR, RAFT, RMM, RAPIDS Logger, fmt, spdlog, FlatBuffers,
  and related support code. The plugin loads the pinned NCCL 2
  runtime for multi-GPU collectives through the CUDA launcher environment.

Inspect the exact inputs for a particular configuration after preparation
with `du -sh /path/to/work-dir/vendor/* | sort -hr`. Some entries are
generated Bazel configuration repositories or placeholders. Their presence
alone does not mean the final shared library links against them.
