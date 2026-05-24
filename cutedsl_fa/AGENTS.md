# cutedsl_fa/ — Standalone CuteDSL FA2 Project

## Status (2026-05-22)

### Working
- `fa2_kernel.py` — 599 lines, parameterized (hd=64/128, causal/non-causal)
- Compiles via `cute.compile() + export_to_c()` to SM120 native SASS
- Kernel characteristics: 246 regs, 256 max threads — legitimate MMA kernel
- **Init chain fixed**: `cuda_init(CUlibrary *)` not `cuda_init(void)`
- `cuda_load(&lib)`, `load_to_device(&lib, 0)` work after init
- Kernel handle correctly populated in BSS slot

### Blocked
- `cutlass___call__` / TVM FFI argument ABI — 30+ parameter struct layout, needs reverse-engineering
- Cannot launch kernel via the exports from `export_to_c()` yet

## Build Recipe (Kernel Compilation)

```bash
cd /data/fwsr/glm-asr/Infer-engine/cutedsl_fa
source /data/fwsr/glm-asr/GLM-ASR/venv/bin/activate
python3 fa2_kernel.py
# → fa2_enc_varlen_fwd.o (119KB)
# → fa2_dec_varlen_fwd.o (187KB)
```

## Build Recipe (Test Binary with Working Init)

```bash
# 1. Globalize the kernel BSS symbol (local → global)
objcopy --globalize-symbol=kernels_kernel_cutlass_kernel___main__FlashAttention2VarlenSm80_object_at__tensorptrbf16gmemalign16oi64i641_tensorptrbf16gmemalign16oi64i641_tensorptrbf16gmemalign16oi64i641_tensorptrbf16gmemalig_0 \
  fa2_enc_varlen_fwd.o fa2_patch.o

# 2. Rename cuda_dialect_init_library_once in static lib (avoid conflict)
CUTLASS_LIB=.../nvidia_cutlass_dsl/lib
mkdir patched_lib && cd patched_lib
ar x $CUTLASS_LIB/libcuda_dialect_runtime_static.a
for f in *.o; do
  objcopy --redefine-sym "cuda_dialect_init_library_once=cuda_dialect_init_ORIG" "$f" "p_$f"
done
ar r ../libpatched.a p_*.o

# 3. Write our override (calls cuda_init with correct CUlibrary* arg)
# → override_init.c (provided in this directory)

# 4. Link test binary
gcc -O2 -o test test.c override_init.o fa2_patch.o \
  -I/usr/local/cuda-12.8/include \
  libpatched.a libtvm_ffi.so \
  -lcuda -lcudart -ldl -lm
```

## Key Discovery: cuda_init Signature Bug

`export_to_c()` generates `cuda_init` with no prototype. It actually takes `(CUlibrary *)`:

```c
// WRONG (was causing hang):
extern void cuda_init(void);
cuda_init();  // %rdi = garbage → cuLibraryLoadData corrupt

// CORRECT:
extern void cuda_init(CUlibrary *);
CUlibrary lib = NULL;
cuda_init(&lib);  // %rdi = &lib → library created
```

This was the ONLY bug. The CUDA driver, CUTLASS runtime, and static library are all fine.
The "hang" was just cuLibraryLoadData writing to a garbage address in %rdi.

## TVM FFI ABI (Remaining Work)

The `__tvm_ffi_fa2_enc_varlen_fwd` function validates DLTensor arguments and calls
`cuda_dialect_init_library_once`. To use it:

1. `cuda_dialect_init_library_once` must be overridden (see build recipe)
2. DLTensor dtype must be `kDLBfloat` (4), not `kDLFloat` (2)
3. Additional argument validation details still being reverse-engineered

The alternative path: call `cutlass___call__` directly after init, bypassing TVM FFI.
This requires understanding the exact kernel argument packing (tensor descriptors with
inline shape/stride arrays — ~56 bytes per 3D tensor).

## Files

| File | Purpose |
|------|---------|
| `fa2_kernel.py` | Parameterized CuTe DSL FA2 kernel (hd=64 enc + hd=128 dec) |
| `fa2_enc_varlen_fwd.o` | Compiled encoder kernel (SM120 native SASS) |
| `fa2_dec_varlen_fwd.o` | Compiled decoder kernel (SM120 native SASS) |
| `fa2_patch.o` | Encoder .o with globalized kernel slot symbol |
| `fa2_enc_fatbin.bin` | Extracted standard CUDA fatbin (98KB) |
| `fa2_enc_cubin.elf` | Extracted SM120 cubin ELF |
| `fa2_bridge.c` | C bridge (interface to flash_fwd_vllm.h) — needs init fix |
| `override_init.c` | Our cuda_dialect_init_library_once replacement |
| `libpatched3.a` | Patched static lib (renamed init symbol) |
| `patched2/` | Build artifacts for patched static library |
| `test_arg3.c` | Working init test (cuda_init + cuda_load + load_to_device) |
| `test_rawlaunch.c` | Raw cuLaunchKernel attempt (kernel handle confirmed, ABI WIP) |

## Legacy

| File | Status |
|------|--------|
| `fa_sm80_*.o` | Old SM80 kernels (working but 19-24% slower than vLLM FA2) |
| `fa2_bridge.so` | Initial bridge attempt (dlopen path, init not fixed yet) |
| `test_fa2.c` | Initial test (dlopen bridge, async init) |
| `*.bin` | Reference test data for correctness verification |
