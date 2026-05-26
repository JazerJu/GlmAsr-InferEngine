# pyright: reportGeneralTypeIssues=false, reportArgumentType=false, reportAttributeAccessIssue=false, reportIndexIssue=false, reportMissingTypeArgument=false
#
# Microbench static SM120 TMA kernel configurations. CuTe DSL needs JIT
# functions to live in a real source file, so keep variants explicit here.

import argparse
import math

import torch
import cutlass
import cutlass.cute as cute
from cutlass import Float32

from cutedsl_fa.fa_tma import FlashAttentionForwardSm120TMAOptimized, to_cute_tensor, _current_stream


def _call_tma(
    mQ,
    mK,
    mV,
    mO,
    softmax_scale,
    stream,
    tile_m: int,
    tile_n: int,
    num_stages: int,
    use_tma_Q: bool,
):
    FlashAttentionForwardSm120TMAOptimized(
        cutlass.BFloat16,
        64,
        64,
        qhead_per_kvhead=1,
        is_causal=False,
        is_local=False,
        pack_gqa=False,
        tile_m=tile_m,
        tile_n=tile_n,
        num_stages=num_stages,
        num_threads=160,
        use_tma_Q=use_tma_Q,
    )(mQ, mK, mV, mO, None, softmax_scale, None, None, None, None, None, None, None, None, None, None, stream)


@cute.jit
def tma_m64_n64_s1_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 64, 64, 1, False)


@cute.jit
def tma_m64_n64_s2_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 64, 64, 2, False)


@cute.jit
def tma_m64_n128_s1_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 64, 128, 1, False)


@cute.jit
def tma_m64_n128_s2_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 64, 128, 2, False)


@cute.jit
def tma_m128_n64_s1_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 128, 64, 1, False)


@cute.jit
def tma_m128_n64_s2_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 128, 64, 2, False)


@cute.jit
def tma_m128_n128_s1_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 128, 128, 1, False)


@cute.jit
def tma_m128_n128_s2_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 128, 128, 2, False)


@cute.jit
def tma_m128_n128_s3_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 128, 128, 3, False)


@cute.jit
def tma_m128_n128_s1_q1(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 128, 128, 1, True)


@cute.jit
def tma_m128_n128_s2_q1(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 128, 128, 2, True)


@cute.jit
def tma_m256_n64_s1_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 256, 64, 1, False)


@cute.jit
def tma_m256_n64_s2_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 256, 64, 2, False)


@cute.jit
def tma_m256_n128_s1_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 256, 128, 1, False)


@cute.jit
def tma_m256_n128_s2_q0(mQ, mK, mV, mO, softmax_scale: Float32, stream):
    _call_tma(mQ, mK, mV, mO, softmax_scale, stream, 256, 128, 2, False)


VARIANTS = [
    tma_m64_n64_s1_q0,
    tma_m64_n64_s2_q0,
    tma_m64_n128_s1_q0,
    tma_m64_n128_s2_q0,
    tma_m128_n64_s1_q0,
    tma_m128_n64_s2_q0,
    tma_m128_n128_s1_q0,
    tma_m128_n128_s2_q0,
    tma_m128_n128_s3_q0,
    tma_m128_n128_s1_q1,
    tma_m128_n128_s2_q1,
    tma_m256_n64_s1_q0,
    tma_m256_n64_s2_q0,
    tma_m256_n128_s1_q0,
    tma_m256_n128_s2_q0,
]


def bench(compiled, q, k, v, o, scale, stream, warmup, iters):
    cq, ck, cv, co = to_cute_tensor(q), to_cute_tensor(k), to_cute_tensor(v), to_cute_tensor(o)
    for _ in range(warmup):
        compiled(cq, ck, cv, co, Float32(scale), stream)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        compiled(cq, ck, cv, co, Float32(scale), stream)
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--seqlen", type=int, default=1499)
    ap.add_argument("--heads", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--variant", default="")
    args = ap.parse_args()

    q = torch.randn((args.batch, args.seqlen, args.heads, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    o = torch.empty_like(q)
    scale = 1.0 / math.sqrt(64.0)
    stream = _current_stream()
    print(f"shape={args.batch}x{args.seqlen}x{args.heads}x64")
    print("variant,ms,status")
    variants = VARIANTS
    if args.variant:
        variants = [fn for fn in VARIANTS if fn.__name__ == args.variant]
        if not variants:
            raise SystemExit(f"unknown variant: {args.variant}")
    for fn in variants:
        try:
            compiled = cute.compile(
                fn,
                to_cute_tensor(q),
                to_cute_tensor(k),
                to_cute_tensor(v),
                to_cute_tensor(o),
                Float32(scale),
                stream,
                options="--gpu-arch sm_120 --enable-tvm-ffi",
            )
            ms = bench(compiled, q, k, v, o, scale, stream, args.warmup, args.iters)
            print(f"{fn.__name__},{ms:.4f},ok")
        except Exception as exc:
            print(f"{fn.__name__},nan,{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
