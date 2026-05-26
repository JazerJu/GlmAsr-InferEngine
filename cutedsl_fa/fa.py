# pyright: reportGeneralTypeIssues=false, reportArgumentType=false, reportAttributeAccessIssue=false, reportIndexIssue=false, reportInvalidTypeArguments=false, reportMissingTypeArgument=false, reportOperatorIssue=false, reportCallIssue=false, reportOptionalSubscript=false, reportUninitializedInstanceVariable=false
#
# SM120-local FlashAttention entry point.
#
# This file intentionally preserves the narrow ABI used by fa2_bridge.c:
#   Q, K, V, O, softmax_scale, max_seqlen, num_seqs, cu_seqlens, stream
# and exports the same fa2_enc_varlen_fwd / fa2_dec_varlen_fwd object symbols.
#
# It starts from the verified SM120 cp.async kernel in fa2_kernel.py, with the
# vLLM SM120 TMA implementation used as the design reference for future work:
# - 128-bit aligned gmem loads via explicit stride assumptions
# - SM120-specific K/V staged pipeline and TMA hooks can be added here without
#   destabilizing the current committed baseline.

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Union

import torch
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
from cutlass import Float32, Int32
from cutlass.cute.nvgpu import cpasync, warp, warpgroup
from cutlass.cute.runtime import from_dlpack
from cutlass.pipeline import Agent, CooperativeGroup, PipelineTmaAsync, PipelineUserType, make_pipeline_state
from cutlass.utils import LayoutEnum
from quack import layout_utils


TILE_N = 128
LOG2_E = math.log2(math.e)
OUT_DIR = Path("/data/fwsr/glm-asr/Infer-engine/cutedsl_fa")


def to_cute_tensor(t: torch.Tensor) -> cute.Tensor:
    return from_dlpack(t, enable_tvm_ffi=True, assumed_align=16).mark_layout_dynamic()


def assume_strides_128b_aligned(t: cute.Tensor):
    divby = 128 // t.element_type.width
    strides = tuple(cute.assume(s, divby=divby) for s in t.stride[:-1])
    return (*strides, t.stride[-1])


def assume_tensor_128b_aligned(t: cute.Tensor) -> cute.Tensor:
    return cute.make_tensor(t.iterator, cute.make_layout(t.shape, stride=assume_strides_128b_aligned(t)))


class FlashAttention2VarlenSm80:
    def __init__(
        self,
        head_dim: int,
        is_causal: bool,
        num_warps: int,
        tile_m: int = 64,
        tile_n: int = TILE_N,
        use_tma_kv: bool = False,
    ):
        self.head_dim = head_dim
        self.head_dim_padded = ((head_dim + 31) // 32) * 32
        # This SM120-local entry is specialized for GLM-ASR's exact head dims
        # (encoder 64, decoder 128), so column predicates are compiled out.
        assert self.head_dim == self.head_dim_padded
        self.is_causal = is_causal
        self.num_warps = num_warps
        self.num_tma_stages = 2
        self.num_producer_warps = 1 if use_tma_kv else 0
        self.num_threads = (num_warps + self.num_producer_warps) * 32
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.use_tma_kv = use_tma_kv
        self.dtype = cutlass.BFloat16

    def _make_acc_tensor_mn_view(self, acc: cute.Tensor) -> cute.Tensor:
        acc_layout_col_major = cute.make_layout(acc.layout.shape)
        acc_layout_mn = cute.make_layout(
            (
                (acc_layout_col_major.shape[0][1], acc_layout_col_major.shape[1]),
                (acc_layout_col_major.shape[0][0], acc_layout_col_major.shape[2]),
            ),
            stride=(
                (acc_layout_col_major.stride[0][1], acc_layout_col_major.stride[1]),
                (acc_layout_col_major.stride[0][0], acc_layout_col_major.stride[2]),
            ),
        )
        acc_layout_mn = cute.composition(acc.layout, acc_layout_mn)
        return cute.make_tensor(acc.iterator, acc_layout_mn)

    def _threadquad_reduce(self, val: cutlass.Float32, op):
        val = op(val, cute.arch.shuffle_sync_bfly(val, offset=2, mask=-1, mask_and_clamp=31))
        val = op(val, cute.arch.shuffle_sync_bfly(val, offset=1, mask=-1, mask_and_clamp=31))
        return val

    def _threadquad_reduce_max(self, val: cutlass.Float32) -> cutlass.Float32:
        return self._threadquad_reduce(val, lambda x, y: cute.arch.fmax(x, y))

    def _threadquad_reduce_sum(self, val: cutlass.Float32) -> cutlass.Float32:
        return self._threadquad_reduce(val, lambda x, y: x + y)

    @cute.jit
    def normalize_softmax(self, acc_O: cute.Tensor, row_sum: cute.Tensor):
        acc_O_mn = self._make_acc_tensor_mn_view(acc_O)
        for r in cutlass.range_constexpr(cute.size(row_sum)):
            row_sum[r] = self._threadquad_reduce_sum(row_sum[r])
            acc_O_mn_row_is_zero_or_nan = row_sum[r] == 0.0 or row_sum[r] != row_sum[r]
            scale = 1.0 if acc_O_mn_row_is_zero_or_nan else cute.arch.rcp_approx(row_sum[r])
            acc_O_mn[r, None] = acc_O_mn[r, None].load() * scale

    def _make_smem_layouts(self):
        def _make_tma_smem_layout(shape):
            smem_layout_atom = warpgroup.make_smem_layout_atom(
                sm90_utils_basic.get_smem_layout_atom(
                    LayoutEnum.ROW_MAJOR,
                    self.dtype,
                    shape[1],
                ),
                self.dtype,
            )
            return cute.tile_to_shape(smem_layout_atom, cute.append(shape, self.num_tma_stages), (0, 1, 2))

        smem_k_block_size = 64 if self.head_dim_padded % 64 == 0 else 32
        swizzle_bits = 3 if smem_k_block_size == 64 else 2
        sQ_layout_atom = cute.make_composed_layout(
            cute.make_swizzle(swizzle_bits, 3, 3),
            0,
            cute.make_layout((8, smem_k_block_size), stride=(smem_k_block_size, 1)),
        )
        sQ_layout = cute.tile_to_shape(sQ_layout_atom, (self.tile_m, self.head_dim_padded), (0, 1))
        if self.use_tma_kv:
            sK_layout = _make_tma_smem_layout((self.tile_n, self.head_dim_padded))
            sV_layout = _make_tma_smem_layout((self.tile_n, self.head_dim_padded))
        else:
            sK_layout = cute.tile_to_shape(sQ_layout_atom, (self.tile_n, self.head_dim_padded), (0, 1))
            sV_layout = cute.tile_to_shape(sQ_layout_atom, (self.tile_n, self.head_dim_padded), (0, 1))
        sO_layout = sQ_layout
        return sQ_layout_atom, sQ_layout, sK_layout, sV_layout, sO_layout

    def _make_gmem_tiled_copies(self, sQ_layout_atom):
        universal_copy_bits = 128
        async_copy_elems = universal_copy_bits // self.dtype.width
        atom_async_copy = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
            self.dtype,
            num_bits_per_copy=universal_copy_bits,
        )
        atom_universal_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dtype,
            num_bits_per_copy=universal_copy_bits,
        )
        t_shape_dim_1 = sQ_layout_atom.outer.shape[1] // async_copy_elems
        copy_threads = self.num_warps * 32
        t_layout = cute.make_ordered_layout(
            (copy_threads // t_shape_dim_1, t_shape_dim_1),
            order=(1, 0),
        )
        v_layout = cute.make_layout((1, async_copy_elems))
        return (
            cute.make_tiled_copy_tv(atom_async_copy, t_layout, v_layout),
            cute.make_tiled_copy_tv(atom_universal_copy, t_layout, v_layout),
        )

    def _make_tiled_mma(self):
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            (self.num_warps, 1, 1),
            permutation_mnk=(self.num_warps * 16, 16, 16),
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        softmax_scale: Float32,
        max_seqlen: Int32,
        num_seqs: Int32,
        mCuSeqlens: cute.Tensor,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(not (mQ.element_type == mK.element_type == mV.element_type == mO.element_type)):
            raise TypeError("All tensors must have the same dtype")
        if cutlass.const_expr(mQ.element_type != cutlass.BFloat16):
            raise TypeError("This kernel is BF16-only")
        mQ = assume_tensor_128b_aligned(mQ)
        mK = assume_tensor_128b_aligned(mK)
        mV = assume_tensor_128b_aligned(mV)
        mO = assume_tensor_128b_aligned(mO)

        sQ_layout_atom, sQ_layout, sK_layout, sV_layout, sO_layout = self._make_smem_layouts()
        gmem_tiled_copy_QKV, gmem_tiled_copy_O = self._make_gmem_tiled_copies(sQ_layout_atom)
        tiled_mma = self._make_tiled_mma()
        tma_atom_K, tma_tensor_K = None, mK
        tma_atom_V, tma_tensor_V = None, mV
        if cutlass.const_expr(self.use_tma_kv):
            mK_tma = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[0, 2, 1]))
            mV_tma = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[0, 2, 1]))
            tma_copy_KV = cpasync.CopyBulkTensorTileG2SOp()
            tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
                tma_copy_KV,
                mK_tma,
                sK_layout,
                (self.tile_n, self.head_dim_padded),
            )
            tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
                tma_copy_KV,
                mV_tma,
                sV_layout,
                (self.tile_n, self.head_dim_padded),
            )

        if cutlass.const_expr(self.use_tma_kv):
            @cute.struct
            class SharedStorage:
                mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2 * self.num_tma_stages]
                sQ: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sQ_layout)], 1024]
                sK: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sK_layout)], 1024]
        else:
            @cute.struct
            class SharedStorage:
                sQ: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sQ_layout)], 1024]
                sK: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sK_layout)], 1024]
                sV: cute.struct.Align[cute.struct.MemRange[self.dtype, cute.cosize(sV_layout)], 1024]

        grid_dim = (cute.ceil_div(max_seqlen, self.tile_m), num_seqs, cute.size(mQ.shape[1]))
        self.kernel(
            mQ,
            mK,
            mV,
            mO,
            mCuSeqlens,
            Float32(softmax_scale * LOG2_E),
            sQ_layout,
            sK_layout,
            sV_layout,
            sO_layout,
            gmem_tiled_copy_QKV,
            gmem_tiled_copy_O,
            tma_atom_K,
            tma_tensor_K,
            tma_atom_V,
            tma_tensor_V,
            tiled_mma,
            SharedStorage,
        ).launch(
            grid=grid_dim,
            block=[self.num_threads, 1, 1],
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mCuSeqlens: cute.Tensor,
        softmax_scale_log2: Float32,
        sQ_layout: cute.ComposedLayout,
        sK_layout: Union[cute.Layout, cute.ComposedLayout],
        sV_layout: Union[cute.Layout, cute.ComposedLayout],
        sO_layout: cute.ComposedLayout,
        gmem_tiled_copy_QKV: cute.TiledCopy,
        gmem_tiled_copy_O: cute.TiledCopy,
        tma_atom_K: Optional[cute.CopyAtom],
        tma_tensor_K: cute.Tensor,
        tma_atom_V: Optional[cute.CopyAtom],
        tma_tensor_V: cute.Tensor,
        tiled_mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        copy_tidx = tidx
        if cutlass.const_expr(self.use_tma_kv):
            copy_tidx = (tidx + (self.num_warps - 1) * 32) % (self.num_warps * 32)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        m_block, seq_idx, q_head = cute.arch.block_idx()

        q_start = mCuSeqlens[seq_idx]
        q_end = mCuSeqlens[seq_idx + 1]
        seqlen_q = q_end - q_start
        if m_block * self.tile_m < seqlen_q:
            num_q_heads = cute.size(mQ.shape[1])
            num_kv_heads = cute.size(mK.shape[1])
            qhead_per_kvhead = num_q_heads // num_kv_heads
            kv_head = q_head // qhead_per_kvhead

            n_block_max = cute.ceil_div(seqlen_q, self.tile_n)
            if self.is_causal:
                n_block_max = min(cute.ceil_div((m_block + 1) * self.tile_m, self.tile_n), n_block_max)
            n_block = n_block_max - 1

            q_seq = cute.domain_offset((q_start, 0), mQ[None, q_head, None])
            k_seq = cute.domain_offset((q_start, 0), mK[None, kv_head, None])
            v_seq = cute.domain_offset((q_start, 0), mV[None, kv_head, None])
            o_seq = cute.domain_offset((q_start, 0), mO[None, q_head, None])

            gQ = cute.local_tile(q_seq, (self.tile_m, self.head_dim_padded), (m_block, 0))
            gK = cute.local_tile(k_seq, (self.tile_n, self.head_dim_padded), (None, 0))
            gV = cute.local_tile(v_seq, (self.tile_n, self.head_dim_padded), (None, 0))

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)
            mbar_ptr = None
            if cutlass.const_expr(self.use_tma_kv):
                mbar_ptr = storage.mbar_ptr.data_ptr()
            sQ = storage.sQ.get_tensor(sQ_layout)
            sK = storage.sK.get_tensor(sK_layout)
            if cutlass.const_expr(self.use_tma_kv):
                sV = storage.sK.get_tensor(sV_layout)
            else:
                sV = storage.sV.get_tensor(sV_layout)
            if cutlass.const_expr(self.use_tma_kv):
                sK_tma = sK
                sV_tma = sV
                sVt_tma = layout_utils.transpose_view(sV_tma)
                sK = sK_tma[None, None, 0]
                sV = sV_tma[None, None, 0]
            if cutlass.const_expr(self.use_tma_kv):
                sVt = sVt_tma[None, None, 0]
            else:
                sVt = cute.composition(
                    sV,
                    cute.make_layout((self.head_dim_padded, self.tile_n), stride=(self.tile_n, 1)),
                )

            gmem_thr_copy_QKV = gmem_tiled_copy_QKV.get_slice(copy_tidx)
            tQgQ = gmem_thr_copy_QKV.partition_S(gQ)
            tQsQ = gmem_thr_copy_QKV.partition_D(sQ)
            tKgK = gmem_thr_copy_QKV.partition_S(gK)
            tKsK = gmem_thr_copy_QKV.partition_D(sK)
            tVgV = gmem_thr_copy_QKV.partition_S(gV)
            tVsV = gmem_thr_copy_QKV.partition_D(sV)
            if cutlass.const_expr(self.use_tma_kv):
                k_tma_seq = cute.domain_offset((q_start, 0), tma_tensor_K[None, None, kv_head])
                v_tma_seq = cute.domain_offset((q_start, 0), tma_tensor_V[None, None, kv_head])
                gK_tma = cute.local_tile(k_tma_seq, (self.tile_n, self.head_dim_padded), (None, 0))
                gV_tma = cute.local_tile(v_tma_seq, (self.tile_n, self.head_dim_padded), (None, 0))
                tKsK_tma, tKgK_tma = cpasync.tma_partition(
                    tma_atom_K,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sK_tma, 0, 2),
                    cute.group_modes(gK_tma, 0, 2),
                )
                tVsV_tma, tVgV_tma = cpasync.tma_partition(
                    tma_atom_V,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sV_tma, 0, 2),
                    cute.group_modes(gV_tma, 0, 2),
                )

            thr_mma = tiled_mma.get_slice(copy_tidx)
            tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
            tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sK))
            tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt))
            acc_shape_O = thr_mma.partition_shape_C((self.tile_m, self.head_dim_padded))
            acc_O = cute.make_fragment(acc_shape_O, Float32)
            acc_O.fill(0.0)

            smem_copy_atom_Q = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                self.dtype,
            )
            smem_copy_atom_K = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
                self.dtype,
            )
            smem_copy_atom_V = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
                self.dtype,
            )
            smem_tiled_copy_Q = cute.make_tiled_copy_A(smem_copy_atom_Q, tiled_mma)
            smem_tiled_copy_K = cute.make_tiled_copy_B(smem_copy_atom_K, tiled_mma)
            smem_tiled_copy_V = cute.make_tiled_copy_B(smem_copy_atom_V, tiled_mma)
            smem_thr_copy_Q = smem_tiled_copy_Q.get_slice(copy_tidx)
            smem_thr_copy_K = smem_tiled_copy_K.get_slice(copy_tidx)
            smem_thr_copy_V = smem_tiled_copy_V.get_slice(copy_tidx)
            tSsQ = smem_thr_copy_Q.partition_S(sQ)
            tSrQ_copy_view = smem_thr_copy_Q.retile(tSrQ)
            tSsK = smem_thr_copy_K.partition_S(sK)
            tSrK_copy_view = smem_thr_copy_K.retile(tSrK)
            tOsVt = smem_thr_copy_V.partition_S(sVt)
            tOrVt_copy_view = smem_thr_copy_V.retile(tOrVt)
            if cutlass.const_expr(self.use_tma_kv):
                tSsK_pipe = smem_thr_copy_K.partition_S(sK_tma)
                tOsVt_pipe = smem_thr_copy_V.partition_S(sVt_tma)

            mcQ = cute.make_identity_tensor((seqlen_q, self.head_dim_padded))
            mcKV = cute.make_identity_tensor((seqlen_q, self.head_dim_padded))
            cQ = cute.local_tile(mcQ, (self.tile_m, self.head_dim_padded), (m_block, 0))
            cKV = cute.local_tile(mcKV, (self.tile_n, self.head_dim_padded), (n_block, 0))
            tQcQ = gmem_thr_copy_QKV.partition_S(cQ)
            tKVcKV = gmem_thr_copy_QKV.partition_S(cKV)

            if cutlass.const_expr(self.use_tma_kv):
                if warp_idx >= self.num_producer_warps:
                    for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
                        if cute.elem_less(tQcQ[0, m, 0][0], seqlen_q):
                            cute.copy(gmem_tiled_copy_QKV, tQgQ[None, m, None], tQsQ[None, m, None])
                        else:
                            tQsQ[None, m, None].fill(0)
            else:
                for m in cutlass.range_constexpr(cute.size(tQsQ.shape[1])):
                    if cute.elem_less(tQcQ[0, m, 0][0], seqlen_q):
                        cute.copy(gmem_tiled_copy_QKV, tQgQ[None, m, None], tQsQ[None, m, None])
                    else:
                        tQsQ[None, m, None].fill(0)
                for n in cutlass.range_constexpr(cute.size(tKsK.shape[1])):
                    if cute.elem_less(tKVcKV[0, n, 0][0], seqlen_q):
                        cute.copy(gmem_tiled_copy_QKV, tKgK[None, n, None, n_block], tKsK[None, n, None])
                    else:
                        tKsK[None, n, None].fill(0)
            cute.arch.cp_async_commit_group()

            row_max = cute.make_fragment((acc_O.shape[0][0] * acc_O.shape[1]), Float32)
            row_sum = cute.make_fragment((acc_O.shape[0][0] * acc_O.shape[1]), Float32)
            row_max.fill(-Float32.inf)
            row_sum.fill(0.0)

            params = SimpleNamespace(
                seqlen_q=seqlen_q,
                m_block=m_block,
                n_block=n_block,
                tiled_mma=tiled_mma,
                thr_mma=thr_mma,
                tSrQ=tSrQ,
                tSrK=tSrK,
                tOrVt=tOrVt,
                acc_O=acc_O,
                gmem_tiled_copy_QKV=gmem_tiled_copy_QKV,
                tKgK=tKgK,
                tKsK=tKsK,
                tVgV=tVgV,
                tVsV=tVsV,
                tKVcKV=tKVcKV,
                tma_atom_K=tma_atom_K,
                tKgK_tma=tKgK_tma if cutlass.const_expr(self.use_tma_kv) else None,
                tKsK_tma=tKsK_tma if cutlass.const_expr(self.use_tma_kv) else None,
                tma_atom_V=tma_atom_V,
                tVgV_tma=tVgV_tma if cutlass.const_expr(self.use_tma_kv) else None,
                tVsV_tma=tVsV_tma if cutlass.const_expr(self.use_tma_kv) else None,
                mbar_ptr=mbar_ptr,
                tma_k_bytes=cute.size_in_bytes(self.dtype, sK.layout) if cutlass.const_expr(self.use_tma_kv) else 0,
                tma_v_bytes=cute.size_in_bytes(self.dtype, sV.layout) if cutlass.const_expr(self.use_tma_kv) else 0,
                smem_tiled_copy_Q=smem_tiled_copy_Q,
                smem_tiled_copy_K=smem_tiled_copy_K,
                smem_tiled_copy_V=smem_tiled_copy_V,
                tSsQ=tSsQ,
                tSrQ_copy_view=tSrQ_copy_view,
                tSsK=tSsK,
                tSsK_pipe=tSsK_pipe if cutlass.const_expr(self.use_tma_kv) else None,
                tSrK_copy_view=tSrK_copy_view,
                tOsVt=tOsVt,
                tOsVt_pipe=tOsVt_pipe if cutlass.const_expr(self.use_tma_kv) else None,
                tOrVt_copy_view=tOrVt_copy_view,
                row_max=row_max,
                row_sum=row_sum,
                softmax_scale_log2=softmax_scale_log2,
            )

            if cutlass.const_expr(self.use_tma_kv):
                self.compute_tma_pipeline(params, n_block_max, warp_idx)
            else:
                mask_steps = cute.ceil_div(self.tile_m, self.tile_n) if self.is_causal else 1
                for n_tile in cutlass.range_constexpr(mask_steps):
                    n_block = n_block_max - n_tile - 1
                    params.n_block = n_block
                    if (not self.is_causal) or n_block >= 0:
                        self.compute_one_n_block(params, is_first_n_block=(n_tile == 0), in_mask_steps=True)
                for n_tile in range(mask_steps, n_block_max, 1):
                    n_block = n_block_max - n_tile - 1
                    params.n_block = n_block
                    self.compute_one_n_block(params, is_first_n_block=False, in_mask_steps=(True if self.is_causal else False))

            if cutlass.const_expr(not self.use_tma_kv):
                self.normalize_softmax(acc_O, row_sum)
            elif warp_idx >= self.num_producer_warps:
                self.normalize_softmax(acc_O, row_sum)

            rO = cute.make_fragment_like(acc_O, self.dtype)
            rO.store(acc_O.load().to(self.dtype))
            sO = cute.make_tensor(sQ.iterator, sO_layout)
            smem_copy_atom_O = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.dtype)
            smem_tiled_copy_O = cute.make_tiled_copy_C(smem_copy_atom_O, tiled_mma)
            smem_thr_copy_O = smem_tiled_copy_O.get_slice(copy_tidx)
            taccOrO = smem_thr_copy_O.retile(rO)
            taccOsO = smem_thr_copy_O.partition_D(sO)
            if cutlass.const_expr(self.use_tma_kv):
                if warp_idx >= self.num_producer_warps:
                    cute.copy(smem_copy_atom_O, taccOrO, taccOsO)
            else:
                cute.copy(smem_copy_atom_O, taccOrO, taccOsO)

            gO = cute.local_tile(o_seq, (self.tile_m, self.head_dim_padded), (m_block, 0))
            gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(copy_tidx)
            tOsO = gmem_thr_copy_O.partition_S(sO)
            tOgO = gmem_thr_copy_O.partition_D(gO)
            tOrO = cute.make_fragment_like(tOgO, self.dtype)
            cute.arch.barrier()
            if cutlass.const_expr(self.use_tma_kv):
                if warp_idx >= self.num_producer_warps:
                    cute.copy(gmem_tiled_copy_O, tOsO, tOrO)
            else:
                cute.copy(gmem_tiled_copy_O, tOsO, tOrO)

            cO = cute.local_tile(cute.make_identity_tensor((seqlen_q, self.head_dim_padded)), (self.tile_m, self.head_dim_padded), (m_block, 0))
            tOcO = gmem_thr_copy_O.partition_D(cO)
            if cutlass.const_expr(self.use_tma_kv):
                if warp_idx >= self.num_producer_warps:
                    for rest_m in cutlass.range_constexpr(cute.size(tOgO.shape[1])):
                        if cute.elem_less(tOcO[0, rest_m, 0][0], seqlen_q):
                            cute.copy(gmem_tiled_copy_O, tOrO[None, rest_m, None], tOgO[None, rest_m, None])
            else:
                for rest_m in cutlass.range_constexpr(cute.size(tOgO.shape[1])):
                    if cute.elem_less(tOcO[0, rest_m, 0][0], seqlen_q):
                        cute.copy(gmem_tiled_copy_O, tOrO[None, rest_m, None], tOgO[None, rest_m, None])

    @cute.jit
    def load_tma_partitioned(
        self,
        tma_atom: cute.CopyAtom,
        tXgX_tma: cute.Tensor,
        tXsX_tma: cute.Tensor,
        n_block: Int32,
        stage: Int32,
        tma_bar_ptr: cutlass.Pointer,
    ):
        cute.copy(
            tma_atom,
            tXgX_tma[None, n_block],
            tXsX_tma[None, stage],
            tma_bar_ptr=tma_bar_ptr,
        )

    @cute.jit
    def compute_tma_pipeline(self, params: SimpleNamespace, n_block_max: Int32, warp_idx: Int32):
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        producer_group = CooperativeGroup(Agent.Thread)
        consumer_group = CooperativeGroup(Agent.Thread, self.num_warps)
        pipeline_K = PipelineTmaAsync.create(
            num_stages=self.num_tma_stages,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=params.tma_k_bytes,
            barrier_storage=params.mbar_ptr,
            defer_sync=True,
        )
        pipeline_V = PipelineTmaAsync.create(
            num_stages=self.num_tma_stages,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=params.tma_v_bytes,
            barrier_storage=params.mbar_ptr,
            defer_sync=False,
        )

        if warp_idx < self.num_producer_warps:
            producer_state_kv = make_pipeline_state(PipelineUserType.Producer, self.num_tma_stages)
            for n_tile in cutlass.range(n_block_max):
                n_block_to_load = n_block_max - 1 - n_tile
                pipeline_K.producer_acquire(producer_state_kv)
                self.load_tma_partitioned(
                    params.tma_atom_K,
                    params.tKgK_tma,
                    params.tKsK_tma,
                    n_block_to_load,
                    producer_state_kv.index,
                    pipeline_K.producer_get_barrier(producer_state_kv),
                )
                pipeline_K.producer_commit(producer_state_kv)
                producer_state_kv.advance()

                pipeline_V.producer_acquire(producer_state_kv)
                self.load_tma_partitioned(
                    params.tma_atom_V,
                    params.tVgV_tma,
                    params.tVsV_tma,
                    n_block_to_load,
                    producer_state_kv.index,
                    pipeline_V.producer_get_barrier(producer_state_kv),
                )
                pipeline_V.producer_commit(producer_state_kv)
                producer_state_kv.advance()
        else:
            consumer_state_kv = make_pipeline_state(PipelineUserType.Consumer, self.num_tma_stages)

            for k in cutlass.range_constexpr(cute.size(params.tSsQ.shape[2])):
                cute.copy(
                    params.smem_tiled_copy_Q,
                    params.tSsQ[None, None, k],
                    params.tSrQ_copy_view[None, None, k],
                )

            params.n_block = n_block_max - 1
            pipeline_K.consumer_wait(
                consumer_state_kv,
                pipeline_K.consumer_try_wait(consumer_state_kv),
            )
            stage_k = consumer_state_kv.index

            acc_shape_S = params.thr_mma.partition_shape_C((self.tile_m, self.tile_n))
            acc_S = cute.make_fragment(acc_shape_S, Float32)
            acc_S.fill(0.0)
            for k in cutlass.range_constexpr(cute.size(params.tSsQ.shape[2])):
                cute.copy(
                    params.smem_tiled_copy_K,
                    params.tSsK_pipe[None, None, k, stage_k],
                    params.tSrK_copy_view[None, None, k],
                )
                cute.gemm(
                    params.tiled_mma,
                    acc_S,
                    params.tSrQ[None, None, k],
                    params.tSrK[None, None, k],
                    acc_S,
                )

            pipeline_K.consumer_release(consumer_state_kv)
            consumer_state_kv.advance()
            v_wait_token = pipeline_V.consumer_try_wait(consumer_state_kv)

            self.softmax_rescale_O(
                params,
                acc_S,
                is_first_n_block=True,
                in_mask_steps=True,
            )

            pipeline_V.consumer_wait(consumer_state_kv, v_wait_token)
            stage_v = consumer_state_kv.index

            rP = cute.make_fragment_like(acc_S, self.dtype)
            rP.store(acc_S.load().to(self.dtype))
            rP_layout_divided = cute.logical_divide(rP.layout, (None, None, 2))
            rP_mma_view = cute.make_layout(
                (
                    (rP_layout_divided.shape[0], rP_layout_divided.shape[2][0]),
                    rP_layout_divided.shape[1],
                    rP_layout_divided.shape[2][1],
                ),
                stride=(
                    (rP_layout_divided.stride[0], rP_layout_divided.stride[2][0]),
                    rP_layout_divided.stride[1],
                    rP_layout_divided.stride[2][1],
                ),
            )
            tOrS = cute.make_tensor(rP.iterator, rP_mma_view)
            for k in cutlass.range_constexpr(cute.size(tOrS.shape[2])):
                cute.copy(
                    params.smem_tiled_copy_V,
                    params.tOsVt_pipe[None, None, k, stage_v],
                    params.tOrVt_copy_view[None, None, k],
                )
                cute.gemm(
                    params.tiled_mma,
                    params.acc_O,
                    tOrS[None, None, k],
                    params.tOrVt[None, None, k],
                    params.acc_O,
                )

            pipeline_V.consumer_release(consumer_state_kv)
            consumer_state_kv.advance()

            for n_tile in cutlass.range(n_block_max - 1):
                params.n_block = n_block_max - 2 - n_tile
                pipeline_K.consumer_wait(
                    consumer_state_kv,
                    pipeline_K.consumer_try_wait(consumer_state_kv),
                )
                stage_k = consumer_state_kv.index

                acc_shape_S = params.thr_mma.partition_shape_C((self.tile_m, self.tile_n))
                acc_S = cute.make_fragment(acc_shape_S, Float32)
                acc_S.fill(0.0)
                for k in cutlass.range_constexpr(cute.size(params.tSsQ.shape[2])):
                    cute.copy(
                        params.smem_tiled_copy_K,
                        params.tSsK_pipe[None, None, k, stage_k],
                        params.tSrK_copy_view[None, None, k],
                    )
                    cute.gemm(
                        params.tiled_mma,
                        acc_S,
                        params.tSrQ[None, None, k],
                        params.tSrK[None, None, k],
                        acc_S,
                    )

                pipeline_K.consumer_release(consumer_state_kv)
                consumer_state_kv.advance()
                v_wait_token = pipeline_V.consumer_try_wait(consumer_state_kv)

                self.softmax_rescale_O(
                    params,
                    acc_S,
                    is_first_n_block=False,
                    in_mask_steps=False,
                )

                pipeline_V.consumer_wait(consumer_state_kv, v_wait_token)
                stage_v = consumer_state_kv.index

                rP = cute.make_fragment_like(acc_S, self.dtype)
                rP.store(acc_S.load().to(self.dtype))
                rP_layout_divided = cute.logical_divide(rP.layout, (None, None, 2))
                rP_mma_view = cute.make_layout(
                    (
                        (rP_layout_divided.shape[0], rP_layout_divided.shape[2][0]),
                        rP_layout_divided.shape[1],
                        rP_layout_divided.shape[2][1],
                    ),
                    stride=(
                        (rP_layout_divided.stride[0], rP_layout_divided.stride[2][0]),
                        rP_layout_divided.stride[1],
                        rP_layout_divided.stride[2][1],
                    ),
                )
                tOrS = cute.make_tensor(rP.iterator, rP_mma_view)
                for k in cutlass.range_constexpr(cute.size(tOrS.shape[2])):
                    cute.copy(
                        params.smem_tiled_copy_V,
                        params.tOsVt_pipe[None, None, k, stage_v],
                        params.tOrVt_copy_view[None, None, k],
                    )
                    cute.gemm(
                        params.tiled_mma,
                        params.acc_O,
                        tOrS[None, None, k],
                        params.tOrVt[None, None, k],
                        params.acc_O,
                    )

                pipeline_V.consumer_release(consumer_state_kv)
                consumer_state_kv.advance()

    @cute.jit
    def load_tma_full_tile(
        self,
        tma_atom: cute.CopyAtom,
        tXgX_tma: cute.Tensor,
        tXsX_tma: cute.Tensor,
        n_block: Int32,
        mbar_ptr: cutlass.Pointer,
        tma_bytes: cutlass.Constexpr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cute.arch.barrier()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(mbar_ptr, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, tma_bytes)
        cute.arch.barrier()
        if warp_idx == 0:
            cute.copy(
                tma_atom,
                tXgX_tma[None, n_block],
                tXsX_tma[None, 0],
                tma_bar_ptr=mbar_ptr,
            )
        cute.arch.mbarrier_wait(mbar_ptr, 0)
        cute.arch.barrier()

    @cute.jit
    def compute_one_n_block(self, params: SimpleNamespace, is_first_n_block: cutlass.Constexpr, in_mask_steps: cutlass.Constexpr):
        acc_shape_S = params.thr_mma.partition_shape_C((self.tile_m, self.tile_n))
        acc_S = cute.make_fragment(acc_shape_S, Float32)
        acc_S.fill(0.0)

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if is_first_n_block:
            for n in cutlass.range_constexpr(cute.size(params.tVsV.shape[1])):
                if cute.elem_less(params.tKVcKV[0, n, 0][0], params.seqlen_q):
                    cute.copy(
                        params.gmem_tiled_copy_QKV,
                        params.tVgV[None, n, None, params.n_block],
                        params.tVsV[None, n, None],
                    )
                else:
                    params.tVsV[None, n, None].fill(0.0)
        else:
            if cutlass.const_expr(self.use_tma_kv):
                self.load_tma_full_tile(
                    params.tma_atom_V,
                    params.tVgV_tma,
                    params.tVsV_tma,
                    params.n_block,
                    params.mbar_ptr + 1,
                    params.tma_v_bytes,
                )
            else:
                cute.copy(
                    params.gmem_tiled_copy_QKV,
                    params.tVgV[None, None, None, params.n_block],
                    params.tVsV,
                )
        cute.arch.cp_async_commit_group()

        cute.copy(params.smem_tiled_copy_Q, params.tSsQ[None, None, 0], params.tSrQ_copy_view[None, None, 0])
        cute.copy(params.smem_tiled_copy_K, params.tSsK[None, None, 0], params.tSrK_copy_view[None, None, 0])
        for k in cutlass.range_constexpr(cute.size(params.tSsQ.shape[2])):
            k_next = (k + 1) % cute.size(params.tSsQ.shape[2])
            cute.copy(params.smem_tiled_copy_Q, params.tSsQ[None, None, k_next], params.tSrQ_copy_view[None, None, k_next])
            cute.copy(params.smem_tiled_copy_K, params.tSsK[None, None, k_next], params.tSrK_copy_view[None, None, k_next])
            cute.gemm(params.tiled_mma, acc_S, params.tSrQ[None, None, k], params.tSrK[None, None, k], acc_S)

        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if params.n_block > 0:
            if cutlass.const_expr(self.use_tma_kv):
                self.load_tma_full_tile(
                    params.tma_atom_K,
                    params.tKgK_tma,
                    params.tKsK_tma,
                    params.n_block - 1,
                    params.mbar_ptr,
                    params.tma_k_bytes,
                )
            else:
                cute.copy(
                    params.gmem_tiled_copy_QKV,
                    params.tKgK[None, None, None, params.n_block - 1],
                    params.tKsK,
                )
                cute.arch.cp_async_commit_group()

        self.softmax_rescale_O(params, acc_S, is_first_n_block, in_mask_steps)

        rP = cute.make_fragment_like(acc_S, self.dtype)
        rP.store(acc_S.load().to(self.dtype))
        rP_layout_divided = cute.logical_divide(rP.layout, (None, None, 2))
        rP_mma_view = cute.make_layout(
            ((rP_layout_divided.shape[0], rP_layout_divided.shape[2][0]), rP_layout_divided.shape[1], rP_layout_divided.shape[2][1]),
            stride=((rP_layout_divided.stride[0], rP_layout_divided.stride[2][0]), rP_layout_divided.stride[1], rP_layout_divided.stride[2][1]),
        )
        tOrS = cute.make_tensor(rP.iterator, rP_mma_view)
        cute.copy(params.smem_tiled_copy_V, params.tOsVt[None, None, 0], params.tOrVt_copy_view[None, None, 0])
        for k in cutlass.range_constexpr(cute.size(tOrS.shape[2])):
            k_next = (k + 1) % cute.size(tOrS.shape[2])
            cute.copy(params.smem_tiled_copy_V, params.tOsVt[None, None, k_next], params.tOrVt_copy_view[None, None, k_next])
            cute.gemm(params.tiled_mma, params.acc_O, tOrS[None, None, k], params.tOrVt[None, None, k], params.acc_O)

    @cute.jit
    def softmax_rescale_O(self, params: SimpleNamespace, acc_S: cute.Tensor, is_first_n_block: cutlass.Constexpr, in_mask_steps: cutlass.Constexpr):
        acc_S_mn = self._make_acc_tensor_mn_view(acc_S)
        if in_mask_steps:
            nrow = cute.size(acc_S_mn.shape[0])
            ncol = cute.size(acc_S_mn.shape[1])
            # MMA accumulator layout may be nested (e.g. (warps, rows_per_warp)).
            # Flat index r/c maps to wrong element in nested layout,
            # causing causal mask to corrupt non-causal positions.
            m_nested = isinstance(acc_S_mn.shape[0], tuple)
            n_nested = isinstance(acc_S_mn.shape[1], tuple)
            m_inner = acc_S_mn.shape[0][-1] if m_nested else 1
            n_inner = acc_S_mn.shape[1][-1] if n_nested else 1
            for r in cutlass.range_constexpr(nrow):
                q_row = params.m_block * self.tile_m + r
                for c in cutlass.range_constexpr(ncol):
                    kv_col = params.n_block * self.tile_n + c
                    is_inf = kv_col >= params.seqlen_q
                    if cutlass.const_expr(self.is_causal):
                        is_inf = is_inf or (kv_col > q_row)
                    if is_inf:
                        if cutlass.const_expr(m_nested and n_nested):
                            acc_S_mn[(r // m_inner, r % m_inner), (c // n_inner, c % n_inner)] = -Float32.inf
                        elif cutlass.const_expr(m_nested):
                            acc_S_mn[(r // m_inner, r % m_inner), c] = -Float32.inf
                        elif cutlass.const_expr(n_nested):
                            acc_S_mn[r, (c // n_inner, c % n_inner)] = -Float32.inf
                        else:
                            acc_S_mn[r, c] = -Float32.inf
        acc_S_mn = self._make_acc_tensor_mn_view(acc_S)
        acc_O_mn = self._make_acc_tensor_mn_view(params.acc_O)
        row_max_prev = None
        if cutlass.const_expr(not is_first_n_block):
            row_max_prev = cute.make_fragment_like(params.row_max, Float32)
            cute.basic_copy(params.row_max, row_max_prev)
        for r in cutlass.range_constexpr(cute.size(params.row_max)):
            acc_S_row = acc_S_mn[r, None].load()
            row_max_cur_row = acc_S_row.reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
            row_max_cur_row = self._threadquad_reduce_max(row_max_cur_row)
            row_max_prev_row = None
            if cutlass.const_expr(not is_first_n_block):
                row_max_prev_row = row_max_prev[r]
                row_max_cur_row = cute.arch.fmax(row_max_prev_row, row_max_cur_row)
            if cutlass.const_expr(self.is_causal):
                row_max_cur_row = 0.0 if row_max_cur_row == -Float32.inf else row_max_cur_row
            acc_S_row_exp = cute.math.exp2(
                acc_S_row * params.softmax_scale_log2 - row_max_cur_row * params.softmax_scale_log2,
                fastmath=True,
            )
            acc_S_row_sum = acc_S_row_exp.reduce(cute.ReductionOp.ADD, Float32.zero, 0)
            if cutlass.const_expr(not is_first_n_block):
                prev_minus_cur_exp = cute.math.exp2(
                    row_max_prev_row * params.softmax_scale_log2 - row_max_cur_row * params.softmax_scale_log2,
                    fastmath=True,
                )
                acc_S_row_sum = acc_S_row_sum + params.row_sum[r] * prev_minus_cur_exp
                acc_O_mn[r, None] = acc_O_mn[r, None].load() * prev_minus_cur_exp
            params.row_max[r] = row_max_cur_row
            params.row_sum[r] = acc_S_row_sum
            acc_S_mn[r, None] = acc_S_row_exp


@cute.jit
def fa2_enc_varlen_fwd(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mO: cute.Tensor,
    softmax_scale: Float32,
    max_seqlen: Int32,
    num_seqs: Int32,
    mCuSeqlens: cute.Tensor,
    stream: cuda.CUstream,
):
    FlashAttention2VarlenSm80(head_dim=64, is_causal=False, num_warps=4, tile_m=128, tile_n=64)(
        mQ, mK, mV, mO, softmax_scale, max_seqlen, num_seqs, mCuSeqlens, stream
    )


@cute.jit
def fa2_dec_varlen_fwd(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mO: cute.Tensor,
    softmax_scale: Float32,
    max_seqlen: Int32,
    num_seqs: Int32,
    mCuSeqlens: cute.Tensor,
    stream: cuda.CUstream,
):
    FlashAttention2VarlenSm80(head_dim=128, is_causal=True, num_warps=4, tile_m=128, tile_n=64)(
        mQ, mK, mV, mO, softmax_scale, max_seqlen, num_seqs, mCuSeqlens, stream
    )


def _current_stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _compile_and_export(
    fn,
    file_name: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    max_seqlen: int,
    num_seqs: int,
    cu_seqlens: torch.Tensor,
):
    compiled = cute.compile(
        fn,
        to_cute_tensor(q),
        to_cute_tensor(k),
        to_cute_tensor(v),
        to_cute_tensor(o),
        Float32(1.0 / math.sqrt(q.shape[-1])),
        Int32(max_seqlen),
        Int32(num_seqs),
        to_cute_tensor(cu_seqlens),
        _current_stream(),
        options="--gpu-arch sm_120 --enable-tvm-ffi",
    )
    compiled.export_to_c(str(OUT_DIR / f"{file_name}.o"), function_name=file_name)


def compile_exports():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to compile/export the CuTe DSL kernels")

    device = torch.device("cuda")

    enc_num_seqs = 2
    enc_cu = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
    enc_q = torch.empty((128, 20, 64), dtype=torch.bfloat16, device=device)
    enc_k = torch.empty((128, 20, 64), dtype=torch.bfloat16, device=device)
    enc_v = torch.empty((128, 20, 64), dtype=torch.bfloat16, device=device)
    enc_o = torch.empty_like(enc_q)
    _compile_and_export(
        fa2_enc_varlen_fwd,
        "fa2_enc_varlen_fwd",
        enc_q,
        enc_k,
        enc_v,
        enc_o,
        64,
        enc_num_seqs,
        enc_cu,
    )

    dec_num_seqs = 2
    dec_cu = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
    dec_q = torch.empty((128, 16, 128), dtype=torch.bfloat16, device=device)
    dec_k = torch.empty((128, 4, 128), dtype=torch.bfloat16, device=device)
    dec_v = torch.empty((128, 4, 128), dtype=torch.bfloat16, device=device)
    dec_o = torch.empty_like(dec_q)
    _compile_and_export(
        fa2_dec_varlen_fwd,
        "fa2_dec_varlen_fwd",
        dec_q,
        dec_k,
        dec_v,
        dec_o,
        64,
        dec_num_seqs,
        dec_cu,
    )


if __name__ == "__main__":
    compile_exports()
