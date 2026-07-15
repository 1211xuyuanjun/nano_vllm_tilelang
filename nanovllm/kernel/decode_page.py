import tilelang
import tilelang.language as T
import torch

# Import utility functions
from .util import validate_tensor_match


@tilelang.jit(out_idx=[])
def decode_stage1(
    num_head,
    head_dim,
    block_k,
    num_blocks,
    max_seq_len,
    batch_size,
    num_kv_splits,
    threads,
    num_stages,
):
    """Flash Decoding Stage 1: Partial attention per KV split.

    Grid: (batch, num_head, num_kv_splits)

    Q is a single token (M=1), cannot use MMA GEMM (requires M >= 16).
    Uses manual dot product for Q @ K^T and S @ V.
    Computes in log2 space using exp2/log2.
    """

    batch = T.symbolic("batch")

    dtype = T.bfloat16
    acc_dtype = T.float32
    scale = (1.0 / head_dim) ** 0.5 * 1.44269504  # log2(e) for exp2

    @T.prim_func
    def kernel(
        q: T.Tensor([batch, num_head, head_dim], dtype=dtype),
        k_cache: T.Tensor([num_blocks, block_k, num_head, head_dim], dtype=dtype),
        v_cache: T.Tensor([num_blocks, block_k, num_head, head_dim], dtype=dtype),
        cu_seqlens_kv: T.Tensor([batch_size + 1], T.int32),
        block_table: T.Tensor([batch_size, max_seq_len // block_k], T.int32),
        glse: T.Tensor([batch, num_head, num_kv_splits], dtype=acc_dtype),
        o_partial: T.Tensor([batch, num_head, num_kv_splits, head_dim], dtype=dtype),
    ):
        with T.Kernel(batch, num_head, num_kv_splits, threads=threads) as (bx, by, bz):
            batch_id = bx
            head_id = by
            kv_split_id = bz

            q_shared = T.alloc_shared((head_dim,), dtype)
            k_shared = T.alloc_shared((block_k, head_dim), dtype)
            v_shared = T.alloc_shared((block_k, head_dim), dtype)
            o_shared = T.alloc_shared((head_dim,), dtype)
            s_shared = T.alloc_shared((block_k,), acc_dtype)

            # Manual dot product requires 2D temp buffer for reduce
            qk_temp = T.alloc_fragment((block_k, head_dim), acc_dtype)
            sv_temp = T.alloc_fragment((block_k, head_dim), acc_dtype)

            acc_s = T.alloc_fragment((block_k,), acc_dtype)
            acc_o = T.alloc_fragment((head_dim,), acc_dtype)
            # Use 1-element fragment for reduce output (tilelang requires tensor output)
            score_max = T.alloc_fragment((1,), acc_dtype)
            score_max_pre = T.alloc_fragment((1,), acc_dtype)
            score_sum = T.alloc_fragment((1,), acc_dtype)
            score_exp_frag = T.alloc_fragment((1,), acc_dtype)

            T.fill(score_max, -T.infinity(acc_dtype))
            T.fill(score_exp_frag, 0.0)
            T.clear(acc_o)
            T.copy(q[batch_id, head_id, :], q_shared)

            # FIX: use batch_id (bx) instead of bz for cu_seqlens_kv indexing
            kv_start = cu_seqlens_kv[batch_id]
            kv_len = cu_seqlens_kv[batch_id + 1] - kv_start

            # Calculate split range for this kv_split_id
            
            split_size = T.ceildiv(kv_len, num_kv_splits)
            split_start = kv_split_id * split_size
            split_end = T.if_then_else(
                kv_split_id == num_kv_splits - 1,
                kv_len,
                (kv_split_id + 1) * split_size,
            )
            split_len = split_end - split_start

            num_blocks_in_split = T.ceildiv(split_len, block_k)

            for kv_idx in T.Pipelined(num_blocks_in_split, num_stages=num_stages):
                block_offset = kv_idx * block_k
                
                for i, j in T.Parallel(block_k, head_dim):
                    kv_pos = split_start + block_offset + i
                    logical_block_idx = kv_pos // block_k
                    offset = kv_pos % block_k
                    page_idx = block_table[batch_id, logical_block_idx]
                    if block_offset + i < split_len:
                        k_shared[i, j] = k_cache[page_idx, offset, head_id, j]
                        v_shared[i, j] = v_cache[page_idx, offset, head_id, j]
                    else:
                        k_shared[i, j] = T.cast(0, dtype)
                        v_shared[i, j] = T.cast(0, dtype)

                # Compute Q @ K^T (manual dot product)
                for i, j in T.Parallel(block_k, head_dim):
                    local_pos = kv_idx * block_k + i
                    qk_temp[i, j] = T.if_then_else(
                        local_pos < split_len,
                        q_shared[j] * k_shared[i, j],
                        -T.infinity(acc_dtype),
                    )
                T.reduce_sum(qk_temp, acc_s, dim=1)

                # Online softmax
                T.copy(score_max, score_max_pre)
                T.reduce_max(acc_s, score_max, dim=0, clear=False)
                score_scale = T.exp2((score_max_pre[0] - score_max[0]) * scale)

                for i in T.Parallel(block_k):
                    acc_s[i] = T.exp2((acc_s[i] - score_max[0]) * scale)
                T.reduce_sum(acc_s, score_sum, dim=0)

                score_exp_frag[0] = score_exp_frag[0] * score_scale + score_sum[0]

                T.copy(acc_s, s_shared)

                # Scale accumulated output
                for i in T.Parallel(head_dim):
                    acc_o[i] = acc_o[i] * score_scale

                # Manual S @ V
                for i, j in T.Parallel(block_k, head_dim):
                    sv_temp[i, j] = s_shared[i] * v_shared[i, j]
                T.reduce_sum(sv_temp, acc_o, dim=0, clear=False)

            # Normalize and store partial results
            for i in T.Parallel(head_dim):
                acc_o[i] = acc_o[i] / score_exp_frag[0]

            lse = T.log2(score_exp_frag[0]) + score_max[0] * scale
            glse[batch_id, head_id, kv_split_id] = lse
            T.copy(acc_o, o_shared)
            T.copy(o_shared, o_partial[batch_id, head_id, kv_split_id, :])

    return kernel


@tilelang.jit(out_idx=[])
def decode_stage2(
    num_head,
    head_dim,
    num_kv_splits,
    threads,
):
    """Flash Decoding Stage 2: Combine partial results from all KV splits.

    Grid: (batch, num_head)
    """

    batch = T.symbolic("batch")
    dtype = T.bfloat16
    acc_dtype = T.float32

    @T.prim_func
    def kernel(
        glse: T.Tensor([batch, num_head, num_kv_splits], dtype=acc_dtype),
        o_partial: T.Tensor([batch, num_head, num_kv_splits, head_dim], dtype=dtype),
        o: T.Tensor([batch, num_head, head_dim], dtype=dtype),
    ):
        with T.Kernel(batch, num_head, threads=threads) as (bx, by):
            batch_id = bx
            head_id = by

            o_frag = T.alloc_fragment((head_dim,), dtype)
            acc_o_frag = T.alloc_fragment((head_dim,), acc_dtype)
            o_shared = T.alloc_shared((head_dim,), dtype)
            lse_frag = T.alloc_fragment((num_kv_splits,), acc_dtype)
            lse_max = T.alloc_fragment((1,), acc_dtype)
            lse_exp_frag = T.alloc_fragment((1,), acc_dtype)
            lse_log = T.alloc_fragment((1,), acc_dtype)

            T.fill(lse_max, -T.infinity(acc_dtype))
            T.fill(lse_exp_frag, 0.0)
            T.clear(acc_o_frag)
            T.copy(glse[batch_id, head_id, :], lse_frag)

            # Find global max of log-sum-exp
            T.reduce_max(lse_frag, lse_max, dim=0, clear=False)

            # Compute global log-sum-exp
            for k in T.Pipelined(num_kv_splits, num_stages=0):
                lse_exp_frag[0] = lse_exp_frag[0] + T.exp2(lse_frag[k] - lse_max[0])

            lse_log[0] = T.log2(lse_exp_frag[0]) + lse_max[0]

            # Combine partial results
            for k in T.Pipelined(num_kv_splits, num_stages=0):
                T.copy(o_partial[batch_id, head_id, k, :], o_frag)
                lse_scale = T.exp2(lse_frag[k] - lse_log[0])
                for i in T.Parallel(head_dim):
                    acc_o_frag[i] = acc_o_frag[i] + o_frag[i] * lse_scale

            T.copy(acc_o_frag, o_shared)
            T.copy(o_shared, o[batch_id, head_id, :])

    return kernel

def ref_decode_paged(q, k_cache, v_cache, cu_seqlens_kv, block_table, block_k):
    """Reference decode attention with paged KV cache.

    Args:
        q: [batch, num_head, head_dim]
        k_cache: [num_blocks, block_k, num_head, head_dim] paged K cache
        v_cache: [num_blocks, block_k, num_head, head_dim] paged V cache
        cu_seqlens_kv: [batch_size + 1] cumulative KV sequence lengths
        block_table: [batch_size, max_blocks] mapping logical to physical blocks
        block_k: number of tokens per page

    Returns:
        o: [batch, num_head, head_dim]
    """
    batch, num_head, head_dim = q.shape
    batch_size = cu_seqlens_kv.shape[0] - 1
    scale = 1.0 / (head_dim ** 0.5)

    o = torch.zeros_like(q)

    for b in range(batch_size):
        kv_len = cu_seqlens_kv[b + 1].item() - cu_seqlens_kv[b].item()

        # Get Q for this batch (scaled_dot_product_attention handles scale internally)
        q_b = q[b].float()  # [num_head, head_dim]

        # Reconstruct contiguous K/V from paged cache
        num_blocks = (kv_len + block_k - 1) // block_k
        page_indices = block_table[b, :num_blocks]
        k_b = k_cache[page_indices].float().reshape(-1, num_head, head_dim)[:kv_len]
        v_b = v_cache[page_indices].float().reshape(-1, num_head, head_dim)[:kv_len]

        # Reshape for scaled_dot_product_attention: [num_head, seq_len, head_dim]
        k_b = k_b.transpose(0, 1)  # [num_head, kv_len, head_dim]
        v_b = v_b.transpose(0, 1)  # [num_head, kv_len, head_dim]
        q_b = q_b.unsqueeze(1)     # [num_head, 1, head_dim]

        # Compute attention
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            q_b, k_b, v_b,
            is_causal=False,
        )  # [num_head, 1, head_dim]

        o[b] = attn_output.squeeze(1).to(q.dtype)

    return o


def test():
    """Test Flash Decoding kernel with precision validation."""
    torch.manual_seed(42)

    batch_size = 4
    num_head = 32
    head_dim = 64
    block_k = 16
    num_kv_splits = 7

    seqlens = [257 , 521, 384, 640]
    total_len = sum(seqlens)
    max_seq_len = max(seqlens)

    # Calculate number of blocks needed
    max_blocks_per_seq = (max_seq_len + block_k - 1) // block_k
    total_blocks = sum((s + block_k - 1) // block_k for s in seqlens)

    # Create cu_seqlens_kv
    cu_seqlens_kv = torch.zeros(batch_size + 1, dtype=torch.int32)
    for i, s in enumerate(seqlens):
        cu_seqlens_kv[i + 1] = cu_seqlens_kv[i] + s

    print(f"Flash Decoding Test:")
    print(f"  batch_size: {batch_size}")
    print(f"  seqlens: {seqlens}")
    print(f"  total_len: {total_len}")
    print(f"  max_seq_len: {max_seq_len}")
    print(f"  num_head: {num_head}, head_dim: {head_dim}")
    print(f"  block_k: {block_k}")
    print(f"  num_kv_splits: {num_kv_splits}")
    print(f"  total_blocks: {total_blocks}")

    # Create paged KV cache
    k_cache = torch.randn(total_blocks, block_k, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.randn(total_blocks, block_k, num_head, head_dim, device="cuda", dtype=torch.bfloat16)

    # Create block_table mapping logical to physical blocks
    block_table = torch.zeros(batch_size, max_blocks_per_seq, dtype=torch.int32)
    block_offset = 0
    for b, s in enumerate(seqlens):
        num_blocks = (s + block_k - 1) // block_k
        for blk in range(num_blocks):
            block_table[b, blk] = block_offset + blk
        block_offset += num_blocks

    # Create Q (single token per batch)
    q = torch.randn(batch_size, num_head, head_dim, device="cuda", dtype=torch.bfloat16)

    cu_seqlens_kv = cu_seqlens_kv.cuda()
    block_table = block_table.cuda()

    # Reference implementation
    o_ref = ref_decode_paged(q, k_cache, v_cache, cu_seqlens_kv, block_table, block_k)

    # Tilelang kernels
    stage1_kernel = decode_stage1(
        num_head=num_head,
        head_dim=head_dim,
        block_k=block_k,
        num_blocks=total_blocks,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        num_kv_splits=num_kv_splits,
        threads=128,
        num_stages=0,
    )

    stage2_kernel = decode_stage2(
        num_head=num_head,
        head_dim=head_dim,
        num_kv_splits=num_kv_splits,
        threads=128,
    )

    glse = torch.zeros(batch_size, num_head, num_kv_splits, dtype=torch.float32, device="cuda")
    o_partial = torch.zeros(batch_size, num_head, num_kv_splits, head_dim, dtype=torch.bfloat16, device="cuda")
    o_tl = torch.zeros(batch_size, num_head, head_dim, dtype=torch.bfloat16, device="cuda")

    stage1_kernel(q, k_cache, v_cache, cu_seqlens_kv, block_table, glse, o_partial)
    stage2_kernel(glse, o_partial, o_tl)

    diff_o = validate_tensor_match(o_ref.float(), o_tl.float(), tolerance=1e-2, tensor_name="decode_output", should_raise=False)

    print(f"\nDecode output diff: {diff_o:.6f}")

    for b in range(batch_size):
        diff_b = validate_tensor_match(
            o_ref[b].float(), o_tl[b].float(),
            tolerance=1e-2, tensor_name=f"batch_{b}_seqlen_{seqlens[b]}", should_raise=False
        )
        print(f"  Batch {b} (seqlen={seqlens[b]}): diff = {diff_b:.6f}")

    # Performance benchmark
    from tilelang.profiler import do_bench

    def ref_fn():
        return ref_decode_paged(q, k_cache, v_cache, cu_seqlens_kv, block_table, block_k)
    ref_ms = do_bench(ref_fn, warmup=10, rep=10)

    def tl_fn():
        stage1_kernel(q, k_cache, v_cache, cu_seqlens_kv, block_table, glse, o_partial)
        stage2_kernel(glse, o_partial, o_tl)
        return o_tl
    tl_ms = do_bench(tl_fn, warmup=100, rep=100)

    # FLOPS: 4 × seq_len × num_head × head_dim per batch
    total_flops = sum(4 * s * num_head * head_dim for s in seqlens)
    ref_tflops = total_flops / (ref_ms * 1e-3) / 1e12
    tl_tflops = total_flops / (tl_ms * 1e-3) / 1e12

    print(f"\nPerformance:")
    print(f"  Reference: {ref_tflops:.2f} TFLOPS, {ref_ms:.3f} ms")
    print(f"  Tilelang:  {tl_tflops:.2f} TFLOPS, {tl_ms:.3f} ms")
    print(f"  Speedup:   {ref_ms / tl_ms:.1f}x")


if __name__ == "__main__":
    test()