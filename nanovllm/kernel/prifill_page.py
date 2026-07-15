import tilelang
import tilelang.language as T
import torch

# Import utility functions
from .util import validate_tensor_match


@tilelang.jit(out_idx=[6])
def prifill_page(
    num_head,
    head_dim,
    batch_size,
    num_blocks,
    max_seq_len,
    block_q,
    block_k,
    threads,
    num_stages,
):
    """Tilelang Flash Attention Prefill kernel with paged KV cache.

    Uses cu_seqlens_q and cu_seqlens_kv to handle packed sequences.
    Uses block_table to map logical KV blocks to physical pages.

    Grid: (ceildiv(max_seq_len, block_q), num_head, batch_size)
    - bx: query block index
    - by: head index
    - bz: batch index

    Each thread block handles one (q_block, head, batch) tuple.
    """

    total_len = T.symbolic("total_len")
    total_len_kv = T.symbolic("total_len_kv")

    dtype = T.bfloat16
    acc_dtype = T.float32
    scale = (1.0 / head_dim) ** 0.5 * 1.44269504  # log2(e) for exp2

    @T.prim_func
    def kernel(
        q: T.Tensor([total_len, num_head, head_dim], dtype=dtype),
        k: T.Tensor([num_blocks, block_k, num_head, head_dim], dtype=dtype),
        v: T.Tensor([num_blocks, block_k, num_head, head_dim], dtype=dtype),
        cu_seqlens_q: T.Tensor([batch_size + 1], T.int32),
        cu_seqlens_kv: T.Tensor([batch_size + 1], T.int32),
        block_table: T.Tensor([batch_size, max_seq_len // block_k], T.int32),
        o: T.Tensor([total_len, num_head, head_dim], dtype=dtype),
    ):
        with T.Kernel(T.ceildiv(max_seq_len, block_q), num_head, batch_size, threads=threads) as (bx, by, bz):
            q_shared = T.alloc_shared((block_q, head_dim), dtype)
            k_shared = T.alloc_shared((block_k, head_dim), dtype)
            v_shared = T.alloc_shared((block_k, head_dim), dtype)
            o_shared = T.alloc_shared((block_q, head_dim), dtype)
            acc_s_shared = T.alloc_shared((block_q, block_k), dtype)

            acc_s = T.alloc_fragment((block_q, block_k), acc_dtype)
            acc_o = T.alloc_fragment((block_q, head_dim), acc_dtype)
            score_max = T.alloc_fragment((block_q,), acc_dtype)
            score_max_pre = T.alloc_fragment((block_q,), acc_dtype)
            score_scale = T.alloc_fragment((block_q,), acc_dtype)
            score_sum = T.alloc_fragment((block_q,), acc_dtype)
            score_exp = T.alloc_fragment((block_q,), acc_dtype)

            q_block_idx = bx
            head_id = by
            batch_id = bz

            q_start = cu_seqlens_q[bz]
            kv_start = cu_seqlens_kv[bz]
            q_len = cu_seqlens_q[bz + 1] - q_start
            kv_len = cu_seqlens_kv[bz + 1] - kv_start
            causal_offset = kv_len - q_len

            if (bx + 1) * block_q <= q_len:
                T.copy(
                    q[q_start + bx * block_q:q_start + (bx + 1) * block_q, by, :],
                    q_shared,
                )
            else:
                for i, d in T.Parallel(block_q, head_dim):
                    q_pos = bx * block_q + i
                    if q_pos < q_len:
                        q_shared[i, d] = q[q_start + q_pos, by, d]
                    else:
                        q_shared[i, d] = T.cast(0, dtype)

            # Reset accumulators
            T.clear(acc_o)
            T.clear(score_exp)
            T.fill(score_max, -T.infinity(acc_dtype))

            num_kv_blocks = T.ceildiv(T.min(kv_len, causal_offset + (bx + 1) * block_q), block_k)

            for kv_idx in T.Pipelined(num_kv_blocks, num_stages=num_stages):
                block_start = kv_idx * block_k
                block_end = (kv_idx + 1) * block_k
                page_idx = block_table[bz, kv_idx]

                if block_end <= kv_len:
                    T.copy(
                        k[page_idx, :, head_id, :],
                        k_shared
                    )
                    T.copy(
                        v[page_idx, :, head_id, :],
                        v_shared
                    )
                else:
                    t = kv_len % block_k
                    for i, j in T.Parallel(block_k, head_dim):
                        if i < t:
                            k_shared[i, j] = k[page_idx, i, head_id, j]
                            v_shared[i, j] = v[page_idx, i, head_id, j]
                        else:
                            k_shared[i, j] = T.cast(0, dtype)
                            v_shared[i, j] = T.cast(0, dtype)

                for i, j in T.Parallel(block_q, block_k):
                    q_pos = bx * block_q + i
                    kv_pos = block_start + j
                    vaild = (
                        (q_pos < q_len)
                        & (kv_pos < kv_len)
                        & (kv_pos < causal_offset + q_pos)
                    )
                    acc_s[i, j] = T.if_then_else(
                        vaild,
                        0,
                        -T.infinity(acc_dtype),
                    )
                # Q @ K^T
                T.gemm(
                    q_shared,
                    k_shared,
                    acc_s,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )

                # Online softmax
                T.copy(score_max, score_max_pre)
                T.reduce_max(acc_s, score_max, dim=1, clear=False)

                for i in T.Parallel(block_q):
                    score_scale[i] = T.exp2((score_max_pre[i] - score_max[i]) * scale)

                for i, j in T.Parallel(block_q, block_k):
                    acc_s[i, j] = T.exp2((acc_s[i, j] - score_max[i]) * scale)

                T.reduce_sum(acc_s, score_sum, dim=1)

                for i in T.Parallel(block_q):
                    score_exp[i] = score_exp[i] * score_scale[i] + score_sum[i]

                for i, j in T.Parallel(block_q, head_dim):
                    acc_o[i, j] = acc_o[i, j] * score_scale[i]

                # S @ V
                T.copy(acc_s, acc_s_shared)
                T.gemm(
                    acc_s_shared,
                    v_shared,
                    acc_o,
                    policy=T.GemmWarpPolicy.FullRow,
                )

            if (bx + 1) * block_q <= q_len:
                for i, j in T.Parallel(block_q, head_dim):
                    acc_o[i, j] = acc_o[i, j] / score_exp[i]
                T.copy(acc_o, o_shared)
                T.copy(o_shared, o[q_start + bx * block_q:q_start + (bx + 1) * block_q, head_id, :])
            else:
                for i, j in T.Parallel(block_q, head_dim):
                    q_pos = bx * block_q + i
                    if q_pos < q_len:
                        o[q_start + q_pos, head_id, j] = acc_o[i, j] / score_exp[i]

    return kernel

def ref_attention_paged(q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_kv, block_table, block_k):
    """
    Reference PyTorch Flash Attention with paged KV cache.

    Args:
        q: [total_len_q, num_head, head_dim] packed Q tensor
        k_cache: [num_blocks, block_k, num_head, head_dim] paged K cache
        v_cache: [num_blocks, block_k, num_head, head_dim] paged V cache
        cu_seqlens_q: [batch_size + 1] cumulative Q sequence lengths
        cu_seqlens_kv: [batch_size + 1] cumulative KV sequence lengths
        block_table: [batch_size, max_blocks] mapping logical to physical blocks
        block_k: number of tokens per page

    Causal mask condition (from kernel): kv_pos < causal_offset + q_pos
    where causal_offset = kv_len - q_len
    """
    total_len_q, num_head, head_dim = q.shape
    batch_size = cu_seqlens_q.shape[0] - 1
    scale = 1.0 / (head_dim ** 0.5)

    o = torch.zeros_like(q)

    for b in range(batch_size):
        q_start = cu_seqlens_q[b].item()
        q_end = cu_seqlens_q[b + 1].item()
        q_len = q_end - q_start

        kv_len = cu_seqlens_kv[b + 1].item() - cu_seqlens_kv[b].item()
        causal_offset = kv_len - q_len

        # Get Q slice and apply scale
        q_b = q[q_start:q_end].float() * scale  # [q_len, num_head, head_dim]

        # Reconstruct contiguous K/V from paged cache using block_table
        num_blocks = (kv_len + block_k - 1) // block_k

        # Efficient page lookup using advanced indexing
        page_indices = block_table[b, :num_blocks]
        k_b = k_cache[page_indices].float().reshape(-1, num_head, head_dim)[:kv_len]
        v_b = v_cache[page_indices].float().reshape(-1, num_head, head_dim)[:kv_len]

        # Compute attention scores: [num_head, q_len, kv_len]
        scores = torch.einsum('qhd,khd->hqk', q_b, k_b)

        # Causal mask: kv_pos < causal_offset + q_pos
        # Invalid when kv_pos >= causal_offset + q_pos
        q_positions = torch.arange(q_len, device=q.device).unsqueeze(1)
        kv_positions = torch.arange(kv_len, device=q.device).unsqueeze(0)
        invalid_mask = kv_positions >= causal_offset + q_positions

        # Apply mask: invalid positions get -inf
        scores = scores.masked_fill(invalid_mask.unsqueeze(0), float('-inf'))

        # Softmax
        max_scores = scores.max(dim=-1, keepdim=True).values
        exp_scores = (scores - max_scores).exp()
        sum_exp = exp_scores.sum(dim=-1, keepdim=True)
        attn_weights = exp_scores / sum_exp

        # Compute output: [q_len, num_head, head_dim]
        o_b = torch.einsum('hqk,khd->qhd', attn_weights, v_b)

        o[q_start:q_end] = o_b.to(q.dtype)

    return o


def test():
    """Test paged Flash Attention kernel with precision validation and performance benchmark."""
    torch.manual_seed(42)

    batch_size = 4
    num_head = 32
    head_dim = 64
    block_q = 64
    block_k = 16

    # Test case: Q and KV have same length (standard causal attention)
    seqlens = [256, 512, 384, 640]
    total_len = sum(seqlens)
    max_seq_len = max(seqlens)

    # Calculate number of blocks needed
    max_blocks_per_seq = (max_seq_len + block_k - 1) // block_k
    total_blocks = sum((s + block_k - 1) // block_k for s in seqlens)

    # Create cu_seqlens
    cu_seqlens_q = torch.zeros(batch_size + 1, dtype=torch.int32)
    cu_seqlens_kv = torch.zeros(batch_size + 1, dtype=torch.int32)
    for i, s in enumerate(seqlens):
        cu_seqlens_q[i + 1] = cu_seqlens_q[i] + s
        cu_seqlens_kv[i + 1] = cu_seqlens_kv[i] + s

    print(f"Paged Attention Test:")
    print(f"  batch_size: {batch_size}")
    print(f"  seqlens: {seqlens}")
    print(f"  total_len: {total_len}")
    print(f"  max_seq_len: {max_seq_len}")
    print(f"  num_head: {num_head}, head_dim: {head_dim}")
    print(f"  block_k: {block_k}")
    print(f"  total_blocks: {total_blocks}")
    print(f"  max_blocks_per_seq: {max_blocks_per_seq}")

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

    # Create packed Q
    q = torch.randn(total_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)

    cu_seqlens_q = cu_seqlens_q.cuda()
    cu_seqlens_kv = cu_seqlens_kv.cuda()
    block_table = block_table.cuda()

    # Reference implementation
    o_ref = ref_attention_paged(q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_kv, block_table, block_k)

    # Tilelang implementation
    kernel = prifill_page(
        num_head=num_head,
        head_dim=head_dim,
        batch_size=batch_size,
        num_blocks=total_blocks,
        max_seq_len=max_seq_len,
        block_q=block_q,
        block_k=block_k,
        threads=128,
        num_stages=0,
    )

    o_tl = kernel(q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_kv, block_table)

    diff_o = validate_tensor_match(o_ref.float(), o_tl.float(), tolerance=1e-4, tensor_name="paged_attention_output", should_raise=False)

    print(f"\nPaged Attention output diff: {diff_o:.6f}")

    for b in range(batch_size):
        q_start = cu_seqlens_q[b].item()
        q_end = cu_seqlens_q[b + 1].item()
        diff_b = validate_tensor_match(
            o_ref[q_start:q_end].float(), o_tl[q_start:q_end].float(),
            tolerance=1e-4, tensor_name=f"batch_{b}_seqlen_{seqlens[b]}", should_raise=False
        )
        print(f"  Batch {b} (seqlen={seqlens[b]}): diff = {diff_b:.6f}")

    # Performance benchmark
    from tilelang.profiler import do_bench

    def ref_fn():
        return ref_attention_paged(q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_kv, block_table, block_k)
    ref_ms = do_bench(ref_fn, warmup=10, rep=10)

    def tl_fn():
        return kernel(q, k_cache, v_cache, cu_seqlens_q, cu_seqlens_kv, block_table)
    tl_ms = do_bench(tl_fn, warmup=100, rep=100)

    # Correct FLOPS calculation for prefill attention
    # Q @ K^T: 2 × seq_len × seq_len × head_dim (per head)
    # S @ V: 2 × seq_len × seq_len × head_dim (per head)
    # Total: 4 × seq_len² × num_head × head_dim per batch
    total_flops = sum(4 * s * s * num_head * head_dim for s in seqlens)
    ref_tflops = total_flops / (ref_ms * 1e-3) / 1e12
    tl_tflops = total_flops / (tl_ms * 1e-3) / 1e12

    print(f"\nPerformance:")
    print(f"  Reference: {ref_tflops:.2f} TFLOPS, {ref_ms:.3f} ms")
    print(f"  Tilelang:  {tl_tflops:.2f} TFLOPS, {tl_ms:.3f} ms")
    print(f"  Speedup:   {ref_ms / tl_ms:.1f}x")


if __name__ == "__main__":
    test()