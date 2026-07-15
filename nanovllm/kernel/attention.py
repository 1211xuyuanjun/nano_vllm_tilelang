import tilelang
import tilelang.language as T
import torch

# Import utility functions
from .util import validate_tensor_match


@tilelang.jit(out_idx=[3])
def prefill(
    num_head,
    head_dim,
    block_q,
    block_k,
    threads,
    num_stages,
):
    """Tilelang Flash Attention Prefill kernel."""

    seq_len = T.symbolic("seq_len")

    dtype = T.bfloat16
    acc_dtype = T.float32

    scale = (1.0 / head_dim) ** 0.5 * 1.44269504  # log2(e) for exp2

    @T.prim_func
    def kernel(
        q: T.Tensor([seq_len, num_head, head_dim], dtype=dtype),
        k: T.Tensor([seq_len, num_head, head_dim], dtype=dtype),
        v: T.Tensor([seq_len, num_head, head_dim], dtype=dtype),
        o: T.Tensor([seq_len, num_head, head_dim], dtype=dtype),
    ):
        with T.Kernel(T.ceildiv(seq_len, block_q), num_head, threads=threads) as (bx, by):
            q_shared = T.alloc_shared((block_q, head_dim), dtype)
            k_shared = T.alloc_shared((block_k, head_dim), dtype)
            v_shared = T.alloc_shared((block_k, head_dim), dtype)
            o_shared = T.alloc_shared((block_q, head_dim), dtype)
            acc_s_shared = T.alloc_shared((block_q, block_k), dtype)  # Use input dtype for GEMM

            acc_s = T.alloc_fragment((block_q, block_k), acc_dtype)
            acc_o = T.alloc_fragment((block_q, head_dim), acc_dtype)
            score_max = T.alloc_fragment((block_q,), acc_dtype)
            score_max_pre = T.alloc_fragment((block_q,), acc_dtype)
            score_scale = T.alloc_fragment((block_q,), acc_dtype)
            score_sum = T.alloc_fragment((block_q,), acc_dtype)
            score_exp = T.alloc_fragment((block_q,), acc_dtype)

            # Initialize
            T.clear(acc_o)
            T.fill(score_exp, 0.0)
            T.fill(score_max, -T.infinity(acc_dtype))

            # Load query block
            T.copy(q[bx * block_q:(bx + 1) * block_q, by, :], q_shared)

            # Loop over key/value blocks (causal attention)
            # Each query block can attend to KV blocks up to its position
            for kv_idx in T.Pipelined(T.ceildiv((bx + 1) * block_q, block_k), num_stages=num_stages):
                T.copy(k[kv_idx * block_k:(kv_idx + 1) * block_k, by, :], k_shared)
                T.copy(v[kv_idx * block_k:(kv_idx + 1) * block_k, by, :], v_shared)

                # Causal mask: query i can only attend to key j where j <= i
                for i, j in T.Parallel(block_q, block_k):
                    acc_s[i, j] = T.if_then_else(
                        bx * block_q + i >= kv_idx * block_k + j,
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

            # Normalize by sum of attention weights
            for i, j in T.Parallel(block_q, head_dim):
                acc_o[i, j] = acc_o[i, j] / score_exp[i]

            # Store output
            T.copy(acc_o, o_shared)
            T.copy(o_shared, o[bx * block_q:(bx + 1) * block_q, by, :])

    return kernel


def prefill_forward(q, k, v):
    """
    Call tilelang Flash Attention Prefill kernel.

    Args:
        q: [seq_len, num_head, head_dim] tensor
        k: [seq_len, num_head, head_dim] tensor
        v: [seq_len, num_head, head_dim] tensor

    Returns:
        o: [seq_len, num_head, head_dim] output tensor
    """
    seq_len, num_head, head_dim = q.shape

    block_q = 64
    block_k = 64

    kernel = prefill(
        num_head=num_head,
        head_dim=head_dim,
        block_q=block_q,
        block_k=block_k,
        threads=128,
        num_stages=0,
    )

    o = kernel(q, k, v)
    return o


def ref_attention(q, k, v):
    """
    Reference PyTorch Flash Attention implementation.

    Args:
        q: [seq_len, num_head, head_dim] tensor
        k: [seq_len, num_head, head_dim] tensor
        v: [seq_len, num_head, head_dim] tensor

    Returns:
        o: [seq_len, num_head, head_dim] output tensor
    """
    seq_len, num_head, head_dim = q.shape
    scale = 1.0 / (head_dim ** 0.5)

    q_f = q.float() * scale
    k_f = k.float()
    v_f = v.float()

    # Compute attention scores: [seq_len, num_head, seq_len]
    scores = torch.einsum('shd,thd->sht', q_f, k_f)

    # Causal mask: query i can only attend to key j where j <= i
    mask = torch.triu(torch.ones(seq_len, seq_len, device=q.device), diagonal=1).bool()
    scores = scores.masked_fill(mask.unsqueeze(1), float('-inf'))

    # Softmax
    max_scores = scores.max(dim=-1, keepdim=True).values
    exp_scores = (scores - max_scores).exp()
    sum_exp = exp_scores.sum(dim=-1, keepdim=True)
    attn_weights = exp_scores / sum_exp

    # Compute output: [seq_len, num_head, head_dim]
    o = torch.einsum('sht,thd->shd', attn_weights, v_f)

    return o.to(q.dtype)


def test(seq_len=1024, num_head=32, head_dim=64):
    """Test Flash Attention kernel with precision validation and performance benchmark."""
    torch.manual_seed(42)

    block_q = 64
    block_k = 64

    # Create input tensors
    q = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)

    # Reference implementation
    o_ref = ref_attention(q, k, v)

    # Tilelang kernel
    kernel = prefill(
        num_head=num_head,
        head_dim=head_dim,
        block_q=block_q,
        block_k=block_k,
        threads=128,
        num_stages=0,
    )

    o_tl = kernel(q, k, v)

    # Validate output
    diff_o = validate_tensor_match(o_ref.float(), o_tl.float(), tolerance=1e-4, tensor_name="attention_output", should_raise=False)

    print(f"\nFlash Attention output diff: {diff_o:.6f}")

    # Performance benchmark
    from tilelang.profiler import do_bench

    # Reference implementation benchmark
    def ref_fn():
        return ref_attention(q, k, v)
    ref_ms = do_bench(ref_fn, warmup=10, rep=10)

    # Tilelang kernel benchmark
    def tl_fn():
        return kernel(q, k, v)
    tl_ms = do_bench(tl_fn, warmup=100, rep=100)

    # Calculate TFLOPS
    # Flash Attention: QK (2*seq_len^2*num_head*head_dim) + PV (2*seq_len^2*num_head*head_dim)
    # But with causal mask, actual computation is about half
    flops = seq_len * seq_len * num_head * head_dim * 2  # Approximate for causal
    ref_tflops = flops / (ref_ms * 1e-3) / 1e12
    tl_tflops = flops / (tl_ms * 1e-3) / 1e12

    print(f"\nPerformance:")
    print(f"  Reference: {ref_tflops:.2f} TFLOPS, {ref_ms:.3f} ms")
    print(f"  Tilelang:  {tl_tflops:.2f} TFLOPS, {tl_ms:.3f} ms")
    print(f"  Speedup:   {ref_ms / tl_ms:.1f}x")
    print(f"  FLOPs:     {flops:,}")


if __name__ == "__main__":
    test()