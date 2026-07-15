import tilelang
import tilelang.language as T
import torch

# Import utility functions
from .util import validate_tensor_match


@tilelang.jit(out_idx=[4])
def rms_norm_rope(
    head_dim,
    block,
    threads,
    eps,
    dtype,
):
    """Tilelang RMS Normalization + RoPE fused kernel."""

    token_length = T.symbolic("token_length")
    half = head_dim // 2

    @T.prim_func
    def kernel(
        x: T.Tensor[(token_length, head_dim), dtype],
        w: T.Tensor[(head_dim), dtype],
        cos: T.Tensor[(token_length, half), dtype],
        sin: T.Tensor[(token_length, half), dtype],
        y: T.Tensor[(token_length, head_dim), dtype],
    ):
        with T.Kernel(T.ceildiv(token_length, block), threads=threads) as bx:
            shared = T.alloc_shared((block, head_dim), dtype)
            x_frag = T.alloc_fragment((block, head_dim), dtype)
            x_rotate_frag = T.alloc_fragment((block, head_dim), dtype)

            x_frag_0 = T.alloc_fragment((block, half), dtype=dtype)
            x_frag_1 = T.alloc_fragment((block, half), dtype=dtype)
            cos_frag = T.alloc_fragment((block, half), dtype=dtype)
            sin_frag = T.alloc_fragment((block, half), dtype=dtype)
            y_frag_0 = T.alloc_fragment((block, half), dtype=dtype)
            y_frag_1 = T.alloc_fragment((block, half), dtype=dtype)

            xx_frag = T.alloc_fragment((block, head_dim), "float32")
            x_sum = T.alloc_fragment((block,), "float32")
            x_mean = T.alloc_fragment((block,), "float32")

            # Load input block
            T.copy(x[bx * block, 0], shared)
            T.copy(shared, x_frag)

            # Compute x^2
            for i, j in T.Parallel(block, head_dim):
                xx_frag[i, j] = T.cast(x_frag[i, j], "float32") * T.cast(x_frag[i, j], "float32")

            # Reduce sum over head_dim
            T.reduce_sum(xx_frag, x_sum, dim=1)

            # Compute rsqrt(mean + eps)
            for i in T.Parallel(block):
                x_mean[i] = T.rsqrt(x_sum[i] / float(head_dim) + eps)

            # Normalize and scale by weight (RMS Norm)
            for i, j in T.Parallel(block, head_dim):
                x_frag[i, j] = T.cast(x_frag[i, j], "float32") * x_mean[i] * T.cast(w[j], "float32")

            # Store intermediate result (RMS Norm output)
            T.copy(x_frag, shared)
            T.copy(shared, y[bx * block, 0])

            # RoPE: prepare rotated version
            T.copy(cos[bx * block:(bx + 1) * block, :], cos_frag)
            T.copy(sin[bx * block:(bx + 1) * block, :], sin_frag)

            # Apply RoPE transformation
            T.copy(y[bx * block:(bx + 1) * block, :half], x_frag_0)
            T.copy(y[bx * block:(bx + 1) * block, half:], x_frag_1)

            # Compute RoPE for first half
            for i, j in T.Parallel(block, half):
                y_frag_0[i, j] = x_frag_0[i, j] * cos_frag[i, j] - x_frag_1[i, j] * sin_frag[i, j]
                y_frag_1[i, j] = x_frag_1[i, j] * cos_frag[i, j] + x_frag_0[i, j] * sin_frag[i, j]

            # Store output
            T.copy(y_frag_0, y[bx * block:(bx + 1) * block, :half])
            T.copy(y_frag_1, y[bx * block:(bx + 1) * block, half:])

    return kernel


def rms_norm_rope_forward(x, w, cos, sin, eps=1e-6):
    """
    Call tilelang RMS Norm + RoPE fused kernel.

    Args:
        x: [seq_len, head_dim] tensor
        w: [head_dim] weight tensor
        cos: [seq_len, head_dim] tensor
        sin: [seq_len, head_dim] tensor
        eps: epsilon for numerical stability

    Returns:
        y: [seq_len, head_dim] normalized + rotated tensor
    """
    seq_len, head_dim = x.shape
    block = 64

    kernel = rms_norm_rope(
        head_dim=head_dim,
        block=block,
        threads=128,
        eps=eps,
        dtype=T.bfloat16 if x.dtype == torch.bfloat16 else T.float16,
    )

    y = kernel(x, w, cos, sin)
    return y


def ref_rms_norm(x, w, eps=1e-6):
    """
    Reference PyTorch RMS Normalization implementation.

    RMS Norm: y = x * rsqrt(mean(x^2) + eps) * w

    Args:
        x: [seq_len, head_dim] tensor
        w: [head_dim] weight tensor
        eps: epsilon for numerical stability

    Returns:
        y: [seq_len, head_dim] normalized tensor
    """
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    rms = torch.rsqrt(variance + eps)
    y = x.float() * rms * w.float()
    return y.to(x.dtype)


def ref_rope(y, cos, sin):
    """
    Reference PyTorch RoPE implementation matching kernel logic.

    The kernel's RoPE logic:
        y[i] = x[i] * cos[i] - x[i+half] * sin[i] (for i < half)
        y[i+half] = x[i+half] * cos[i] + x[i] * sin[i] (for i < half)

    Args:
        y: [seq_len, head_dim] tensor (after RMS Norm)
        cos: [seq_len, head_dim // 2] tensor
        sin: [seq_len, head_dim // 2] tensor

    Returns:
        y: [seq_len, head_dim] rotated tensor
    """
    head_dim = y.shape[-1]
    half = head_dim // 2

    y_float = y.float()
    cos_float = cos.float()
    sin_float = sin.float()

    # Split into two halves
    y0 = y_float[..., :half]  # [seq_len, half]
    y1 = y_float[..., half:]  # [seq_len, half]

    # Apply rotation
    y0_rot = y0 * cos_float - y1 * sin_float  # [seq_len, half]
    y1_rot = y1 * cos_float + y0 * sin_float  # [seq_len, half]

    # Concatenate
    result = torch.cat([y0_rot, y1_rot], dim=-1)  # [seq_len, head_dim]

    return result.to(y.dtype)


def ref_rms_norm_rope(x, w, cos, sin, eps=1e-6):
    """
    Reference PyTorch RMS Norm + RoPE fused implementation.

    Args:
        x: [seq_len, head_dim] tensor
        w: [head_dim] weight tensor
        cos: [seq_len, head_dim // 2] tensor
        sin: [seq_len, head_dim // 2] tensor
        eps: epsilon for numerical stability

    Returns:
        y: [seq_len, head_dim] normalized + rotated tensor
    """
    # Step 1: RMS Norm
    y_norm = ref_rms_norm(x, w, eps)

    # Step 2: RoPE
    y_final = ref_rope(y_norm, cos, sin)

    return y_final


def test(seq_len=4096, head_dim=64, eps=1e-6):
    """Test RMS Norm + RoPE fused kernel with precision validation and performance benchmark."""
    torch.manual_seed(42)

    block = 64
    half = head_dim // 2

    # Create input tensors
    x = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)

    # Create cos and sin (position embeddings)
    cos = torch.randn(seq_len, half, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(seq_len, half, device="cuda", dtype=torch.bfloat16)

    # Reference implementation
    y_ref = ref_rms_norm_rope(x, w, cos, sin, eps)

    # ==================== Fused Kernel ====================
    kernel_fused = rms_norm_rope(
        head_dim=head_dim,
        block=block,
        threads=128,
        eps=eps,
        dtype=T.bfloat16,
    )

    y_fused = kernel_fused(x, w, cos, sin)

    # Validate fused kernel
    diff_fused = validate_tensor_match(y_ref.float(), y_fused.float(), tolerance=1e-5, tensor_name="fused_output", should_raise=False)

    print(f"\nFused kernel output diff: {diff_fused:.6f}")

    # ==================== Separate Kernels ====================
    from rms_norm import rms_norm as rms_norm_kernel
    from rope import rope as rope_kernel

    # Compile separate kernels
    kernel_norm = rms_norm_kernel(
        head_dim=head_dim,
        block=block,
        threads=128,
        eps=eps,
        dtype=T.bfloat16,
    )

    kernel_rope = rope_kernel(
        head_dim=head_dim,
        block=block,
        threads=128,
        dtype=T.bfloat16,
    )

    # Run separate kernels
    y_norm = kernel_norm(x, w)  # RMS Norm
    y_separate = kernel_rope(y_norm, cos, sin)  # RoPE

    # Validate separate kernels
    diff_separate = validate_tensor_match(y_ref.float(), y_separate.float(), tolerance=1e-5, tensor_name="separate_output", should_raise=False)

    print(f"Separate kernels output diff: {diff_separate:.6f}")

    # ==================== Performance Benchmark ====================
    from tilelang.profiler import do_bench

    # Reference implementation benchmark
    def ref_fn():
        return ref_rms_norm_rope(x, w, cos, sin, eps)
    ref_ms = do_bench(ref_fn, warmup=10, rep=10)

    # Fused kernel benchmark
    def fused_fn():
        return kernel_fused(x, w, cos, sin)
    fused_ms = do_bench(fused_fn, warmup=100, rep=100)

    # Separate kernels benchmark
    def separate_fn():
        y_norm = kernel_norm(x, w)
        y_rope = kernel_rope(y_norm, cos, sin)
        return y_rope
    separate_ms = do_bench(separate_fn, warmup=100, rep=100)

    # Calculate throughput (elements processed per second)
    num_elements = seq_len * head_dim
    ref_throughput = num_elements / (ref_ms * 1e-3) / 1e6  # Million elements/sec
    fused_throughput = num_elements / (fused_ms * 1e-3) / 1e6
    separate_throughput = num_elements / (separate_ms * 1e-3) / 1e6

    print(f"\nPerformance Comparison:")
    print(f"  Reference PyTorch:  {ref_throughput:,.0f} M elements/s, {ref_ms:.3f} ms")
    print(f"  Fused kernel:       {fused_throughput:,.0f} M elements/s, {fused_ms:.3f} ms, {ref_ms/fused_ms:.1f}x speedup")
    print(f"  Separate kernels:   {separate_throughput:,.0f} M elements/s, {separate_ms:.3f} ms, {ref_ms/separate_ms:.1f}x speedup")
    print(f"  Fused vs Separate:  {separate_ms/fused_ms:.1f}x faster (fusion benefit)")
    print(f"  Elements:           {num_elements:,}")


if __name__ == "__main__":
    test()