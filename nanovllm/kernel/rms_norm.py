import tilelang
import tilelang.language as T
import torch

# Import utility functions
from .util import validate_tensor_match


@tilelang.jit(out_idx=[2])
def rms_norm(
    head_dim,
    block,
    threads,
    eps,
    dtype,
):
    """Tilelang RMS Normalization kernel."""

    token_length = T.symbolic("token_length")

    @T.prim_func
    def kernel(
        x: T.Tensor[(token_length, head_dim), dtype],
        w: T.Tensor[(head_dim), dtype],
        y: T.Tensor[(token_length, head_dim), dtype],
    ):
        with T.Kernel(T.ceildiv(token_length, block), threads=threads) as bx:
            shared = T.alloc_shared((block, head_dim), dtype)
            x_frag = T.alloc_fragment((block, head_dim), dtype)
            xx_frag = T.alloc_fragment((block, head_dim), "float32")
            x_sum = T.alloc_fragment((block,), "float32")
            x_mean = T.alloc_fragment((block,), "float32")

            # Load input block
            # T.copy(x[bx * block:(bx + 1) * block, :], shared)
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

            # Normalize and scale by weight
            for i, j in T.Parallel(block, head_dim):
                x_frag[i, j] = T.cast(x_frag[i, j], "float32") * x_mean[i] * T.cast(w[j], "float32")

            # Store output
            T.copy(x_frag, shared)
            T.copy(shared, y[bx * block, 0])

    return kernel

def rms_norm_forward(x, w, eps=1e-6):
    """
    Call tilelang RMS Norm kernel.

    Args:
        x: [seq_len, head_dim] tensor
        w: [head_dim] weight tensor
        eps: epsilon for numerical stability

    Returns:
        y: [seq_len, head_dim] normalized tensor
    """
    seq_len, head_dim = x.shape
    block = 64  # Block size for kernel

    kernel = rms_norm(
        head_dim=head_dim,
        block=block,
        threads=128,
        eps=eps,
        dtype=T.bfloat16 if x.dtype == torch.bfloat16 else T.float16,
    )

    y = kernel(x, w)
    return y

@torch.compile()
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
    # Compute RMS: sqrt(mean(x^2))
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    rms = torch.rsqrt(variance + eps)

    # Normalize and scale
    y = x.float() * rms * w.float()

    return y.to(x.dtype)


def add_rms_norm_forward(x, residual, w, eps=1e-6):
    """
    Residual add + tilelang RMS Norm kernel.

    Mirrors the original add_rms_forward: x = x.float() + residual.float(),
    then rms_norm on the result. Returns (normalized, residual_in_orig_dtype).

    Args:
        x: [seq_len, head_dim] tensor
        residual: [seq_len, head_dim] tensor
        w: [head_dim] weight tensor
        eps: epsilon for numerical stability

    Returns:
        y: [seq_len, head_dim] normalized tensor
        residual_out: [seq_len, head_dim] residual tensor (x + residual in orig dtype)
    """
    orig_dtype = x.dtype
    x = x.float().add_(residual.float())
    residual_out = x.to(orig_dtype)
    y = rms_norm_forward(x, w, eps)
    return y, residual_out


def test(seq_len=4096, head_dim=128, eps=1e-6):
    """Test RMS Norm kernel with precision validation and performance benchmark."""
    torch.manual_seed(42)

    block = 64

    # Create input tensors
    x = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)

    # Reference implementation
    y_ref = ref_rms_norm(x, w, eps)

    # Tilelang kernel
    kernel = rms_norm(
        head_dim=head_dim,
        block=block,
        threads=128,
        eps=eps,
        dtype=T.bfloat16,
    )

    y_tl = kernel(x, w)

    # Validate output
    diff_y = validate_tensor_match(y_ref.float(), y_tl.float(), tolerance=1e-6, tensor_name="rms_norm_output", should_raise=False)

    print(f"\nRMS Norm output diff: {diff_y:.6f}")

    # Performance benchmark
    from tilelang.profiler import do_bench

    # Reference implementation benchmark
    def ref_fn():
        return ref_rms_norm(x, w, eps)
    ref_ms = do_bench(ref_fn, warmup=10, rep=10)

    # Tilelang kernel benchmark
    def tl_fn():
        return kernel(x, w)
    tl_ms = do_bench(tl_fn, warmup=100, rep=100)

    # Calculate throughput (elements processed per second)
    num_elements = seq_len * head_dim
    ref_throughput = num_elements / (ref_ms * 1e-3) / 1e6  # Million elements/sec
    tl_throughput = num_elements / (tl_ms * 1e-3) / 1e6

    print(f"\nPerformance:")
    print(f"  Reference: {ref_throughput:.2f} M elements/s, {ref_ms:.3f} ms")
    print(f"  Tilelang:  {tl_throughput:.2f} M elements/s, {tl_ms:.3f} ms")
    print(f"  Speedup:   {ref_ms / tl_ms:.1f}x")
    print(f"  Elements:  {num_elements}")


if __name__ == "__main__":
    test()
