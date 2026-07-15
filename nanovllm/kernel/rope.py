import torch
import tilelang
import tilelang.language as T

# Import utility functions
from .util import validate_tensor_match


@tilelang.jit(out_idx=[3])
def rope(
    head_dim,
    block,
    threads,
    dtype
):
    """Tilelang Rotary Position Embedding kernel."""

    token_length = T.symbolic("token_length")
    half = head_dim // 2

    @T.prim_func
    def kernel(
        x: T.Tensor([token_length, head_dim], dtype=dtype),
        cos: T.Tensor([token_length, half], dtype=dtype),
        sin: T.Tensor([token_length, half], dtype=dtype),
        y: T.Tensor([token_length, head_dim], dtype=dtype),
    ):
        with T.Kernel(T.ceildiv(token_length, block), threads=threads) as bx:
            x_frag_0 = T.alloc_fragment((block, half), dtype=dtype)
            x_frag_1 = T.alloc_fragment((block, half), dtype=dtype)
            cos_frag = T.alloc_fragment((block, half), dtype=dtype)
            sin_frag = T.alloc_fragment((block, half), dtype=dtype)
            y_frag_0 = T.alloc_fragment((block, half), dtype=dtype)
            y_frag_1 = T.alloc_fragment((block, half), dtype=dtype)

            
            # Load input blocks
            T.copy(x[bx * block:(bx + 1) * block, :half], x_frag_0)
            T.copy(x[bx * block:(bx + 1) * block, half:], x_frag_1)
            T.copy(cos[bx * block:(bx + 1) * block, :], cos_frag)
            T.copy(sin[bx * block:(bx + 1) * block, :], sin_frag)

            # Apply RoPE transformation (separate loops for each half)
            for i, j in T.Parallel(block, half):
                y_frag_0[i, j] = x_frag_0[i, j] * cos_frag[i, j] - x_frag_1[i, j] * sin_frag[i, j]
                y_frag_1[i, j] = x_frag_1[i, j] * cos_frag[i, j] + x_frag_0[i, j] * sin_frag[i, j]

            # Store output
            T.copy(y_frag_0, y[bx * block:(bx + 1) * block, :half])
            T.copy(y_frag_1, y[bx * block:(bx + 1) * block, half:])

    return kernel


def rope_forward(x, cos, sin):
    """
    Call tilelang RoPE kernel.

    Args:
        x: [seq_len, head_dim] tensor
        cos: [seq_len, head_dim // 2] tensor
        sin: [seq_len, head_dim // 2] tensor

    Returns:
        y: [seq_len, head_dim] tensor with RoPE applied
    """
    seq_len, head_dim = x.shape
    block = 64

    kernel = rope(
        head_dim=head_dim,
        block=block,
        threads=128,
        dtype=T.bfloat16 if x.dtype == torch.bfloat16 else T.float16,
    )

    y = kernel(x, cos, sin)
    return y

@torch.compile()
def ref_rope(x, cos, sin):
    """
    Reference PyTorch Rotary Position Embedding implementation.

    Standard RoPE formula:
        y[i] = x[i] * cos[i] - x[i+half] * sin[i] (for i < half)
        y[i+half] = x[i+half] * cos[i] + x[i] * sin[i] (for i < half)

    Args:
        x: [seq_len, head_dim] tensor
        cos: [seq_len, head_dim // 2] tensor
        sin: [seq_len, head_dim // 2] tensor

    Returns:
        y: [seq_len, head_dim] tensor with RoPE applied
    """
    head_dim = x.shape[-1]
    half = head_dim // 2

    x_float = x.float()
    cos_float = cos.float()
    sin_float = sin.float()

    # Split into two halves
    x0 = x_float[..., :half]  # [seq_len, half]
    x1 = x_float[..., half:]  # [seq_len, half]

    # Apply rotation
    y0 = x0 * cos_float - x1 * sin_float  # [seq_len, half]
    y1 = x1 * cos_float + x0 * sin_float  # [seq_len, half]

    # Concatenate
    y = torch.cat([y0, y1], dim=-1)  # [seq_len, head_dim]

    return y.to(x.dtype)


def test(seq_len=1024, head_dim=128):
    """Test RoPE kernel with precision validation and performance benchmark."""
    torch.manual_seed(42)

    block = 128
    half = head_dim // 2

    # Create input tensors
    x = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)

    # Create cos and sin (position embeddings)
    # Typically, cos/sin are computed from position indices
    # Here we use random values for testing
    cos = torch.randn(seq_len, half, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(seq_len, half, device="cuda", dtype=torch.bfloat16)

    # Reference implementation
    y_ref = ref_rope(x, cos, sin)

    # Tilelang kernel
    kernel = rope(
        head_dim=head_dim,
        block=block,
        threads=256,
        dtype=T.bfloat16,
    )

    y_tl = kernel(x, cos, sin)

    # Validate output
    diff_y = validate_tensor_match(y_ref.float(), y_tl.float(), tolerance=1e-5, tensor_name="rope_output", should_raise=False)

    print(f"\nRoPE output diff: {diff_y:.6f}")

    # Performance benchmark
    from tilelang.profiler import do_bench

    # Reference implementation benchmark
    def ref_fn():
        return ref_rope(x, cos, sin)
    ref_ms = do_bench(ref_fn, warmup=10, rep=10)

    # Tilelang kernel benchmark
    def tl_fn():
        return kernel(x, cos, sin)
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