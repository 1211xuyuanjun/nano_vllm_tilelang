import tilelang
import tilelang.language as T
import torch

# Import utility functions
from .util import validate_tensor_match


@tilelang.jit(out_idx=[1])
def silu_mul(
    head_dim,
    block,
    threads,
    dtype,
):
    """Tilelang RMS Normalization kernel."""

    token_length = T.symbolic("token_length")

    @T.prim_func
    def kernel(
        x: T.Tensor[(token_length, head_dim * 2), dtype],
        y: T.Tensor[(token_length, head_dim), dtype],
    ):
        with T.Kernel(T.ceildiv(token_length, block), threads=threads) as bx:
            gate_shared = T.alloc_shared((block, head_dim), dtype)
            up_shared = T.alloc_shared((block, head_dim), dtype)
            gate_frag = T.alloc_fragment((block, head_dim), "float32")
            up_frag = T.alloc_fragment((block, head_dim), "float32")
            sigmoid_frag = T.alloc_fragment((block, head_dim), "float32")

            # Load input block
            # T.copy(x[bx * block:(bx + 1) * block, :], shared)
            T.copy(x[bx * block:(bx + 1) * block, :head_dim], gate_shared)
            T.copy(x[bx * block:(bx + 1) * block, head_dim:], up_shared)
            
            T.copy(gate_shared, gate_frag)
            T.copy(up_shared, up_frag)

            # Compute sigmoid and final output: gate * sigmoid(gate) * up
            for i, j in T.Parallel(block, head_dim):
                sigmoid_frag[i, j] = T.sigmoid(gate_frag[i, j])
                gate_frag[i, j] = sigmoid_frag[i, j] * gate_frag[i, j] * up_frag[i, j]

            # Store output
            T.copy(gate_frag, gate_shared)
            T.copy(gate_shared, y[bx * block, 0])

    return kernel


@torch.compile()
def ref_silu_mul(x):
    """Reference SiLU + Mul implementation.

    Args:
        x: [token_length, head_dim * 2] - concatenated gate and up projections

    Returns:
        y: [token_length, head_dim] - gate * sigmoid(gate) * up
    """
    head_dim = x.shape[-1] // 2
    gate = x[:, :head_dim].float()
    up = x[:, head_dim:].float()

    # SiLU: x * sigmoid(x)
    silu_out = gate * torch.sigmoid(gate)

    # Final output
    y = silu_out * up
    return y.to(x.dtype)


def test():
    """Test SiLU + Mul kernel with precision validation."""
    torch.manual_seed(42)

    token_length = 1024
    head_dim = 64
    block = 64
    dtype = torch.bfloat16

    print(f"SiLU + Mul Test:")
    print(f"  token_length: {token_length}")
    print(f"  head_dim: {head_dim}")
    print(f"  block: {block}")
    print(f"  dtype: {dtype}")

    # Create input
    x = torch.randn(token_length, head_dim * 2, device="cuda", dtype=dtype)

    # Reference implementation
    y_ref = ref_silu_mul(x)

    # Tilelang kernel
    kernel = silu_mul(
        head_dim=head_dim,
        block=block,
        threads=128,
        dtype=dtype,
    )

    y_tl = kernel(x)

    # Validate
    diff = validate_tensor_match(y_ref.float(), y_tl.float(), tolerance=1e-2, tensor_name="silu_mul_output", should_raise=False)

    print(f"\nOutput diff: {diff:.6f}")

    # Performance benchmark
    from tilelang.profiler import do_bench

    def ref_fn():
        return ref_silu_mul(x)

    def tl_fn():
        return kernel(x)

    ref_ms = do_bench(ref_fn, warmup=10, rep=10)
    tl_ms = do_bench(tl_fn, warmup=100, rep=100)

    # FLOPS: 5 ops per element (sigmoid, mul, mul)
    total_flops = token_length * head_dim * 5
    ref_tflops = total_flops / (ref_ms * 1e-3) / 1e12
    tl_tflops = total_flops / (tl_ms * 1e-3) / 1e12

    print(f"\nPerformance:")
    print(f"  Reference: {ref_tflops:.2f} TFLOPS, {ref_ms:.3f} ms")
    print(f"  Tilelang:  {tl_tflops:.2f} TFLOPS, {tl_ms:.3f} ms")
    print(f"  Speedup:   {ref_ms / tl_ms:.1f}x")


if __name__ == "__main__":
    test()