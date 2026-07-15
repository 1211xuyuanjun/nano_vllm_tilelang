import tilelang
import tilelang.language as T
import torch


@tilelang.jit(out_idx=[])
def store_kvcache_kernel(
    num_heads,
    head_dim,
    threads,
    dtype,
):
    """Tilelang kernel for storing K/V into paged KV cache.

    For each token, reads the slot from slot_mapping and writes
    the corresponding K/V row into the paged cache at the slot position.
    """

    N = T.symbolic("N")
    D = num_heads * head_dim
    block_k = 1  # Each token is one row in the cache page

    @T.prim_func
    def kernel(
        key: T.Tensor([N, num_heads, head_dim], dtype=dtype),
        value: T.Tensor([N, num_heads, head_dim], dtype=dtype),
        k_cache: T.Tensor([N, block_k, num_heads, head_dim], dtype=dtype),
        v_cache: T.Tensor([N, block_k, num_heads, head_dim], dtype=dtype),
        slot_mapping: T.Tensor([N], T.int32),
    ):
        with T.Kernel(N, threads=threads) as bx:
            slot = slot_mapping[bx]
            # Skip padding slots
            if slot != -1:
                for h, d in T.Pipelined(num_heads * head_dim, num_stages=0):
                    h_idx = h // head_dim
                    d_idx = h % head_dim
                    k_cache[slot, 0, h_idx, d_idx] = key[bx, h_idx, d_idx]
                    v_cache[slot, 0, h_idx, d_idx] = value[bx, h_idx, d_idx]

    return kernel


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """Store K/V into paged KV cache using tilelang kernel.

    Args:
        key: [N, num_heads, head_dim]
        value: [N, num_heads, head_dim]
        k_cache: [num_blocks, block_size, num_heads, head_dim] paged K cache
        v_cache: [num_blocks, block_size, num_heads, head_dim] paged V cache
        slot_mapping: [N] slot indices, -1 means skip
    """
    N, num_heads, head_dim = key.shape
    num_blocks = k_cache.shape[0]
    block_size = k_cache.shape[1]

    # The k_cache layout is [num_blocks, block_size, num_heads, head_dim].
    # Each slot maps to: k_cache[slot // block_size, slot % block_size, :, :]
    # We need to reshape the cache so the kernel can index by slot directly.
    # Flatten the first two dims: [num_blocks * block_size, 1, num_heads, head_dim]
    k_cache_flat = k_cache.reshape(num_blocks * block_size, 1, num_heads, head_dim)
    v_cache_flat = v_cache.reshape(num_blocks * block_size, 1, num_heads, head_dim)

    import tilelang.language as TL
    dtype = TL.bfloat16 if key.dtype == torch.bfloat16 else TL.float16

    kernel = store_kvcache_kernel(
        num_heads=num_heads,
        head_dim=head_dim,
        threads=128,
        dtype=dtype,
    )

    kernel(key, value, k_cache_flat, v_cache_flat, slot_mapping)
