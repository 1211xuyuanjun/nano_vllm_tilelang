import torch
from torch import nn

from nanovllm.kernel.store_kvcache import store_kvcache
from nanovllm.kernel.prifill_page import prifill_page
from nanovllm.kernel.decode_page import decode_stage1, decode_stage2
from nanovllm.utils.context import get_context


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

        # Kernel compilation state (lazily initialized on first forward)
        self._prefill_kernel = None
        self._decode_s1_kernel = None
        self._decode_s2_kernel = None
        self._prefill_params = None
        self._decode_s1_params = None
        self._decode_s2_params = None

    def _get_prefill_kernel(self, batch_size, num_blocks, max_seq_len, block_table_cols):
        params = (batch_size, num_blocks, max_seq_len, block_table_cols)
        if self._prefill_params != params:
            block_q = 64
            block_k = 16
            self._prefill_kernel = prifill_page(
                num_head=self.num_heads,
                head_dim=self.head_dim,
                batch_size=batch_size,
                num_blocks=num_blocks,
                max_seq_len=max_seq_len,
                block_q=block_q,
                block_k=block_k,
                threads=128,
                num_stages=0,
            )
            self._prefill_params = params
        return self._prefill_kernel

    def _get_decode_kernels(self, batch_size, num_blocks, max_seq_len, block_table_cols):
        num_kv_splits = 7
        block_k = 16
        params_s1 = (batch_size, num_blocks, max_seq_len, block_table_cols, num_kv_splits)
        params_s2 = (num_kv_splits,)

        if self._decode_s1_params != params_s1:
            self._decode_s1_kernel = decode_stage1(
                num_head=self.num_heads,
                head_dim=self.head_dim,
                block_k=block_k,
                num_blocks=num_blocks,
                max_seq_len=max_seq_len,
                batch_size=batch_size,
                num_kv_splits=num_kv_splits,
                threads=128,
                num_stages=0,
            )
            self._decode_s1_params = params_s1

        if self._decode_s2_params != params_s2:
            self._decode_s2_kernel = decode_stage2(
                num_head=self.num_heads,
                head_dim=self.head_dim,
                num_kv_splits=num_kv_splits,
                threads=128,
            )
            self._decode_s2_params = params_s2

        return self._decode_s1_kernel, self._decode_s2_kernel, num_kv_splits

    def _expand_kv_cache_for_gqa(self, cache):
        """Expand KV cache from num_kv_heads to num_heads for GQA.

        Original cache: [num_blocks, block_size, num_kv_heads, head_dim]
        Expanded cache: [num_blocks, block_size, num_heads, head_dim]

        Each kv_head is repeated (num_heads // num_kv_heads) times.
        """
        num_blocks, block_size, num_kv_heads, head_dim = cache.shape
        num_rep = self.num_heads // self.num_kv_heads
        # [num_blocks, block_size, num_kv_heads, num_rep, head_dim]
        cache_expanded = cache.unsqueeze(3).expand(num_blocks, block_size, num_kv_heads, num_rep, head_dim)
        # [num_blocks, block_size, num_heads, head_dim]
        cache_expanded = cache_expanded.reshape(num_blocks, block_size, self.num_heads, head_dim)
        return cache_expanded

    def _expand_kv_for_gqa(self, x):
        """Expand K or V from num_kv_heads to num_heads for GQA.

        Input: [N, num_kv_heads, head_dim]
        Output: [N, num_heads, head_dim]
        """
        N, num_kv_heads, head_dim = x.shape
        num_rep = self.num_heads // num_kv_heads
        # [N, num_kv_heads, num_rep, head_dim]
        x_expanded = x.unsqueeze(2).expand(N, num_kv_heads, num_rep, head_dim)
        # [N, num_heads, head_dim]
        x_expanded = x_expanded.reshape(N, self.num_heads, head_dim)
        return x_expanded

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        if k_cache.numel() and v_cache.numel():
            # Store K/V into paged cache
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)

        if context.is_prefill:
            # === Prefill path using tilelang prifill_page ===
            # For GQA: expand KV cache heads to match Q heads
            if self.num_kv_heads != self.num_heads:
                k_cache_expanded = self._expand_kv_cache_for_gqa(k_cache)
                v_cache_expanded = self._expand_kv_cache_for_gqa(v_cache)
            else:
                k_cache_expanded = k_cache
                v_cache_expanded = v_cache

            batch_size = context.cu_seqlens_q.shape[0] - 1
            num_blocks = k_cache_expanded.shape[0]
            max_seq_len = context.max_seqlen_k
            block_table_cols = context.block_tables.shape[1] if context.block_tables is not None else 0

            if context.block_tables is not None:
                # Paged KV cache (prefix cache)
                block_tables = context.block_tables
            else:
                # Build block_tables from slot_mapping for non-prefix case
                # In the non-prefix case, flash_attn uses packed Q/K/V directly.
                # For tilelang prifill_page, we still need block_tables pointing to
                # sequential pages since the cache is already stored.
                # Each token in the packed sequence maps to a sequential block.
                block_k = 16
                block_tables = context.block_tables if context.block_tables is not None else torch.zeros(batch_size, (max_seq_len + block_k - 1) // block_k, dtype=torch.int32, device=q.device)

            kernel = self._get_prefill_kernel(batch_size, num_blocks, max_seq_len, block_tables.shape[1])

            o = kernel(
                q, k_cache_expanded, v_cache_expanded,
                context.cu_seqlens_q, context.cu_seqlens_k,
                block_tables,
            )
        else:
            # === Decode path using tilelang decode_page ===
            batch_size = context.context_lens.shape[0]

            # For GQA: expand KV cache heads to match Q heads
            if self.num_kv_heads != self.num_heads:
                k_cache_expanded = self._expand_kv_cache_for_gqa(k_cache)
                v_cache_expanded = self._expand_kv_cache_for_gqa(v_cache)
            else:
                k_cache_expanded = k_cache
                v_cache_expanded = v_cache

            num_blocks = k_cache_expanded.shape[0]
            max_seq_len = context.context_lens.max().item()
            block_table_cols = context.block_tables.shape[1]

            # Build cu_seqlens_kv from context_lens
            # cu_seqlens_kv: [batch_size + 1], cumulative KV sequence lengths
            cu_seqlens_kv = torch.zeros(batch_size + 1, dtype=torch.int32, device=context.context_lens.device)
            torch.cumsum(context.context_lens, dim=0, out=cu_seqlens_kv[1:])

            s1_kernel, s2_kernel, num_kv_splits = self._get_decode_kernels(
                batch_size, num_blocks, max_seq_len, block_table_cols
            )

            # Allocate intermediate buffers
            glse = torch.zeros(batch_size, self.num_heads, num_kv_splits, dtype=torch.float32, device=q.device)
            o_partial = torch.zeros(batch_size, self.num_heads, num_kv_splits, self.head_dim, dtype=q.dtype, device=q.device)
            o = torch.zeros(batch_size, self.num_heads, self.head_dim, dtype=q.dtype, device=q.device)

            s1_kernel(q, k_cache_expanded, v_cache_expanded, cu_seqlens_kv, context.block_tables, glse, o_partial)
            s2_kernel(glse, o_partial, o)

        return o
