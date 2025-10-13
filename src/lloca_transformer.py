from typing import Optional

import torch
from einops import rearrange
from torch import nn
import torch.nn.functional as F

from transformer import (
    MultiHeadQKVLinear, MultiQueryQKVLinear, BaselineLayerNorm
)
from framesnet import apply_lorentz, FramesNet, minkowski_dot

class FrameAwareMinkowskiAttention(nn.Module):
    """Multi-head attention layer with Minkowski dot product (invariant under Lorentz transforms)."""
    def __init__(
        self,
        in_channels,
        out_channels,
        d_scalar: int,
        d_vector: int,
        num_heads: int = 8,
        multi_query: bool = True,
        dropout_prob=None,
    ) -> None:
        super().__init__()

        # Store settings
        self.num_heads = num_heads
        self.d_scalar = d_scalar
        self.d_vector = d_vector
        self.hidden_channels = d_scalar + 4 * d_vector

        # Linear maps
        qkv_class = MultiQueryQKVLinear if multi_query else MultiHeadQKVLinear
        self.qkv_linear = qkv_class(in_channels, self.hidden_channels, num_heads)
        self.out_linear = nn.Linear(self.hidden_channels * num_heads, out_channels)

        if dropout_prob is not None:
            self.dropout = nn.Dropout(dropout_prob)
        else:
            self.dropout = None

    def _apply_lorentz_per_token(self, x, L):
        """
        Apply per-token Lorentz transform with possible extra head dimension.
        Respects scalar and vector structure. Assume first d_scalar channels are scalars and last 4*d_vector channels are vectors.

        x: (..., num_heads, num_items, d_scalar + 4*d_vector)
        L: (..., num_items, 4, 4)   per-token Lorentz matrices

        returns: (..., num_heads, num_items, d_scalar + 4*d_vector)
        """
        assert x.shape[-1] == self.d_scalar + 4 * self.d_vector

        # Ensure a head dimension exists at position -3 (broadcast if absent)
        if x.dim() < 3 or x.shape[-3] != self.num_heads:
            x = x.unsqueeze(-3)

        scalars = x[..., : self.d_scalar]
        # (..., h, n, m*4) -> (..., n, (h*m), 4)
        vecs = x[..., self.d_scalar:]
        vecs = rearrange(vecs, "... h n (m c) -> ... n (h m) c", c=4)

        # Apply L per token: shapes align as (..., n, 4, 4) and (..., n, M, 4)
        vecs_out = apply_lorentz(L, vecs)

        # Back to (..., h, n, m, 4) then flatten m*4
        vecs_out = rearrange(vecs_out, "... n (h m) c -> ... h n m c", h=self.num_heads)
        vecs_out_flat = rearrange(vecs_out, "... h n m c -> ... h n (m c)")

        return torch.cat([scalars, vecs_out_flat], dim=-1)

    def forward(
        self,
        inputs: torch.Tensor,
        frames: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        inputs : Tensor
            Input data
        attention_mask : None or Tensor or xformers.ops.AttentionBias
            Optional attention mask

        Returns
        -------
        outputs : Tensor
            Outputs
        """
        q, k, v = self.qkv_linear(
            inputs
        )  # each: (..., num_heads, num_items, num_channels)

        # Convert q, k, v to global frame
        q_global = self._apply_lorentz_per_token(q, frames['L_inv'])
        k_global = self._apply_lorentz_per_token(k, frames['L_inv'])
        v_global = self._apply_lorentz_per_token(v, frames['L_inv'])

        # print('q_global.shape:', q_global.shape)
        # print('k_global.shape:', k_global.shape)
        # print('v_global.shape:', v_global.shape)

        # Attention layer
        h = self._attend(q_global, k_global, v_global, attention_mask, is_causal=is_causal)

        # Concatenate heads and transform linearly
        # print('h_shape:', h.shape)
        h = self._apply_lorentz_per_token(h, frames['L'])
        h = rearrange(
            h,
            "... num_heads num_items hidden_channels -> ... num_items (num_heads hidden_channels)",
        )
        outputs = self.out_linear(h)  # (..., num_items, out_channels)

        if self.dropout is not None:
            outputs = self.dropout(outputs)

        return outputs
     
    def _attend(self, q, k, v, attention_mask=None, is_causal=False):
        """Scaled dot-product attention using Minkowski dot product for vectors and Euclidean dot product for scalars.
        
        q, k, v must be (B, H, N, D)
        """
        assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4, 'q,k,v must be (B,H,N,D)'


        # Support multi-query shapes by expanding along head dim
        if k.shape[1] == 1 and q.shape[1] > 1:
            k = k.expand(-1, q.shape[1], -1, -1)
        if v.shape[1] == 1 and q.shape[1] > 1:
            v = v.expand(-1, q.shape[1], -1, -1)

        B, H, N, D = q.shape
        hs = self.d_scalar
        hv = self.d_vector

        # Split scalar and vector parts
        if hs > 0:
            q_s = q[..., :hs]            # (B, H, N, hs)
            k_s = k[..., :hs]
            # e_s: (B, H, N, N)
            e_s = torch.einsum('b h i d, b h j d -> b h i j', q_s, k_s)
        else:
            e_s = q.new_zeros(B, H, N, N)

        if hv > 0:
            q_v = q[..., hs:].view(B, H, N, hv, 4)  # (B, H, N, hv, 4)
            k_v = k[..., hs:].view(B, H, N, hv, 4)
            # Pairwise Minkowski dot per vector channel, then sum over channels
            # Shapes -> minkowski_dot: (..., 4) -> (...)
            m = minkowski_dot(q_v.unsqueeze(3), k_v.unsqueeze(2))  # (B, H, N, N, hv)
            e_v = m.sum(dim=-1)  # (B, H, N, N)
        else:
            e_v = q.new_zeros(B, H, N, N)

        # Scale
        d_head = max(1, hs + 4 * hv)
        logits = (e_s + e_v) / (d_head ** 0.5)

        # Attention mask (broadcastable to (B, 1 or H, N, N))
        if attention_mask is not None:
            # Expect 2D mask (B, N) with 1 for valid keys
            if attention_mask.dim() == 2:
                key_is_invalid = ~attention_mask.bool()  # (B, N)
                logits = logits.masked_fill(key_is_invalid[:, None, None, :], float('-inf'))
            else:
                logits = logits + attention_mask

        # Causal mask if requested
        if is_causal:
            causal_mask = torch.ones(N, N, device=logits.device, dtype=torch.bool).triu(1)
            logits = logits.masked_fill(causal_mask.view(1, 1, N, N), float('-inf'))

        # Softmax over keys j
        attn = F.softmax(logits, dim=-1)  # (B, H, N, N)

        # Aggregate values in global frame
        out_s = v.new_zeros(B, H, N, hs) if hs > 0 else None
        out_v = v.new_zeros(B, H, N, hv, 4) if hv > 0 else None

        if hs > 0:
            v_s = v[..., :hs]  # (B, H, N, hs)
            out_s = torch.einsum('b h i j, b h j d -> b h i d', attn, v_s)

        if hv > 0:
            v_v = v[..., hs:].view(B, H, N, hv, 4)  # (B, H, N, hv, 4)
            out_v = torch.einsum('b h i j, b h j c d -> b h i c d', attn, v_v)

        # Recombine to (B, H, N, D)
        if hs > 0 and hv > 0:
            out = torch.cat([out_s, out_v.reshape(B, H, N, hv * 4)], dim=-1)
        elif hs > 0:
            out = out_s
        else:
            out = out_v.reshape(B, H, N, hv * 4)

        return out  # (B, H, N, D)

class LLoCaTransformerBlock(nn.Module):
    def __init__(self, 
                num_channels: int,
                num_heads: int,
                d_scalar: int,
                d_vector: int,
                d_ff: int,
                multi_query: bool,
                dropout_prob=None,
            ):
        super().__init__()

        self.norm = BaselineLayerNorm()

        hidden_channels = d_scalar + 4 * d_vector # per head

        self.attention = FrameAwareMinkowskiAttention(
            num_channels,
            num_channels,
            d_scalar=d_scalar,
            d_vector=d_vector,
            num_heads=num_heads,
            multi_query=multi_query,
            dropout_prob=dropout_prob,
        )

        self.mlp = nn.Sequential(
            nn.Linear(num_channels, d_ff),
            nn.Dropout(dropout_prob) if dropout_prob is not None else nn.Identity(),
            nn.GELU(),
            nn.Linear(d_ff, num_channels),
            nn.Dropout(dropout_prob) if dropout_prob is not None else nn.Identity(),
        )

    def forward(
        self, inputs: torch.Tensor, frames: torch.Tensor, attention_mask=None, is_causal=False
    ) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        inputs : Tensor
            Input data
        attention_mask : None or Tensor or xformers.ops.AttentionBias
            Optional attention mask

        Returns
        -------
        outputs : Tensor
            Outputs
        """

        # Residual attention
        h = self.norm(inputs)
        h = self.attention(h, frames=frames, attention_mask=attention_mask, is_causal=is_causal)
        outputs = inputs + h

        # Residual MLP
        h = self.norm(outputs)
        h = self.mlp(h)
        outputs = outputs + h

        return outputs

class LLoCaTransformer(nn.Module):
    """
    Complete LLoCA transformer with local reference frames.

    Implements the full LLoCA framework from the paper, combining
    local frame construction with Lorentz-equivariant attention.
    """

    def __init__(
        self,
        in_scalar_channels: int,
        hidden_channels: int, # model hidden size
        attention_scalar_channels: int,
        attention_vector_channels: int,
        d_ff: int,  # MLP hidden size
        out_vector_channels: int = None,
        out_scalar_channels: int = None,
        num_blocks: int = 10,
        num_heads: int = 8,
        # symmetry_breaking: str = "none",
        # reference_vectors: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        # Frames network for constructing local reference frames
        self.frames_net = FramesNet()

        # Input projection
        in_vector_channels = 1
        total_in_channels = in_scalar_channels + 4 * in_vector_channels
        self.linear_in = nn.Linear(total_in_channels, hidden_channels)
    
        # LLoCA transformer blocks
        from transformer import BaselineTransformerBlock

        self.blocks = nn.ModuleList([
            # BaselineTransformerBlock(
            #     hidden_channels,
            #     num_heads=num_heads,
            #     dropout_prob=None,
            # )
            LLoCaTransformerBlock(
                hidden_channels,
                num_heads=num_heads,
                d_scalar=attention_scalar_channels,
                d_vector=attention_vector_channels,
                d_ff=d_ff,
                multi_query=False,
                dropout_prob=None,
            )
            for _ in range(num_blocks)
        ])

        # Output projection
        total_out_channels = out_scalar_channels + 4 * out_vector_channels
        self.linear_out = nn.Linear(hidden_channels, total_out_channels)
        self.out_scalar_channels = out_scalar_channels
        self.out_vector_channels = out_vector_channels

    def forward(self, momenta: torch.Tensor,
                scalars: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through LLoCA transformer with proper canonicalization flow.

        Correct LLoCA Flow:
        1. Construct canonical frames L_i for each particle
        2. Transform inputs to canonical coordinates: x_i^canonical = L_i^{-1} * x_i^global
        3. Process in canonical space with LLoCA blocks
        4. Transform outputs back to global: y_i^global = L_i * y_i^canonical

        Parameters
        ----------
        momenta : Tensor (..., N, 4)
            Four-momenta of particles (global frame)
        scalars : Tensor (..., N, M) or None
            Additional scalar information (e.g., particle types)
        attention_mask : Tensor or None
            Optional attention mask

        Returns
        -------
        outputs : Tensor (..., N, out_channels)
            Output features (global frame)
        """

        # Step 1: Construct local canonical frames L_i
        frames = self.frames_net(momenta, scalars)

        # Step 2: Transform inputs to canonical coordinates
        local_momenta = apply_lorentz(frames['L'], momenta)
        local_inputs = torch.cat([local_momenta, scalars], dim=-1)

        # Step 3: Project to hidden representation
        h = self.linear_in(local_inputs)

        # Step 4: Process through LLoCA transformer blocks
        for block in self.blocks:
            # h = block(h, attention_mask=attention_mask)
            h = block(h, frames, attention_mask=attention_mask)

        # Step 6: Output projection and transform to global frame
        local_outputs = self.linear_out(h)
        output_scalars = local_outputs[..., :self.out_scalar_channels] # (B, N, out_scalar_channels)
    
        local_output_vectors = local_outputs[..., self.out_scalar_channels:] # (B, N, out_vector_channels*4)
        local_output_vectors = rearrange(local_output_vectors, '... (m c) -> ... m c', c=4) # (B, N, out_vector_channels, 4)
        output_vectors = apply_lorentz(frames['L_inv'], local_output_vectors)

        return output_scalars, output_vectors
    
