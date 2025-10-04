from typing import Optional

import torch
from einops import rearrange
from torch import nn
import torch.nn.functional as F

from framesnet import apply_lorentz, FramesNet


class LLoCaTransformerBlock(nn.Module):
     pass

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
            BaselineTransformerBlock(
                hidden_channels,
                num_heads=num_heads,
                dropout_prob=None,
            )
            # LLoCaTransformerBlock(
            #     hidden_channels,
            #     num_heads=num_heads,
            #     num_scalars=attention_scalar_channels,
            #     num_vectors=attention_vector_channels,
            #     d_ff=d_ff,
            #     dropout_prob=None,
            # )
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

        # # Step 4: Process through LLoCA transformer blocks
        for block in self.blocks:
            h = block(h, attention_mask=None)
            # h = block(h, frames, attention_mask=attention_mask)

        # Step 6: Output projection and transform to global frame
        local_outputs = self.linear_out(h)
        output_scalars = local_outputs[..., :self.out_scalar_channels] # (B, N, out_scalar_channels)
    
        local_output_vectors = local_outputs[..., self.out_scalar_channels:] # (B, N, out_vector_channels*4)
        local_output_vectors = rearrange(local_output_vectors, '... (m c) -> ... m c', c=4) # (B, N, out_vector_channels, 4)
        output_vectors = apply_lorentz(frames['L_inv'], local_output_vectors)

        return output_scalars, output_vectors
    