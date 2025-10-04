"""
This is pseudocode for an encoder transformer
"""

from typing import Callable
import torch
from torch import Tensor

# Inputs
B: int # batch size
N: int # number of tokens per data point
d_in: int # token dimension

input_tokens: Tensor # (B, N, d_in)

# Transformer architecture and outputs
num_blocks: int
d_out: int # output dimension

# Transformer feature space
d_h: int # num_hidden_channels 
embedding: Callable # (B, N, d_in) -> (B, N, d_h)

# Attention head (uses tensorial representation)
d_att: int # dimension of q, k, v embeddings
attention: Callable
# MLP
d_ff: int # latent dimension of MLP

# Pseudocode for LLoCA transformer
def forward():
    hidden_features = embedding(input_tokens) # (B, N, d_h)

    #4 Transformer block (B, N, h) -> (B, N, h)
    def block(features, frames):
        #4a. Attention head
        q: Callable # (B, N, d_h) -> (B, N, d_att)
        k: Callable # (B, N, d_h) -> (B, N, d_att)
        v: Callable # (B, N, d_h) -> (B, N, d_att)
        self_attention: Callable
        attention_output_projection: Callable # (B, N, d_att -> (B, N, d_h)

        head_outputs = self_attention(features, q, k, v, frames) # with layer norm
        attention_outputs = attention_output_projection(head_outputs) # (B, N, d_h)

        #4b. MLP
        MLP: callable # with layer norm
        MLP_outputs = MLP(attention_outputs, d_ff) # (B, N, d_h)

        return MLP_outputs

    #5 Outputs
    output = hidden_features
    for _ in num_blocks:
        output = block(output)
    block_outputs = block(output) # (B, N, d_h)

    output_projection: Callable # (B, N, d_h) -> (B, N, d_out)

    return output_projection(block_outputs) # (B, N, d_out)
  