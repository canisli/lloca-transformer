"""
This is pseudocode for a Transformer enhanced with Lorentz Local Canonicalization (LLoCa).
The inputs to the transformer are per particle information: 4-momenta with optional scalar channels.
The transformer outputs scalars and vectors.
"""

from typing import Callable
import torch
from torch import Tensor
from einops import rearrange

# Inputs
B: int # batch size
N: int # number of particles per event
m: int # number of scalar inputs per particle

input_momenta: Tensor # (B, N, 4) # Assuming the only vector input is the 4-momenta.
input_scalars: Tensor# (B, N, m)

# Local canonicalization
FramesNet: Callable
apply_transformation: Callable
apply_inverse_transformation: Callable

# Transformer architecture and outputs
num_blocks: int
num_output_scalars: int
num_output_vectors: int
output_d = num_output_vectors *4 + num_output_scalars

# Transformer feature space
h: int # num_hidden_channels 
embedding: Callable # (B, N, 4+m) -> (B, N, h)

# Attention head (uses tensorial representation)
head_num_hidden_scalars: int
head_num_hidden_vectors: int
d = head_num_hidden_vectors*4 + head_num_hidden_scalars
frame_aware_self_attention: Callable 
"""
frame_aware_self_attention is aware of the number of scalar and vector representations. 
Use global frame trick in physics paper equation 19.
"""

# Pseudocode for LLoCA transformer
def forward():
    #1. Compute local frames (specified as 4 orthonormal 4-vectors for each particle)
    frames = FramesNet(input_momenta, input_scalars)   # (B, N, 4, 4)

    #2. Compute canonical vectors by transforming to local frames.
    local_momenta = apply_transformation(input_momenta, frames) 
    local_scalars = input_scalars # scalars are unaffected

    local_input_features = torch.cat([local_momenta, local_scalars], dim = -1) # (B, N, 4+m)

    #3. Embed into model feature space
    local_hidden_features = embedding(local_input_features) # (B, N, h)

    #4 Transformer block (B, N, h) -> (B, N, h)
    def block(local_features, frames):
        #4a. Attention head
        q: Callable # (B, N, h) -> (B, N, d)
        k: Callable # (B, N, h) -> (B, N, d)
        v: Callable # (B, N, h) -> (B, N, d)
        attention_output_projection: Callable # (B, N, d) -> (B, N, h)

        head_outputs = frame_aware_self_attention(local_features, q, k, v, frames) # with layer norm
        attention_outputs = attention_output_projection(head_outputs) # (B, N, h)

        #4b. MLP
        d_ff: int # MLP latent dimension
        MLP: callable # with layer norm
        MLP_outputs = MLP(attention_outputs, d_ff) # (B, N, h)

        return MLP_outputs

    #5 Outputs
    output = local_hidden_features
    for _ in num_blocks:
        output = block(output)
    block_outputs = block(output) # (B, N, h)

    output_projection: Callable # (B, N, h) -> (B, N, output_d)

    local_output_features = output_projection(block_outputs)
    local_output_scalars = local_output_features[..., :num_output_scalars] # (B, N, num_output_scalars)
    local_output_vectors = local_output_features[..., num_output_scalars:] # (B, N, num_output_vectors*4)
    local_output_vectors = rearrange(local_output_vectors, '... (m c) -> ... m c', c=4) # (B, N, num_output_vectors, 4)

    # Convert local (invariant) features to global (equivariant) features.
    output_scalars = local_output_scalars
    output_vectors = apply_inverse_transformation(local_output_vectors, frames) 

    return output_scalars, output_vectors