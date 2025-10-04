from lloca_transformer import LLoCaTransformer
from test_framesnet import random_global_lorentz, random_timelike_momenta
from framesnet import apply_lorentz
import torch

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    B, N, S = 32, 120, 3
    p = random_timelike_momenta(B, N, device=device)
    scalars = torch.randn(B, N, S, device=device)
    mask = torch.ones(B, N, device=device)

    model = LLoCaTransformer(
        in_scalar_channels= S,
        hidden_channels=100,
        attention_scalar_channels = None,
        attention_vector_channels = None, 
        d_ff = None,
        out_vector_channels = 2,
        out_scalar_channels = 2,
        num_blocks = 4,
        num_heads = 1,
        # symmetry_breaking: str = "none",
        # reference_vectors: Optional[torch.Tensor] = None,
    )
    out_scalars, out_vectors = model(p, scalars, mask)

    # Check equivariance
    L_global = random_global_lorentz()
    out_scalars2, out_vectors2 = model(apply_lorentz(L_global, p), scalars, mask)

    scalar_err = (out_scalars-out_scalars2).abs().amax().item()
    print(f'scalar invariance err: {scalar_err:.3e}')
    assert scalar_err < 1e-3
    equiv_err = (apply_lorentz(L_global, out_vectors) - out_vectors2).abs().amax().item()
    print(f'vector equivariance err: {equiv_err:.3e}')
    assert equiv_err < 1e-2

    print(out_scalars.shape)
    print(out_vectors.shape)

if __name__ == '__main__':
    main()