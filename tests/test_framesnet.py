import os
import sys
from pathlib import Path
import torch
import math

# Allow importing from src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

from framesnet import FramesNet, minkowski_metric


def random_timelike_momenta(batch_size=2, num_particles=8, mass_range=(0.5, 5.0), v_max=0.7, device='cpu'):
    """Generate random time-like four-momenta p=(E, p_vec) with E^2 - |p|^2 = (m gamma)^2 > 0."""
    masses = torch.rand(batch_size, num_particles, 1, device=device) * (mass_range[1] - mass_range[0]) + mass_range[0]
    v = torch.randn(batch_size, num_particles, 3, device=device)
    v_norm = torch.norm(v, dim=-1, keepdim=True).clamp(min=1e-8)
    v = v / v_norm * (torch.rand_like(v_norm) * v_max)
    beta2 = (v * v).sum(dim=-1, keepdim=True)
    gamma = 1.0 / torch.sqrt(torch.clamp(1.0 - beta2, min=1e-12))
    E = gamma * masses
    p_spatial = gamma * masses * v
    p = torch.cat([E, p_spatial], dim=-1)
    return p


def build_boost(beta):
    """Pure boost for 3-velocity beta (...,3) with signature (+,-,-,-)."""
    eps = 1e-8
    beta2 = (beta * beta).sum(dim=-1, keepdim=True).clamp(min=0.0, max=1.0 - 1e-12)
    gamma = 1.0 / torch.sqrt(torch.clamp(1.0 - beta2, min=eps))
    gamma_m1 = gamma - 1.0
    denom = torch.clamp(beta2, min=eps)
    outer = (gamma_m1 / denom)[..., None] * (beta[..., :, None] * beta[..., None, :])
    I3 = torch.eye(3, device=beta.device, dtype=beta.dtype).view(*((1,) * (beta.dim() - 1)), 3, 3)
    R3 = I3 + outer
    B = torch.zeros(*beta.shape[:-1], 4, 4, device=beta.device, dtype=beta.dtype)
    B[..., 0, 0] = gamma.squeeze(-1)
    B[..., 0, 1:] = -gamma.squeeze(-1)[..., None] * beta
    B[..., 1:, 0] = -gamma.squeeze(-1)[..., None] * beta
    B[..., 1:, 1:] = R3
    return B


def random_rotation3(device='cpu', dtype=torch.float32):
    axis = torch.randn(3, device=device, dtype=dtype)
    axis = axis / (axis.norm() + 1e-8)
    angle = torch.rand((), device=device, dtype=dtype) * math.pi
    K = torch.tensor([[0.0, -axis[2].item(), axis[1].item()],
                      [axis[2].item(), 0.0, -axis[0].item()],
                      [-axis[1].item(), axis[0].item(), 0.0]], device=device, dtype=dtype)
    I = torch.eye(3, device=device, dtype=dtype)
    R = I + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)
    return R


def random_global_lorentz(device='cpu', dtype=torch.float32):
    beta = torch.randn(3, device=device, dtype=dtype)
    beta = beta / (beta.norm() + 1e-8) * (0.6 * torch.rand((), device=device, dtype=dtype))
    B = build_boost(beta)
    R3 = random_rotation3(device=device, dtype=dtype)
    R = torch.eye(4, device=device, dtype=dtype)
    R[1:, 1:] = R3
    # Compose: first boost then rotate
    L = R @ B
    return L


def check_lorentz_property(L, tol=1e-4):
    g = minkowski_metric(device=L.device, dtype=L.dtype)
    diff = (L.transpose(-1, -2) @ g @ L) - g
    err = diff.abs().amax().item()
    assert err < tol, f'Lorentz property violated: {err} >= {tol}'
    return err


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)

    B, N, S = 2, 12, 3
    p = random_timelike_momenta(B, N, device=device)
    scalars = torch.randn(B, N, S, device=device)
    mask = torch.ones(B, N, device=device)

    model = FramesNet(scalar_dim=S, hidden_dim=64, num_layers_phi=2, gamma_max=3.0).to(device)

    out = model(p, scalars, mask)

    L = out['L']
    L_inv = out['L_inv']
    diag = out['diagnostics']

    # Checks: shapes
    assert L.shape == (B, N, 4, 4)
    assert L_inv.shape == (B, N, 4, 4)

    # Check Lorentz property
    lorentz_err = diag['lorentz_residual_max'].amax().item()
    print(f'lorentz_residual_max: {lorentz_err:.3e}')
    assert lorentz_err < 1e-4

    # Check inverse correctness
    I = torch.eye(4, device=device, dtype=L.dtype)
    inv_err = (L @ L_inv - I).abs().amax().item()
    inv_err2 = (L_inv @ L - I).abs().amax().item()
    print(f'inverse residuals: {inv_err:.3e}, {inv_err2:.3e}')
    assert inv_err < 1e-4 and inv_err2 < 1e-4

    # Check gamma clamp
    gamma = diag['gamma'].amax().item()
    print(f'max gamma: {gamma:.3f}')
    assert gamma <= 3.0 + 1e-3

    # Equivariance test
    Lambda = random_global_lorentz(device=device, dtype=L.dtype)
    out_equiv = model(p, scalars, mask, global_transform_for_diagnostics=Lambda)
    equiv_err = out_equiv['diagnostics']['equivariance_residual_max'].amax().item()
    print(f'equivariance_residual_max: {equiv_err:.3e}')
    assert equiv_err < 1e-3

    # Manual equivariance check
    from torch.linalg import inv as minv
    L_inv_global = torch.inverse(Lambda)
    pred = L @ L_inv_global.view(1, 1, 4, 4)
    p_prime = (Lambda @ p.transpose(-1, -2)).transpose(-1, -2)
    out_prime = model(p_prime, scalars, mask)
    manual_equiv_err = (out_prime['L'] - pred).abs().amax().item()
    print(f'manual equivariance err: {manual_equiv_err:.3e}')
    assert manual_equiv_err < 1e-3

    print('All tests passed.')


if __name__ == '__main__':
    main()
