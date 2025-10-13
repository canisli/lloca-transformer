import torch
import torch.nn as nn
from typing import Dict

def minkowski_metric(device=None, dtype=torch.float32) -> torch.Tensor:
    """Return the Minkowski metric tensor with signature (+, -, -, -).

    Parameters
    ----------
    device : torch.device or None
        Target device.
    dtype : torch.dtype
        Tensor dtype.

    Returns
    -------
    torch.Tensor
        4x4 Minkowski metric.
    """
    g = torch.tensor([[1., 0., 0., 0.],
                      [0., -1., 0., 0.],
                      [0., 0., -1., 0.],
                      [0., 0., 0., -1.]], dtype=dtype, device=device)
    return g

def minkowski_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Minkowski inner product with (+, -, -, -) signature.

    Parameters
    ----------
    a, b : torch.Tensor
        Tensors with last dimension 4.

    Returns
    -------
    torch.Tensor
        The inner product with last dimension reduced.
    """
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(dim=-1)

def minkowski_norm(a: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Minkowski norm sqrt(max(<a, a>, eps)).

    Ensure numerical stability via lower bound `eps`.
    """
    s = minkowski_dot(a, a)
    return torch.sqrt(torch.clamp(s, min=eps))

def apply_lorentz(L: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply Lorentz transform(s) to 4-vector(s).

    Accepted broadcast patterns ("..." denotes any leading batch dims):
    - Pairwise:         L(..., 4, 4) with v(..., 4)           → (..., 4)
    - Per-receiver dim: L(..., 4, 4) with v(..., M, 4)        → (..., M, 4) applying L to every M
    - Single global L:  L(4, 4)        with v(..., M, 4)      → (..., M, 4)
    """
    if v.ndim == L.ndim - 1:  # Pairwise
        return torch.einsum('...ij,...j->...i', L, v)
    elif v.ndim == L.ndim:  # Per-receiver dim
        return torch.einsum('...ij,...mj->...mi', L, v)
    elif L.ndim == 2:  # Single global L
        return torch.einsum('ij,...mj->...mi', L, v)
    else:
        raise ValueError(f'Incompatible shapes: L={L.shape}, v={v.shape}')

def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax with mask.

    Parameters
    ----------
    logits : torch.Tensor
        Input tensor (..., N).
    mask : torch.Tensor
        Broadcastable to logits; 1 for valid, 0 for padding.
    dim : int
        Dimension over which to softmax.
    """
    neg_inf = torch.finfo(logits.dtype).min
    masked = logits.masked_fill(mask == 0, neg_inf)
    m = torch.amax(masked, dim=dim, keepdim=True)
    exps = torch.exp(masked - m)
    exps = exps * mask
    denom = exps.sum(dim=dim, keepdim=True).clamp_min(1e-20)
    return exps / denom

class MLP(nn.Module):
    """Simple feedforward network used by FramesNet."""

    def __init__(self, in_dim: int, hidden: int = 64, out_dim: int = 1, num_layers: int = 2, act=nn.SiLU):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden), act()]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class FramesNet(nn.Module):
    """
    Frames-Net: predicts per-particle local Lorentz frames L_i = R_i @ B_i

    Inputs (batched):
      - momenta: (B, N, 4) time-like four-momenta p_i with signature (+,-,-,-)
      - scalars: (B, N, S) optional scalar features
      - mask:    (B, N) 1 for valid particle, 0 for padding

    Outputs (dict of tensors):
      - L:       (B, N, 4, 4) local frames
      - L_inv:   (B, N, 4, 4) inverse local frames
      - B:       (B, N, 4, 4) pure boost matrices
      - R:       (B, N, 4, 4) spatial rotations (block diag)
      - v:       (B, N, 3, 4) three auxiliary Lorentz vectors v_{i,k} (k=0,1,2)
      - gamma:   (B, N) boost factors for B
      - diagnostics: dict with residuals
    """

    def __init__(
        self,
        scalar_dim: int = 0,
        hidden_dim: int = 64,
        num_layers_phi: int = 2,
        gamma_max: float = 3.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.scalar_dim = scalar_dim
        self.gamma_max = float(gamma_max)
        self.eps = float(eps)

        phi_in_dim = 2 * scalar_dim + 1  # [s_i, s_j, <p_i,p_j>]
        self.phi = nn.ModuleList(
            [MLP(phi_in_dim, hidden=hidden_dim, out_dim=1, num_layers=num_layers_phi) for _ in range(3)]
        )

    @staticmethod
    def _euclid_norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
        return torch.sqrt(torch.clamp((x * x).sum(dim=dim), min=eps))

    def _build_boost(self, beta: torch.Tensor) -> torch.Tensor:
        """
        Build batched pure boost matrices for 3-velocity beta.
        beta: (..., 3) with |beta| < 1
        returns: (..., 4, 4)
        """
        eps = self.eps
        beta2 = (beta * beta).sum(dim=-1, keepdim=True).clamp(min=0.0, max=1.0 - 1e-12)
        # clamp gamma according to gamma_max by shrinking |beta|
        max_beta2 = 1.0 - 1.0 / (self.gamma_max * self.gamma_max)
        beta2_clamped = torch.clamp(beta2, max=max_beta2 - 1e-6)
        # rescale beta to have squared-norm = beta2_clamped (preserve direction)
        scale = torch.sqrt((beta2_clamped + eps) / (beta2 + eps))
        beta = beta * scale
        beta2 = (beta * beta).sum(dim=-1, keepdim=True)
        gamma = 1.0 / torch.sqrt(torch.clamp(1.0 - beta2, min=eps))  # (..., 1)

        # spatial 3x3 block: I + (gamma-1) * beta beta^T / |beta|^2
        gamma_minus_1 = gamma - 1.0
        denom = torch.clamp(beta2, min=eps)
        outer = (gamma_minus_1 / denom)[..., None] * (beta[..., :, None] * beta[..., None, :])  # (..., 3, 3)
        I3 = torch.eye(3, device=beta.device, dtype=beta.dtype)
        I3 = I3.view(*((1,) * (beta.dim() - 1)), 3, 3)
        R3 = I3 + outer

        # assemble 4x4
        B = torch.zeros(*beta.shape[:-1], 4, 4, device=beta.device, dtype=beta.dtype)
        B[..., 0, 0] = gamma.squeeze(-1)
        B[..., 0, 1:] = -gamma.squeeze(-1)[..., None] * beta
        B[..., 1:, 0] = -gamma.squeeze(-1)[..., None] * beta
        B[..., 1:, 1:] = R3
        return B

    def forward(
        self,
        momenta: torch.Tensor,
        scalars: torch.Tensor = None,
        mask: torch.Tensor = None,
        global_transform_for_diagnostics: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute per-particle local Lorentz frames L_i = R_i @ B_i.

        Parameters
        ----------
        momenta : torch.Tensor
            Shape (B, N, 4): time-like four-momenta p_i with signature (+, -, -, -).
        scalars : torch.Tensor or None
            Shape (B, N, S): optional scalar features.
        mask : torch.Tensor or None
            Shape (B, N): 1 for valid particle, 0 for padding.
        global_transform_for_diagnostics : torch.Tensor or None
            Optional (4, 4) or (B, 4, 4) matrix to check equivariance.

        Returns
        -------
        dict
            Contains L, L_inv, B, R, v, gamma, and diagnostics.
        """
        device = momenta.device
        dtype = momenta.dtype
        Bsz, N, four = momenta.shape
        assert four == 4, 'momenta must have last dim 4'

        if scalars is None:
            scalars = torch.zeros(Bsz, N, self.scalar_dim, device=device, dtype=dtype)
        if self.scalar_dim == 0 and scalars.numel() == 0:
            scalars = torch.zeros(Bsz, N, 0, device=device, dtype=dtype)
        if mask is None:
            mask = torch.ones(Bsz, N, device=device, dtype=dtype)
        mask = mask.to(dtype)

        # Pairwise Minkowski products <p_i, p_j>
        # (B, N, 4) -> (B, N, N)
        p_i = momenta[:, :, None, :]  # (B, N, 1, 4)
        p_j = momenta[:, None, :, :]  # (B, 1, N, 4)
        dot_ij = minkowski_dot(p_i, p_j)  # (B, N, N)

        # Concatenate features for phi_k(s_i, s_j, <p_i,p_j>)
        s_i = scalars[:, :, None, :]  # (B, N, 1, S)
        s_j = scalars[:, None, :, :]  # (B, 1, N, S)
        # Expand to (B, N, N, S) to match pairwise layout
        if self.scalar_dim > 0:
            s_i = s_i.expand(Bsz, N, N, self.scalar_dim)
            s_j = s_j.expand(Bsz, N, N, self.scalar_dim)
        else:
            # Create empty last-dim tensors that can concat without affecting size
            s_i = scalars.new_zeros(Bsz, N, N, 0)
            s_j = scalars.new_zeros(Bsz, N, N, 0)
        feats = [s_i, s_j, dot_ij[..., None]]
        feats = torch.cat(feats, dim=-1)  # (B, N, N, 2S+1)

        # Candidate normalized vectors r_hat_{ij} = (p_i + p_j) / ||p_i + p_j||_M
        pij = p_i + p_j  # (B, N, N, 4)
        # Minkowski norm
        pij_norm = minkowski_norm(pij, eps=self.eps)
        r_hat = pij / (pij_norm[..., None] + self.eps)  # (B, N, N, 4)

        # Masking along j
        mask_j = mask[:, None, :].expand(Bsz, N, N)  # (B, N, N)
 
        v_list = []
        for k in range(3):
            logits = self.phi[k](feats).squeeze(-1)  # (B, N, N)
            weights = masked_softmax(logits, mask_j, dim=-1)  # (B, N, N)
            # v_{i,k} = sum_j w_{ij}^{(k)} r_hat_{ij}
            v_k = (weights[..., None] * r_hat).sum(dim=2)  # (B, N, 4)
            v_list.append(v_k)
        v = torch.stack(v_list, dim=2)  # (B, N, 3, 4)

        # Build boost from v_{i,0}
        v0 = v[:, :, 0, :]  # (B, N, 4)
        beta = v0[..., 1:] / (v0[..., 0:1] + self.eps)  # (B, N, 3)
        Bmat = self._build_boost(beta)  # (B, N, 4, 4)

        # Apply boost to v_{i,1}, v_{i,2}
        w1 = apply_lorentz(Bmat, v[:, :, 1, :])  # (B, N, 4)
        w2 = apply_lorentz(Bmat, v[:, :, 2, :])  # (B, N, 4)

        # Spatial Gram-Schmidt in R^3
        a1 = w1[..., 1:]
        a2 = w2[..., 1:]
        e1 = a1 / (self._euclid_norm(a1, dim=-1, eps=self.eps)[..., None] + self.eps)
        proj = (a2 * e1).sum(dim=-1, keepdim=True) * e1
        e2_tilde = a2 - proj
        e2 = e2_tilde / (self._euclid_norm(e2_tilde, dim=-1, eps=self.eps)[..., None] + self.eps)
        e3 = torch.cross(e1, e2, dim=-1)
        e3 = e3 / (self._euclid_norm(e3, dim=-1, eps=self.eps)[..., None] + self.eps)

        # Assemble Rtilde (rows are e1, e2, e3)
        Rtilde = torch.stack([e1, e2, e3], dim=-2)  # (B, N, 3, 3)

        # Full R = diag(1, Rtilde)
        Rmat = torch.zeros(Bsz, N, 4, 4, device=device, dtype=dtype)
        Rmat[..., 0, 0] = 1.0
        Rmat[..., 1:, 1:] = Rtilde

        # Compose L = R @ B
        L = torch.matmul(Rmat, Bmat)

        # Inverses: R_inv = R^T (block), B_inv = B with -beta
        R_inv = Rmat.clone()
        R_inv[..., 1:, 1:] = Rtilde.transpose(-1, -2)
        B_inv = self._build_boost(-beta)
        L_inv = torch.matmul(B_inv, R_inv)

        # Diagnostics
        g = minkowski_metric(device=device, dtype=dtype)
        g = g.view(1, 1, 4, 4)
        Lt_g_L = torch.matmul(L.transpose(-1, -2), torch.matmul(g, L))
        lorentz_residual = (Lt_g_L - g).abs().amax(dim=(-1, -2))  # (B, N)

        # Orthonormality residuals for spatial axes
        dot_e1_e2 = (e1 * e2).sum(dim=-1).abs()
        dot_e1_e3 = (e1 * e3).sum(dim=-1).abs()
        dot_e2_e3 = (e2 * e3).sum(dim=-1).abs()
        norm_e1 = (self._euclid_norm(e1, dim=-1) - 1.0).abs()
        norm_e2 = (self._euclid_norm(e2, dim=-1) - 1.0).abs()
        norm_e3 = (self._euclid_norm(e3, dim=-1) - 1.0).abs()
        ortho_residual = torch.stack([dot_e1_e2, dot_e1_e3, dot_e2_e3, norm_e1, norm_e2, norm_e3], dim=-1).amax(dim=-1)

        # Boost factors
        beta2 = (beta * beta).sum(dim=-1)
        gamma = 1.0 / torch.sqrt(torch.clamp(1.0 - beta2, min=self.eps))

        diagnostics = {
            'lorentz_residual_max': lorentz_residual,
            'ortho_residual_max': ortho_residual,
            'gamma': gamma,
        }

        # Optional equivariance diagnostic
        if global_transform_for_diagnostics is not None:
            if global_transform_for_diagnostics.dim() == 2:
                Lambda = global_transform_for_diagnostics.to(device=device, dtype=dtype).view(1, 4, 4)
                Lambda = Lambda.expand(Bsz, 4, 4)
            else:
                Lambda = global_transform_for_diagnostics.to(device=device, dtype=dtype)
                assert Lambda.shape[-2:] == (4, 4)
                if Lambda.shape[0] == 1:
                    Lambda = Lambda.expand(Bsz, 4, 4)
            # Transform inputs
            p_prime = torch.matmul(Lambda, momenta.transpose(-1, -2)).transpose(-1, -2)
            out_prime = self.forward(p_prime, scalars, mask, global_transform_for_diagnostics=None)
            # Expect L' = L @ Lambda^{-1}
            # Compute Lambda^{-1}
            det = torch.det(Lambda)
            # For numerical stability, use matrix inverse (small batch)
            Lambda_inv = torch.inverse(Lambda)
            pred = torch.matmul(L, Lambda_inv[:, None, :, :])
            equiv_res = (out_prime['L'] - pred).abs().amax(dim=(-1, -2))  # (B, N)
            diagnostics['equivariance_residual_max'] = equiv_res

        return {
            'L': L,
            'L_inv': L_inv,
            'B': Bmat,
            'R': Rmat,
            'v': v,
            'gamma': gamma,
            'diagnostics': diagnostics,
        }
