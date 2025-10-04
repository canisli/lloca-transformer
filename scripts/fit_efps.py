import os
import sys
import argparse
import time

import torch
import torch.nn.functional as F

from efp_dataset import make_efp_dataloader
from transformer import Transformer
from lloca_transformer import LLoCaTransformer


def build_dataloader(n_events: int, n_particles: int, batch_size: int):
    edges_list = [[(0, 1), (0, 2), (0, 3)]]
    return make_efp_dataloader(
        edges_list=edges_list,
        n_events=n_events,
        n_particles=n_particles,
        batch_size=batch_size,
    )


def make_mask_from_padding(x: torch.Tensor) -> torch.Tensor:
    # x: (B, N, 4); zero rows are padding
    return (x.abs().sum(dim=-1) > 0).to(x.dtype)  # (B, N) float mask in {0,1}


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    # values: (..., N, C), mask: (..., N)
    mask = mask.unsqueeze(-1)  # (..., N, 1)
    summed = (values * mask).sum(dim=dim)
    denom = mask.sum(dim=dim).clamp_min(1e-8)
    return summed / denom


def train_one_model(model_name: str, device: torch.device, dl, epochs: int, lr: float = 1e-3):
    if model_name == 'baseline':
        model = Transformer(
            in_channels=4,
            out_channels=1,
            hidden_channels=128,
            num_blocks=4,
            num_heads=4,
            multi_query=False,
            dropout_prob=None,
        )
        forward_fn = run_baseline
    elif model_name == 'lloca':
        model = LLoCaTransformer(
            in_scalar_channels=0,
            hidden_channels=128,
            attention_scalar_channels=0,
            attention_vector_channels=0,
            d_ff=256,
            out_vector_channels=0,
            out_scalar_channels=1,
            num_blocks=4,
            num_heads=4,
        )
        forward_fn = run_lloca
    else:
        raise ValueError(f'Unknown model: {model_name}')

    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        total_loss = 0.0
        total_batches = 0

        for xb, yb in dl:
            # xb: (B, N, 4); yb: (B, 1, 1)
            xb = xb.to(device)
            yb = yb.to(device)

            mask = make_mask_from_padding(xb)  # (B, N)

            pred = forward_fn(model, xb, mask)  # (B, 1)

            target = yb.squeeze(-1).squeeze(-1).unsqueeze(-1)  # (B, 1)
            loss = F.mse_loss(pred, target)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()

            total_loss += loss.item()
            total_batches += 1

        dt = time.time() - t0
        avg_loss = total_loss / max(1, total_batches)
        print(f'[{model_name}] epoch {epoch:02d} | loss {avg_loss:.6f} | {dt:.1f}s')


@torch.no_grad()
def evaluate_model(model_name: str, model, device: torch.device, dl):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for xb, yb in dl:
        xb = xb.to(device)
        yb = yb.to(device)
        mask = make_mask_from_padding(xb)

        if model_name == 'baseline':
            pred = run_baseline(model, xb, mask)
        else:
            pred = run_lloca(model, xb, mask)

        target = yb.squeeze(-1).squeeze(-1).unsqueeze(-1)
        loss = F.mse_loss(pred, target)
        total_loss += loss.item()
        total_batches += 1
    return total_loss / max(1, total_batches)


def run_baseline(model: Transformer, xb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Token-level outputs: (B, N, 1)
    token_out = model(xb)  # (B, N, 1)
    # Event-level scalar via masked mean over particles
    event_out = masked_mean(token_out, mask, dim=1)  # (B, 1)
    return event_out


def run_lloca(model: LLoCaTransformer, xb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    B, N, _ = xb.shape
    empty_scalars = xb.new_zeros(B, N, 0)
    out_scalars, _out_vectors = model(xb, scalars=empty_scalars, attention_mask=None)
    event_out = masked_mean(out_scalars, mask, dim=1)  # (B, 1)
    return event_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--n-events', type=int, default=4096)
    parser.add_argument('--n-particles', type=int, default=128)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = torch.device(args.device)
    dl = build_dataloader(args.n_events, args.n_particles, args.batch_size)

    print('Training baseline Transformer...')
    train_one_model('baseline', device, dl, epochs=args.epochs)

    print('\nTraining LLoCA Transformer...')
    train_one_model('lloca', device, dl, epochs=args.epochs)


if __name__ == '__main__':
    main()
