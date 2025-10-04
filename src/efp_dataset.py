import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from energyflow import EFPSet
import energyflow as ef

def compute_efps(
    fourmomenta: np.ndarray,          # (N, M, 4) in (E,px,py,pz)
    edges_list: List[List[Tuple[int,int]]],
    measure: str = 'eeefm',
    beta: float = 2.0,
    kappa: float = 1.0,
    coords: str = 'epxpypz',
) -> np.ndarray:
    """
    Returns Y with shape (N, K) where K=len(edges_list).
    Truncates each event to its non-padded particles before calling EFPSet.
    """
    fm = np.asarray(fourmomenta, dtype=np.float32)
    if fm.ndim != 3 or fm.shape[-1] != 4:
        raise ValueError('fourmomenta must have shape (N, M, 4)')

    # mask of real (non-zero) four-vectors: (N, M)
    mask = np.any(fm != 0.0, axis=2)

    efps = EFPSet(
        *edges_list, measure=measure, beta=beta, kappa=kappa, coords=coords
    )

    out = np.zeros((fm.shape[0], len(edges_list)), dtype=np.float32)
    for i in range(fm.shape[0]):
        part = fm[i, mask[i]]  # (n_i, 4)
        if part.shape[0] == 0:
            continue
        out[i] = efps.compute(part).astype(np.float32)

    return out


class EFPSurrogateDataset(Dataset):
    """
    X: (N, M, 4) padded four-momenta
    Y: (N, 1, K) EFP targets (singleton time/channel axis for easy broadcasting)
    """
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        Y = np.asarray(Y, dtype=np.float32)
        if Y.ndim == 2:  # (N, K) -> (N, 1, K)
            Y = Y[:, None, :]
        assert X.ndim == 3 and X.shape[-1] == 4, X.shape
        assert Y.ndim == 3, Y.shape
        assert X.shape[0] == Y.shape[0], (X.shape, Y.shape)
        self.X = X
        self.Y = Y

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx): return self.X[idx], self.Y[idx]



def make_efp_dataloader(
    edges_list: List[List[Tuple[int,int]]], 
    n_events: int = 10_000,
    n_particles: int = 128,
    batch_size: int = 256,
    measure: str = 'eeefm',
    beta: float = 2.0,
    kappa: float = 1.0,
    coords: str = 'epxpypz'
):
    """Quick function to generate a DataLoader for EFP surrogate training."""
    
    # Generate synthetic events as (E,px,py,pz) 
    X = ef.gen_random_events_mcom(n_events, n_particles, dim=4).astype(np.float32)
    
    # Compute EFP targets
    Y = compute_efps(X, edges_list, measure=measure, beta=beta, kappa=kappa, coords=coords)
    
    # Create dataset and dataloader
    dataset = EFPSurrogateDataset(X, Y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    return dataloader
