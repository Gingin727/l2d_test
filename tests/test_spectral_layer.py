import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from models.spectral_layer import SpectralFilterLayer

def build_edge_index():
    n = 6
    edges = [(0, 1), (1, 0), (1, 2), (2, 1), (3, 4), (4, 3), (4, 5), (5, 4), (1, 4), (4, 1), (2, 5), (5, 2)]
    ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return ei, n

def main():
    edge_index, n = build_edge_index()
    x = torch.randn(n, 4)
    layer = SpectralFilterLayer(4, 8)
    out, x_low, x_high, alpha = layer(x, edge_index)
    print(out.shape)
    print(x_low.mean().item(), x_low.std().item())
    print(x_high.mean().item(), x_high.std().item())
    print(alpha.min().item(), alpha.max().item(), alpha.mean().item())
    print(alpha.squeeze().tolist())

if __name__ == "__main__":
    main()
