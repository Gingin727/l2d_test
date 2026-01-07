import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from models.spectral_layer import SpectralFilterLayer

def build_adj():
    n = 6
    a = torch.zeros(n, n, dtype=torch.float32)
    edges = [(0, 1), (1, 2), (3, 4), (4, 5), (1, 4), (2, 5)]
    for i, j in edges:
        a[i, j] = 1.0
        a[j, i] = 1.0
    return a

def main():
    adj = build_adj()
    x = torch.randn(adj.size(0), 4)
    layer = SpectralFilterLayer(4, 8)
    out, x_low, x_high, alpha = layer(x, adj)
    print(out.shape)
    print(x_low.mean().item(), x_low.std().item())
    print(x_high.mean().item(), x_high.std().item())
    print(alpha.min().item(), alpha.max().item(), alpha.mean().item())
    print(alpha.squeeze().tolist())

if __name__ == "__main__":
    main()
