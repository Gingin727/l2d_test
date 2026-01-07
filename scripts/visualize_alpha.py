import os
import sys
import torch
ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from models.encoder import SpectralEncoder

def main():
    n = 6
    a = torch.zeros(n, n, dtype=torch.float32)
    edges = [(0, 1), (1, 2), (3, 4), (4, 5), (1, 4), (2, 5)]
    for i, j in edges:
        a[i, j] = 1.0
        a[j, i] = 1.0
    x = torch.randn(n, 4)
    enc = SpectralEncoder(in_channels=4, hidden_channels=8, out_channels=8, layers=3)
    _, alphas = enc(x, a)
    alpha = alphas[0].squeeze().tolist()
    print(alpha)
    top = sorted(list(range(n)), key=lambda i: alpha[i], reverse=True)[:3]
    print(top)

if __name__ == "__main__":
    main()
