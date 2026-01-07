import torch
import torch.nn as nn

class SpectralFilterLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin_low = nn.Linear(in_channels, out_channels)
        self.lin_high = nn.Linear(in_channels, out_channels)
        self.gate = nn.Linear(out_channels * 2, 1)

    def normalize(self, adj):
        n = adj.size(0)
        adj_hat = adj + torch.eye(n, device=adj.device, dtype=adj.dtype)
        deg = adj_hat.sum(dim=1)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        d = deg_inv_sqrt.unsqueeze(0) * deg_inv_sqrt.unsqueeze(1)
        return d * adj_hat

    def forward(self, x, adj):
        a = self.normalize(adj)
        prop_low = a @ x
        x_low = self.lin_low(prop_low)
        x_high = self.lin_high(x - prop_low)
        concat = torch.cat([x_low, x_high], dim=-1)
        alpha = torch.sigmoid(self.gate(concat))
        out = alpha * x_low + (1 - alpha) * x_high
        return out, x_low, x_high, alpha
