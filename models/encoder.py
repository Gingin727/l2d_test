import torch
import torch.nn as nn
from .spectral_layer import SpectralFilterLayer

class SpectralEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, layers=3):
        super().__init__()
        self.layers = nn.ModuleList()
        c_in = in_channels
        for i in range(layers - 1):
            self.layers.append(SpectralFilterLayer(c_in, hidden_channels))
            c_in = hidden_channels
        self.layers.append(SpectralFilterLayer(c_in, out_channels))

    def forward(self, x, edge_index):
        alphas = []
        for i, layer in enumerate(self.layers):
            x, x_low, x_high, alpha = layer(x, edge_index)
            alphas.append(alpha)
        return x, alphas
