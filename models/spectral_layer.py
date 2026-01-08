import torch
import torch.nn as nn

class SpectralFilterLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin_low = nn.Linear(in_channels, out_channels)
        self.lin_high = nn.Linear(in_channels, out_channels)
        self.gate = nn.Linear(out_channels * 2, 1)

    def add_self_loops(self, edge_index, num_nodes):
        device = edge_index.device
        loops = torch.arange(num_nodes, device=device)
        self_loops = torch.stack([loops, loops], dim=0)
        return torch.cat([edge_index, self_loops], dim=1)

    def propagate_sparse(self, x, edge_index):
        num_nodes = x.size(0)
        edge_index = self.add_self_loops(edge_index, num_nodes)
        src = edge_index[0]
        dst = edge_index[1]
        deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
        ones = torch.ones(src.size(0), device=x.device, dtype=x.dtype)
        deg.index_add_(0, src, ones)
        deg = torch.clamp(deg, min=1.0)
        w = (deg[src] * deg[dst]).pow(-0.5)
        out = torch.zeros_like(x)
        out.index_add_(0, dst, w.unsqueeze(1) * x[src])
        return out

    def forward(self, x, edge_index):
        prop_low_raw = self.propagate_sparse(x, edge_index)
        x_low = self.lin_low(prop_low_raw)
        x_high = self.lin_high(x - prop_low_raw)
        concat = torch.cat([x_low, x_high], dim=-1)
        alpha = torch.sigmoid(self.gate(concat))
        out = alpha * x_low + (1 - alpha) * x_high
        return out, x_low, x_high, alpha

class HeteroSpectralLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin_job = nn.Linear(in_channels, out_channels)
        self.lin_m_low = nn.Linear(in_channels, out_channels)
        self.lin_m_high = nn.Linear(in_channels, out_channels)
        self.gate = nn.Linear(out_channels * 3, 3)

    def add_self_loops(self, edge_index, num_nodes):
        device = edge_index.device
        loops = torch.arange(num_nodes, device=device)
        self_loops = torch.stack([loops, loops], dim=0)
        return torch.cat([edge_index, self_loops], dim=1)

    def propagate_sparse(self, x, edge_index):
        num_nodes = x.size(0)
        edge_index = self.add_self_loops(edge_index, num_nodes)
        src = edge_index[0]
        dst = edge_index[1]
        deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
        ones = torch.ones(src.size(0), device=x.device, dtype=x.dtype)
        deg.index_add_(0, src, ones)
        deg = torch.clamp(deg, min=1.0)
        w = (deg[src] * deg[dst]).pow(-0.5)
        out = torch.zeros_like(x)
        out.index_add_(0, dst, w.unsqueeze(1) * x[src])
        return out

    def forward(self, x, ei_job, ei_machine):
        agg_job = self.propagate_sparse(x, ei_job)
        out_job = self.lin_job(agg_job)
        agg_m = self.propagate_sparse(x, ei_machine)
        out_m_low = self.lin_m_low(agg_m)
        out_m_high = self.lin_m_high(x - agg_m)
        concat = torch.cat([out_job, out_m_low, out_m_high], dim=-1)
        weights = torch.softmax(self.gate(concat), dim=-1)
        wj, wl, wh = weights.split(1, dim=-1)
        out = wj * out_job + wl * out_m_low + wh * out_m_high
        return out, out_job, out_m_low, out_m_high, weights
