import torch
import torch.nn as nn
from .encoder import SpectralEncoder

class ActorCritic(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, layers=3, num_machines=1, emb_dim=8):
        super().__init__()
        self.m_emb = nn.Embedding(num_machines, emb_dim)
        total_in = in_channels + emb_dim
        self.encoder = SpectralEncoder(total_in, hidden_channels, out_channels, layers)
        self.actor_head = nn.Linear(out_channels, 1)
        self.critic_mlp = nn.Sequential(
            nn.Linear(out_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1)
        )

    def forward(self, x, edge_index, mask, machine_ids, batch_ptr=None):
        mvec = self.m_emb(machine_ids)
        x_cat = torch.cat([x, mvec], dim=1)
        emb, alphas = self.encoder(x_cat, edge_index)
        logits = self.actor_head(emb).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        probs = torch.softmax(logits, dim=0)
        if batch_ptr is None:
            value = self.critic_mlp(emb.mean(dim=0)).squeeze(-1)
        else:
            vals = []
            for i in range(len(batch_ptr) - 1):
                s = batch_ptr[i]
                e = batch_ptr[i + 1]
                vals.append(self.critic_mlp(emb[s:e].mean(dim=0)).squeeze(-1))
            value = torch.stack(vals, dim=0)
        return probs, value, alphas
