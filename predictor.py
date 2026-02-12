import torch
import torch.nn as nn

class PortfolioPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim, hidden_dim2, temperature=1):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim2, 1)
        )
        self.T = temperature

    def forward(self, node_embeddings, mask):
        out = self.mlp(node_embeddings)
        out = torch.softmax(out / self.T, dim=0)
        return out.squeeze(-1)