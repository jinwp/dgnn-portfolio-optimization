import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from torch_geometric.utils import dense_to_sparse

class GCNEncoder(nn.Module):
    def __init__(self, in_feats, hidden_feats, out_feats):
        super().__init__()
        self.conv1 = GCNConv(in_feats, hidden_feats)
        self.conv2 = GCNConv(hidden_feats, out_feats)

    def forward(self, adj, x):
        edge_index, _ = dense_to_sparse(adj)
        x = torch.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        x = torch.softmax(x, dim=1)
        return x

class GATEncoder(nn.Module):
    def __init__(self, in_feats, hidden_feats, out_feats, heads=4):
        super().__init__()
        self.conv1 = GATConv(in_feats, hidden_feats, heads=heads, concat=True)
        self.conv2 = GATConv(hidden_feats * heads, out_feats, heads=1, concat=False)

    def forward(self, adj, x):
        edge_index, _ = dense_to_sparse(adj)
        x = torch.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        x = torch.softmax(x, dim=1)
        return x

class SAGEEncoder(nn.Module):
    def __init__(self, in_feats, hidden_feats, out_feats):
        super().__init__()
        self.conv1 = SAGEConv(in_feats, hidden_feats)
        self.conv2 = SAGEConv(hidden_feats, out_feats)

    def forward(self, adj, x):
        edge_index, _ = dense_to_sparse(adj)
        x = torch.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)
        x = torch.softmax(x, dim=1)
        return x