# models/molgan.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.dataset import NODE_FEAT_DIM

class MolGANGenerator(nn.Module):
    def __init__(self, noise_dim=32, hidden_dim=128, num_nodes=20, num_bond_types=4):
        """
        MolGAN Generator
        Generates node features + adjacency logits from random noise.
        """
        super(MolGANGenerator, self).__init__()
        self.noise_dim = noise_dim
        self.hidden_dim = hidden_dim
        self.num_nodes = num_nodes
        self.num_bond_types = num_bond_types

        # Output dimensions
        self.node_feat_size = num_nodes * NODE_FEAT_DIM
        self.adj_size = num_nodes * num_nodes * num_bond_types
        self.output_dim = self.node_feat_size + self.adj_size

        # MLP layers
        self.fc1 = nn.Linear(noise_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, self.output_dim)

    def forward(self, z):
        """
        z: [B, noise_dim]
        Returns:
            node_feats: [B, num_nodes, NODE_FEAT_DIM]
            adj_logits: [B, num_nodes, num_nodes, num_bond_types]
        """
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        out = self.fc_out(h)

        node_feats = out[:, :self.node_feat_size]
        adj_logits = out[:, self.node_feat_size:]

        node_feats = node_feats.view(-1, self.num_nodes, NODE_FEAT_DIM)
        adj_logits = adj_logits.view(-1, self.num_nodes, self.num_nodes, self.num_bond_types)
        return node_feats, adj_logits


class MolGANDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        """
        MolGAN Discriminator
        Takes flattened (node_feats + adjacency_onehot) vector as input.
        """
        super(MolGANDiscriminator, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        x: [B, input_dim]  (flattened graph vector)
        Returns:
            score: [B, 1]
        """
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.out(h)  # no sigmoid for hinge/WGAN losses
