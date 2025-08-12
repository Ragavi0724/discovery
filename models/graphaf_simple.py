# models/graphaf_simple.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphAFSimple(nn.Module):
    """
    Simplified autoregressive graph generator that:
      - Encodes existing nodes via an encoder
      - Aggregates with GRU and predicts next-node atom type and edges to previous nodes.
    """
    def __init__(self, node_feat_dim, node_emb_dim, hidden_dim, num_atom_types, num_bond_types=4):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feat_dim, node_emb_dim),
            nn.ReLU(),
            nn.Linear(node_emb_dim, node_emb_dim)
        )
        self.gru = nn.GRU(node_emb_dim, node_emb_dim, batch_first=True)
        self.node_pred = nn.Sequential(
            nn.Linear(node_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_atom_types)
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_emb_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_bond_types)  # includes 0=no bond class
        )
        self.node_emb_dim = node_emb_dim
        self.num_bond_types = num_bond_types

    def forward(self, prev_feats_padded, lengths):
        """
        prev_feats_padded: [B, T_max, F]
        lengths: list of per-sample valid T (which equals n_atoms-1)
        Returns:
          node_logits: [B, T_max, num_atom_types]
          edge_logits_list: list length T_max where element t: [B, t+1, num_bond_types]
        """
        B, T_max, F = prev_feats_padded.shape
        encoded = self.node_encoder(prev_feats_padded)  # [B, T_max, E]
        outputs, _ = self.gru(encoded)  # [B, T_max, E]

        node_logits = []
        edge_logits_list = []
        for t in range(T_max):
            graph_summary = outputs[:, t, :]  # [B, E]
            nlog = self.node_pred(graph_summary)  # [B, A]
            node_logits.append(nlog)
            prev_repr = encoded[:, :t+1, :]  # [B, t+1, E]
            # compute pairwise with new node
            new_exp = graph_summary.unsqueeze(1).expand(-1, t+1, -1)
            pair = torch.cat([new_exp, prev_repr], dim=-1)
            elog = self.edge_mlp(pair)  # [B, t+1, num_bond_types]
            edge_logits_list.append(elog)
        node_logits = torch.stack(node_logits, dim=1)  # [B, T_max, A]
        return node_logits, edge_logits_list
