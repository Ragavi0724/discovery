import argparse
import os
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from utils.preprocess import load_smiles_from_csv
from utils.dataset import GraphSequenceDataset, collate_graphs, NODE_FEAT_DIM, NUM_ATOM_TYPES
from models.graphaf_simple import GraphAFSimple
from rdkit import Chem
from rdkit import RDLogger

# ==============================
# Suppress RDKit warnings
# ==============================
RDLogger.DisableLog('rdApp.*')

def compute_loss(node_logits, edge_logits_list, batch):
    loss_node = 0.0
    loss_edge = 0.0
    tot_n = 0
    tot_e = 0
    for i, sample in enumerate(batch):
        feats = sample["feats"]  # [n, F]
        adj = sample["adj"]      # [n, n]
        n = sample["n"]
        # For t in 0..n-2 we predict node type of node (t+1) and bonds to 0..t
        for t in range(n - 1):
            tgt_atom = sample_atom_index(sample, t + 1)
            pred_atom_logits = node_logits[i, t, :].unsqueeze(0)
            loss_node += F.cross_entropy(
                pred_atom_logits,
                torch.tensor([tgt_atom], device=pred_atom_logits.device)
            )
            tot_n += 1
            # Edge targets and preds
            pred_edge_logits = edge_logits_list[t][i, :t + 1, :]
            tgt_edges = torch.tensor(
                [adj[t + 1, j] for j in range(0, t + 1)],
                dtype=torch.long,
                device=pred_edge_logits.device
            )
            loss_edge += F.cross_entropy(pred_edge_logits, tgt_edges)
            tot_e += (t + 1)
    loss = (loss_node / max(1, tot_n)) + (loss_edge / max(1, tot_e))
    return loss

def sample_atom_index(sample, idx):
    from utils.dataset import ATOM_TO_IDX
    m = Chem.MolFromSmiles(sample["smiles"])
    z = m.GetAtomWithIdx(idx).GetAtomicNum()
    return ATOM_TO_IDX.get(z, 0)

def collate_for_model(batch):
    B = len(batch)
    T_max = max([s["n"] - 1 for s in batch])
    F = NODE_FEAT_DIM
    prev_feats = torch.zeros((B, T_max, F))
    lengths = []
    for i, s in enumerate(batch):
        n = s["n"]
        lengths.append(n - 1)
        prev_feats[i, :n - 1, :] = torch.tensor(s["feats"][:n - 1, :], dtype=torch.float)
    return prev_feats, lengths

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smiles = load_smiles_from_csv(args.data_path)
    print(f"Loaded {len(smiles)} valid SMILES from {args.data_path}")

    ds = GraphSequenceDataset(smiles, max_nodes=args.max_nodes)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda x: x)

    model = GraphAFSimple(
        node_feat_dim=NODE_FEAT_DIM,
        node_emb_dim=args.node_emb,
        hidden_dim=args.hidden,
        num_atom_types=NUM_ATOM_TYPES
    ).to(device)

    opt = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            prev_feats, lengths = collate_for_model(batch)
            prev_feats = prev_feats.to(device)
            node_logits, edge_logits_list = model(prev_feats, lengths)
            loss = compute_loss(node_logits, edge_logits_list, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch + 1}/{args.epochs} avg_loss={avg_loss:.4f}")

    # ==============================
    # Save final trained model
    # ==============================
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, "graphaf_tox21.pth")
    torch.save(model.state_dict(), save_path)
    print(f"✅ Model saved at: {save_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default="data/tox21.csv")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max_nodes", type=int, default=40)
    p.add_argument("--node_emb", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--save_dir", default="checkpoints_graphaf")
    args = p.parse_args()
    train(args)
