# train_molgan.py
import argparse, os
import torch
import torch.nn.functional as F
from torch import optim
from utils.preprocess import load_smiles_from_csv
from utils.dataset import GraphSequenceDataset, NODE_FEAT_DIM, NUM_BOND_TYPES
from models.molgan import MolGANGenerator, MolGANDiscriminator
from torch.utils.data import DataLoader
import numpy as np
from rdkit import RDLogger

# Disable RDKit warnings
RDLogger.DisableLog('rdApp.*')

def flatten_graph(node_feats, adj_onehot):
    """
    Flatten node features + adjacency to feed into discriminator.
    node_feats: [N, F]
    adj_onehot: [N, N, K]
    Returns: [N*F + N*N*K]
    """
    flat_nodes = node_feats.flatten()
    flat_adj = adj_onehot.flatten()
    return np.concatenate([flat_nodes, flat_adj], axis=0)

def graph_to_fixed(sample, N):
    """
    Convert sample to fixed-size adjacency one-hot and node features (padded).
    """
    n = sample["n"]
    node_feats = np.zeros((N, NODE_FEAT_DIM), dtype=np.float32)
    adj_onehot = np.zeros((N, N, NUM_BOND_TYPES), dtype=np.float32)
    node_feats[:n, :] = sample["feats"]
    adj = sample["adj"]
    adj_onehot[:n, :n, :] = np.eye(NUM_BOND_TYPES)[adj]
    return node_feats, adj_onehot

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smiles = load_smiles_from_csv(args.data_path)
    print(f"Loaded {len(smiles)} valid SMILES from {args.data_path}")
    
    ds = GraphSequenceDataset(smiles, max_nodes=args.num_nodes)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda x: x)

    # === Create Generator ===
    G = MolGANGenerator(
        noise_dim=args.z_dim,
        hidden_dim=args.hidden,
        num_nodes=args.num_nodes,
        num_bond_types=NUM_BOND_TYPES
    ).to(device)

    # === Compute input size for Discriminator ===
    input_dim = args.num_nodes * NODE_FEAT_DIM + args.num_nodes * args.num_nodes * NUM_BOND_TYPES

    # === Create Discriminator ===
    D = MolGANDiscriminator(
        input_dim=input_dim,
        hidden_dim=args.hidden
    ).to(device)

    optG = optim.Adam(G.parameters(), lr=args.lr)
    optD = optim.Adam(D.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        total_lossD, total_lossG = 0.0, 0.0

        for batch in loader:
            B = len(batch)

            # Prepare real graphs (flattened)
            real_graphs = []
            for s in batch:
                nf, adj = graph_to_fixed(s, args.num_nodes)
                flat = flatten_graph(nf, adj)
                real_graphs.append(flat)
            real_graphs = torch.tensor(np.stack(real_graphs, axis=0), dtype=torch.float32).to(device)

            # === Discriminator step ===
            z = torch.randn(B, args.z_dim, device=device)
            fake_node_feats, fake_adj_logits = G(z)
            fake_adj_soft = F.softmax(fake_adj_logits, dim=-1)
            fake_graphs = torch.cat([
                fake_node_feats.flatten(start_dim=1),
                fake_adj_soft.flatten(start_dim=1)
            ], dim=1)

            D_real = D(real_graphs)
            D_fake = D(fake_graphs.detach())

            lossD = F.relu(1.0 - D_real).mean() + F.relu(1.0 + D_fake).mean()
            optD.zero_grad()
            lossD.backward()
            optD.step()

            # === Generator step ===
            z = torch.randn(B, args.z_dim, device=device)
            fake_node_feats, fake_adj_logits = G(z)
            fake_adj_soft = F.softmax(fake_adj_logits, dim=-1)
            fake_graphs = torch.cat([
                fake_node_feats.flatten(start_dim=1),
                fake_adj_soft.flatten(start_dim=1)
            ], dim=1)

            D_fake_for_G = D(fake_graphs)
            lossG = -D_fake_for_G.mean()

            optG.zero_grad()
            lossG.backward()
            optG.step()

            total_lossD += lossD.item()
            total_lossG += lossG.item()

        avg_lossD = total_lossD / len(loader)
        avg_lossG = total_lossG / len(loader)
        print(f"Epoch {epoch+1}/{args.epochs} | LossD: {avg_lossD:.4f} | LossG: {avg_lossG:.4f}")

    # Save final models
    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(args.save_dir, "molgan_generator.pth"))
    torch.save(D.state_dict(), os.path.join(args.save_dir, "molgan_discriminator.pth"))
    print(f"✅ Models saved in {args.save_dir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default="data/tox21.csv")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_nodes", type=int, default=20)
    p.add_argument("--z_dim", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--save_dir", default="checkpoints_molgan")
    args = p.parse_args()
    train(args)
