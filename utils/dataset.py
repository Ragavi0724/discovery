# utils/dataset.py
import numpy as np
from rdkit import Chem
from torch.utils.data import Dataset

# Atom list: expand as needed based on your dataset
ATOM_LIST = [1, 6, 7, 8, 9, 15, 16, 17, 35]  # H,C,N,O,F,P,S,Cl,Br
ATOM_TO_IDX = {z: i for i, z in enumerate(ATOM_LIST)}
NUM_ATOM_TYPES = len(ATOM_LIST)

BOND_TO_IDX = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 2
}
NUM_BOND_TYPES = 4  # 0 = no bond, 1, 2, 3

def atom_feature_vector(atom):
    """
    Returns concatenated vector: one-hot atom type + degree + charge + aromatic + numHs
    """
    z = atom.GetAtomicNum()
    onehot = np.zeros(len(ATOM_LIST), dtype=np.float32)
    if z in ATOM_TO_IDX:
        onehot[ATOM_TO_IDX[z]] = 1.0

    extras = np.array([
        atom.GetDegree(),
        atom.GetFormalCharge(),
        int(atom.GetIsAromatic()),
        atom.GetTotalNumHs()
    ], dtype=np.float32)

    return np.concatenate([onehot, extras], axis=0)

# Final node feature dimension
NODE_FEAT_DIM = NUM_ATOM_TYPES + 4

class GraphSequenceDataset(Dataset):
    """
    Returns:
      - node features: [N, F]
      - adjacency: [N, N] (bond type ints)
      - SMILES string
    """
    def __init__(self, smiles_list, max_nodes=40):
        self.items = []
        for smi in smiles_list:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            n = m.GetNumAtoms()
            if n < 2 or n > max_nodes:
                continue

            feats = []
            adj = np.zeros((n, n), dtype=np.int64)
            for i in range(n):
                feats.append(atom_feature_vector(m.GetAtomWithIdx(i)))

            for b in m.GetBonds():
                i = b.GetBeginAtomIdx()
                j = b.GetEndAtomIdx()
                bt = BOND_TO_IDX.get(b.GetBondType(), 1)
                adj[i, j] = bt
                adj[j, i] = bt

            feats = np.stack(feats, axis=0)
            self.items.append({
                "smiles": smi,
                "feats": feats,
                "adj": adj,
                "n": n
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

def collate_graphs(batch):
    """
    For MolGAN we just return list of samples (no padding yet).
    """
    return batch
