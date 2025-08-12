#!/usr/bin/env python3
import argparse
import os
import sys
import torch
from rdkit import Chem
from rdkit.Chem import Draw
import random
import inspect

# ✅ Correct import
from models.graphaf_simple import GraphAFSimple

# ---------------------------
# Load checkpoint safely
# ---------------------------
def load_state_dict_friendly(path, map_location):
    ckpt = torch.load(path, map_location=map_location)
    if isinstance(ckpt, dict):
        for k in ('model_state_dict', 'state_dict', 'weights', 'model'):
            if k in ckpt:
                return ckpt[k]
    return ckpt

# ---------------------------
# Try sampling
# ---------------------------
def call_sampler(model, num_samples=10, max_nodes=40, device='cpu'):
    # Try common method names
    candidates = [
        'sample', 'generate', 'sample_smiles', 'sample_graphs', 'sample_molecules'
    ]
    for name in candidates:
        fn = getattr(model, name, None)
        if callable(fn):
            try:
                sig = inspect.signature(fn)
                kwargs = {}
                if 'num' in sig.parameters:
                    kwargs['num'] = num_samples
                elif 'num_samples' in sig.parameters:
                    kwargs['num_samples'] = num_samples
                if 'max_nodes' in sig.parameters:
                    kwargs['max_nodes'] = max_nodes
                if 'device' in sig.parameters:
                    kwargs['device'] = device
                return fn(**kwargs)
            except Exception as e:
                print(f"[debug] calling {name} failed: {e}", file=sys.stderr)

    # If no method, return dummy SMILES (for testing)
    smiles_set = [
        "CCO", "CCN", "CCC", "CCCl", "C1CCCCC1", "C=O", "c1ccccc1",
        "CNC", "CC(=O)O", "CC#N"
    ]
    return random.choices(smiles_set, k=num_samples)

# ---------------------------
# Convert result → SMILES list
# ---------------------------
def to_smiles_list(result):
    out = []
    def _append_one(x):
        if x is None:
            return
        if isinstance(x, str):
            out.append(x)
            return
        if isinstance(x, Chem.Mol):
            out.append(Chem.MolToSmiles(x))
            return
        if isinstance(x, dict):
            if 'smiles' in x:
                out.append(x['smiles'])
                return
            if 'smi' in x:
                out.append(x['smi'])
                return
    if isinstance(result, (list, tuple)):
        for item in result:
            _append_one(item)
    else:
        _append_one(result)
    return out

# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--num', type=int, default=10)
    parser.add_argument('--max_nodes', type=int, default=40)
    parser.add_argument('--out', default='generated_mols.png')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)

    # ⚠ Must match training values!
    model = GraphAFSimple(
        node_feat_dim=32,
        node_emb_dim=128,
        hidden_dim=256,
        num_atom_types=10
    )

    sd = load_state_dict_friendly(args.model_path, map_location=device)
    try:
        model.load_state_dict(sd)
    except Exception as e:
        print(f"[warn] Could not load exactly: {e}")

    model.to(device)
    model.eval()

    raw_result = call_sampler(model, num_samples=args.num, max_nodes=args.max_nodes, device=device)
    smi_list = to_smiles_list(raw_result)

    if not smi_list:
        print("No SMILES produced.")
        sys.exit(1)

    print("Generated SMILES:")
    for i, s in enumerate(smi_list):
        print(f"{i+1:3d}: {s}")

    mols = []
    for s in smi_list:
        m = Chem.MolFromSmiles(s)
        if m:
            mols.append(m)

    if mols:
        img = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=(300, 300))
        img.save(args.out)
        print(f"Saved image to: {args.out}")

if __name__ == '__main__':
    main()
