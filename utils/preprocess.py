# utils/preprocess.py
import pandas as pd
from rdkit import Chem

def load_smiles_from_csv(path, smiles_col_candidates=("smiles", "canonical_smiles")):
    df = pd.read_csv(path)
    col = None
    for c in smiles_col_candidates:
        if c in df.columns:
            col = c
            break
    if col is None:
        raise ValueError(f"No smiles column found in {path}; tried {smiles_col_candidates}")
    smiles = df[col].dropna().astype(str).unique().tolist()
    # filter invalid SMILES
    valid = []
    for s in smiles:
        try:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                valid.append(Chem.MolToSmiles(m))  # canonicalize
        except:
            pass
    print(f"Loaded {len(valid)} valid SMILES from {path}")
    return valid
