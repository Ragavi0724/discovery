import argparse
from rdkit import Chem
from rdkit.Chem import QED, Descriptors
import numpy as np

def evaluate_smiles_list(smiles_list, reference_smiles=None):
    valid = []
    for s in smiles_list:
        try:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                Chem.SanitizeMol(m)
                valid.append(s)
        except Exception:
            continue

    uniq = set(valid)

    novelty = None
    if reference_smiles is not None:
        novel = [s for s in valid if s not in set(reference_smiles)]
        novelty = len(novel) / max(1, len(valid))

    # compute property stats
    qed_vals = []
    mw_vals = []
    for s in valid:
        m = Chem.MolFromSmiles(s)
        qed_vals.append(QED.qed(m))
        mw_vals.append(Descriptors.MolWt(m))

    stats = {
        'num_generated': len(smiles_list),
        'valid': len(valid),
        'unique_valid': len(uniq),
        'valid_fraction': len(valid) / max(1, len(smiles_list)),
        'uniqueness_fraction': len(uniq) / max(1, len(valid)) if len(valid) > 0 else 0.0,
        'novelty_fraction_vs_ref': novelty
    }

    if len(qed_vals) > 0:
        stats['qed_mean'] = float(np.mean(qed_vals))
        stats['qed_std'] = float(np.std(qed_vals))
        stats['mw_mean'] = float(np.mean(mw_vals))
        stats['mw_std'] = float(np.std(mw_vals))

    return stats

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--smiles_file', required=True)
    args = p.parse_args()

    with open(args.smiles_file) as f:
        smiles_list = [line.strip() for line in f if line.strip()]

    results = evaluate_smiles_list(smiles_list)
    print(results)
