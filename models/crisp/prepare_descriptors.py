"""Extract the pinned RDKit table, verifying each structure before mapping its row."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from descriptastorus.descriptors.DescriptorGenerator import MakeGenerator
from rdkit import Chem
from rdkit.Chem import SaltRemover

DESCRIPTORS_SHA = "33f428e47ef2cb54003aa612035e98a0e83719e697f4949ae5283270a4ce92fc"


def extract(structures, table_path):
    if hashlib.sha256(table_path.read_bytes()).hexdigest() != DESCRIPTORS_SHA:
        raise ValueError("Unexpected Sci-Plex descriptor table")
    table = pd.read_parquet(table_path)
    stripped = SaltRemover.SaltRemover()
    generator = MakeGenerator(("RDKit2D",))
    structures = structures.assign(drug=structures.perturbation.str.split("::").str[0])
    records = structures[["drug", "canonical_smiles", "inchikey"]].drop_duplicates().set_index("drug")
    records.loc["control"] = ["CS(C)=O", Chem.MolToInchiKey(Chem.MolFromSmiles("CS(C)=O"))]
    if len(records) != 10 or not records.index.is_unique:
        raise ValueError("Expected nine distinct structures and DMSO")
    raw_columns = [int(col.split("_")[1]) for col in table.columns]
    keys = None
    selected = []
    for drug, row in records.sort_index().iterrows():
        smi = row.canonical_smiles
        if Chem.MolToInchiKey(Chem.MolFromSmiles(smi)) != row.inchikey:
            raise ValueError(f"{drug}: inconsistent frozen chemical identity")
        if smi in table.index:
            selected.append(smi)
            continue
        def identifier(smiles):
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToInchiKey(stripped.StripMol(mol, dontRemoveEverything=True)) if mol else ""
        if keys is None:
            keys = {s: identifier(s) for s in table.index}
        candidates = [s for s, k in keys.items() if k == row.inchikey]
        if not candidates:
            # Hesperadin is stored without double-bond geometry. Accept the published
            # row only if all 194 retained RDKit2D coordinates agree before scaling.
            raw = np.array(generator.process(smi), dtype=float)[raw_columns]
            candidates = [s for s, k in keys.items() if k[:14] == row.inchikey[:14]
                          and np.allclose(raw, np.array(generator.process(s), dtype=float)[raw_columns],
                                          atol=1e-10, rtol=1e-10, equal_nan=True)]
        if len(candidates) != 1:
            raise ValueError(f"{drug}: {len(candidates)} verified reference structures")
        selected.append(candidates[0])
    values = table.loc[selected].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite drug descriptors")
    return records.sort_index().index.to_numpy(dtype=str), selected, values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--structures", type=Path, required=True, help="Frozen metadata with perturbation, canonical_smiles and inchikey")
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    drugs, smiles, values = extract(pd.read_csv(a.structures, sep="\t"), a.table)
    np.savez(a.output, drugs=drugs, smiles=np.array(smiles), vectors=values, source=DESCRIPTORS_SHA)
    print("Verified", values.shape, "drug and control features")
