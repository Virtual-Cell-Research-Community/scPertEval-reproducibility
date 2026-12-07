"""Build the published Jaccard GO graph and Gene2Vec initializer on the fixed gene panel."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["view","features","gears","hgnc","output"]:
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    with h5py.File(args.view) as f:
        genes=f["var/gene_name"].asstr()[:].astype(str)
        node=f["var/ensembl_id"]
        ids=node.asstr()[:] if isinstance(node,h5py.Dataset) else node["categories"].asstr()[:][node["codes"][:]]
    with args.features.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!="a8ff524bde99ed27acdc0484bcbef83dcbda8d8e7d24856131adb94f3784d001":
            raise ValueError("Unexpected Gene2Vec file")
    with args.features.open() as f:
        next(f)
        vectors={}
        for line in f:
            name, *numbers=line.split()
            vectors[name]=np.asarray(numbers,dtype=np.float64)
    source=np.stack(list(vectors.values()))
    if source.shape[1]!=200 or not np.isfinite(source).all():
        raise ValueError("Invalid Gene2Vec source")
    aliases={}
    for file in sorted(args.hgnc.glob("*.json")):
        d=json.loads(file.read_text())["response"]["docs"][0]
        g=d["symbol"]
        if d["ensembl_gene_id"]!=ids[list(genes).index(g)]:
            raise ValueError(f"Unmatched HGNC gene {g}")
        hits=[k for k in d.get("prev_symbol",[]) if k in vectors and k not in genes]
        if not hits:
            hits=[k for k in d.get("alias_symbol",[]) if k in vectors and k not in genes]
        if len(hits)==1:
            aliases[g]=hits[0]
    keys=[aliases.get(g,g) for g in genes]
    unknown=[i for i,k in enumerate(keys) if k not in vectors]
    rng=np.random.RandomState(42)
    fallback=rng.multivariate_normal(source.mean(axis=0),np.cov(source.T),size=len(unknown))
    emb=np.zeros((len(genes),200),dtype=np.float32)
    for i,k in enumerate(keys):
        if k in vectors:
            emb[i]=vectors[k]
    emb[unknown]=fallback
    with (args.gears/"gene2go_all.pkl").open("rb") as f:
        go=pickle.load(f)
    terms=sorted({t for g in genes for t in go.get(g,[])})
    ix={t:i for i,t in enumerate(terms)}
    pairs=[(i,ix[t]) for i,g in enumerate(genes) for t in sorted(set(go.get(g,[])))]
    rows,cols=zip(*pairs)
    matrix=csr_matrix((np.ones(len(rows),dtype=np.int32),(rows,cols)),shape=(len(genes),len(terms)))
    degree=np.asarray(matrix.sum(1)).ravel()
    edges=[]; weights=[]
    for start in range(0,len(genes),128):
        inter=(matrix[start:start+128]@matrix.T).toarray()
        union=degree[start:start+len(inter),None]+degree[None,:]-inter
        sims=np.divide(inter,union,out=np.zeros_like(inter,dtype=float),where=union>0)
        for j,s in enumerate(sims):
            best=np.argsort(-s,kind="stable")[:21]
            best=best[s[best]>.1]
            edges.extend((int(i),start+j) for i in best)
            weights.extend(s[best])
    np.savez(args.output,genes=genes,pert_names=genes,edges=np.asarray(edges).T,weights=np.asarray(weights,np.float32))
    np.save(args.output.with_suffix(".npy"),emb)
    print("Verified aliases",aliases,"seeded fallback genes",len(unknown),"remaining fallback targets",
          sorted(set(json.loads((args.view.parent/"split_manifest.json").read_text())["perturbations"])&set(genes[unknown])))


if __name__=="__main__":
    main()
