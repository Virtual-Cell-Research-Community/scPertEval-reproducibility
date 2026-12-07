"""Measure the two published PerturbNet training stages on a fold-local raw-count matrix."""
import argparse
import hashlib
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
from scipy import sparse
import torch


def scvi_module(source):
    # Load the pinned torch module without initializing optional scVI data/CLI integrations.
    for name in ("scvi","scvi.core","scvi.core.modules"):
        package=types.ModuleType(name)
        package.__path__=[str(source.joinpath(*name.split(".")))]
        sys.modules[name]=package
    from scvi.core.modules.vae import VAE
    return VAE(n_input=8563,n_batch=1,n_latent=10).cuda()


def go_table(assets, targets):
    checks={"gene.npy":"742043577329cae5f1f9aa2b3e90fdf14b12d781aa3a05b3eee894ea02f15c2f",
            "anno.npy":"c09f0883e0c001e6a4b9491a85c759c27b3f54ef53ab1b9966af8cb2c5b60dd1",
            "sparse_gene_anno_matrix.npz":"fd2c6e1c66be577987dfa52adef0b596db48eb8916a44a14121ee8e410a97745",
            "model_params.pt":"f2c9555bb5f3676ba0ecea3908a8d023ab4cc2f8ffd963889242374845e30854"}
    for name,sha in checks.items():
        with (assets/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=sha:
                raise ValueError(f"Unverified genotype asset {name}")
    genes=np.load(assets/"gene.npy").astype(str)
    terms=np.load(assets/"anno.npy").astype(str)
    rows=sparse.load_npz(assets/"sparse_gene_anno_matrix.npz").tocsr()
    ix={g:i for i,g in enumerate(genes)}
    matrix=np.zeros((1+len(targets),len(terms)),dtype=np.float32)
    for i,g in enumerate(targets,1):
        if g=="CFDP1":
            added=["GO:0006338","GO:0000812","GO:0005634","GO:0005694"]
            matrix[i,[list(terms).index(t) for t in added]]=1
        else:
            matrix[i]=rows[ix[g]].toarray()[0]
    if len(targets)!=1352 or not (matrix[1:].any(axis=1)).all():
        raise ValueError("Incomplete genotype annotation")
    return torch.as_tensor(matrix,device="cuda")


def measure(step, iterations):
    for i in range(5):
        step(i)
    torch.cuda.synchronize()
    start=time.monotonic()
    for i in range(iterations):
        loss=step(5+i)
    torch.cuda.synchronize()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    return (time.monotonic()-start)/iterations


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["counts","assets","upstream","scvi","split","out"]:
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--fold",type=int,required=True)
    args=parser.parse_args()
    torch.manual_seed(42); np.random.seed(42)
    if torch.cuda.device_count()!=1:
        raise ValueError("Expected one isolated GPU")
    counts=np.load(args.counts/"counts.npy",mmap_mode="r")
    labels=np.load(args.counts/"conditions.npy")
    split=json.loads(args.split.read_text())
    spec=split["folds"][args.fold]
    targets=split["perturbations"]
    if set(labels)!={"ctrl",*[g+"+ctrl" for g in spec["train"]+spec["val"]]}:
        raise ValueError("Count labels differ from development pool")
    keys={g+"+ctrl":i+1 for i,g in enumerate(targets)}
    keys["ctrl"]=0
    codes=np.array([keys[g] for g in labels])
    lib=np.concatenate([np.log1p(0.0)+np.log(np.asarray(counts[i:i+1024]).sum(1)) for i in range(0,len(counts),1024)])
    mean=torch.full((128,1),float(lib.mean()),device="cuda")
    var=torch.full_like(mean,float(lib.var()))
    batch=torch.zeros((128,1),dtype=torch.long,device="cuda")
    vae=scvi_module(args.scvi.resolve())
    adam=torch.optim.Adam(vae.parameters(),lr=1e-3,eps=.01)
    rng=np.random.default_rng(42)
    def draw():
        ix=rng.choice(len(counts),128,replace=False)
        return torch.as_tensor(counts[ix].astype("float32"),device="cuda"),ix
    def ae_step(i):
        x,_=draw()
        adam.zero_grad()
        recon,kl,_=vae(x,mean,var,batch)
        loss=(recon+.5*kl).mean()
        loss.backward();adam.step()
        return loss
    ae=measure(ae_step,60)
    print("Synchronized full-gene scVI seconds per update",ae,flush=True)
    sys.path.insert(0,str(args.upstream.resolve()))
    from perturbnet.genotypevae.genotypeVAE import GenotypeVAE
    from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow
    from perturbnet.net2net.modules.flow.loss import NLL
    gen=GenotypeVAE().cuda().eval()
    gen.load_state_dict(torch.load(args.assets/"model_params.pt",weights_only=True,map_location="cuda"))
    annotations=go_table(args.assets,targets)
    with torch.no_grad():
        mu,logvar=gen.encode(annotations)
    flow=ConditionalFlatCouplingFlow(conditioning_dim=10,embedding_dim=10,conditioning_depth=2,n_flows=20,
                in_channels=10,hidden_dim=1024,hidden_depth=2,activation="none",conditioner_use_bn=True).cuda()
    objective=NLL()
    opt=torch.optim.Adam(flow.parameters(),lr=4.5e-6,betas=(.5,.9),amsgrad=True)
    vae.eval()
    def flow_step(i):
        x,idx=draw()
        with torch.no_grad():
            z=vae.sample_from_posterior_z(x,give_mean=False)
            annot=gen.sampling(mu[codes[idx]],logvar[codes[idx]])
        opt.zero_grad()
        transformed,ld=flow(z[:,:,None,None],annot)
        loss,_=objective(transformed,ld)
        loss.backward();opt.step()
        return loss
    f=measure(flow_step,50)
    steps=math.ceil(len(counts)/128)
    stats=dict(scvi_seconds_per_step=ae,flow_seconds_per_step=f,scvi_hours=steps*500*ae/3600,
               flow_hours=steps*45*f/3600,development_cells=len(counts),genes=8563,
               peak_reserved_bytes=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name())
    print(json.dumps(stats),flush=True)
    args.out.write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    main()
