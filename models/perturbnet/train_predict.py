"""Fit fold-local scVI and the published GO-conditioned PerturbNet flow; export native cells."""
import argparse
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from models.perturbnet.time_fold import go_table, scvi_module
from workflows.model_runs import add_point_run_arguments, begin_population_model_run
from workflows.run_contract import file_checksum

DATASET="replogle-weissman-2022-k562-essential"
REV="welch-lab/PerturbNet@e1375b2ca71c87d5b7277c45648ed06fe335a38d"
BATCH=128


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",default=DATASET,choices=[DATASET])
    parser.add_argument("--fold",type=int,required=True,choices=range(5))
    for key in ["counts","assets","upstream","scvi"]:
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--timing-only",action="store_true")
    add_point_run_arguments(parser)
    args=parser.parse_args()
    if args.seed!=42 or torch.cuda.device_count()!=1:
        raise ValueError("One GPU and seed 42 required")
    if args.timing_only:
        args.runs_root=args.runs_root/"timing"
    sys.path.insert(0,str(args.upstream.resolve()))
    from perturbnet.genotypevae.genotypeVAE import GenotypeVAE
    from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow
    from perturbnet.net2net.modules.flow.loss import NLL
    from perturbnet.pytorch_scvi.scvi_generate_z import scvi_predictive_z
    run=begin_population_model_run(args,repository_root=ROOT,model_id="perturbnet",
        environment="models/pixi.lock#gears + scvi-tools==0.7.1 torch modules",configuration=dict(
            seed=42,scvi_epochs=500,flow_epochs=45,batch=BATCH,scvi_latent=10,flows=20,hidden=1024,
            cf_annotation=["GO:0006338","GO:0000812","GO:0005634","GO:0005694"],timing=args.timing_only),
        additional_inputs={"count_matrix":args.counts/"counts.npy","count_conditions":args.counts/"conditions.npy",
            "genotype_checkpoint":args.assets/"model_params.pt","adapter":Path(__file__),
            "modules_adapter":ROOT/"models/perturbnet/time_fold.py","scvi_source":args.assets/"scvi071.whl",
            "flow_source":args.upstream/"perturbnet/net2net/modules/flow/flatflow.py"})
    if run.skipped:
        print("Verified completed fold",flush=True);return
    start=time.monotonic()
    torch.manual_seed(42); np.random.seed(42);random.seed(42)
    rng=np.random.default_rng(42)
    split=json.loads(run.split_manifest_path.read_text())
    spec=split["folds"][args.fold]
    if file_checksum(run.raw_path)!=split["model_view"]["sha256"]:
        raise ValueError("Frozen expression hash mismatch")
    with h5py.File(run.raw_path) as f:
        genes=f["var/gene_name"].asstr()[:]
        grp=f["obs/condition"]
        labels=grp["categories"].asstr()[:][grp["codes"][:]]
    targets=split["perturbations"]
    sizes=pd.Series(labels).value_counts()
    counts=np.load(args.counts/"counts.npy",mmap_mode="r")
    dev=np.load(args.counts/"conditions.npy")
    expected={"ctrl",*[g+"+ctrl" for g in spec["train"]+spec["val"]]}
    if (set(dev)!=expected or counts.shape!=(len(dev),8563) or
        pd.Series(dev).value_counts().to_dict()!={g:int(sizes[g]) for g in expected}):
        raise ValueError("Incorrect development pool")
    lookup={g+"+ctrl":i+1 for i,g in enumerate(targets)}
    lookup["ctrl"]=0
    code=torch.tensor([lookup[g] for g in dev],device="cuda")
    lib=np.concatenate([np.log(counts[i:i+1024].sum(1)) for i in range(0,len(counts),1024)])
    mean,var=float(lib.mean()),float(lib.var())
    if not np.isfinite(mean+var) or var<=0:
        raise ValueError("Invalid training library sizes")
    vae=scvi_module(args.scvi.resolve())
    adam=torch.optim.Adam(vae.parameters(),lr=1e-3,eps=.01)
    gen=GenotypeVAE().cuda().eval()
    gen.load_state_dict(torch.load(args.assets/"model_params.pt",weights_only=True,map_location="cuda"))
    ann=go_table(args.assets,targets)
    with torch.no_grad():
        gm,gl=gen.encode(ann)
    def batch_x(idx):
        return torch.as_tensor(np.asarray(counts[idx],dtype=np.float32),device="cuda")
    history=[]
    checkpoint=run.checkpoint_dir
    checkpoint.mkdir(parents=True,exist_ok=True)
    def fit_stage(name,model,optimizer,epochs,objective):
        total=0;measured=0;measured_seconds=0.
        for epoch in range(1 if args.timing_only else epochs):
            order=rng.permutation(len(dev))
            acc=torch.zeros((),device="cuda")
            for offset in range(0,len(order),BATCH):
                ids=order[offset:offset+BATCH]
                if len(ids)==1:  # BatchNorm needs two rows. Include the singleton in the preceding batch.
                    continue
                if len(order)-offset==BATCH+1:
                    ids=order[offset:]
                if total==5:
                    torch.cuda.synchronize();t=time.monotonic()
                optimizer.zero_grad()
                loss=objective(ids,epoch)
                loss.backward();optimizer.step()
                acc+=loss.detach()*len(ids)
                total+=1
                if total>5:measured+=1
                if args.timing_only and total==65:break
            value=acc.item()
            if not np.isfinite(value):
                raise ValueError(f"{name} produced nonfinite loss at epoch {epoch}")
            history.append(dict(stage=name,epoch=epoch+1,loss_sum=value))
            if (epoch+1)%10==0 or epoch==0:print(name,"epoch",epoch+1,"/",epochs,flush=True)
        torch.cuda.synchronize();measured_seconds=time.monotonic()-t
        torch.save(model.state_dict(),checkpoint/(name+".pt"))
        model.load_state_dict(torch.load(checkpoint/(name+".pt"),map_location="cuda",weights_only=True))
        model.eval()
        return measured_seconds/measured,total
    def ae_step(ids,epoch):
        x=batch_x(ids)
        n=len(ids)
        rec,kl,_=vae(x,torch.full((n,1),mean,device="cuda"),torch.full((n,1),var,device="cuda"),
                     torch.zeros((n,1),dtype=torch.long,device="cuda"))
        return (rec+min(1.,epoch/400)*kl).mean()
    ae_sec,ae_n=fit_stage("scvi",vae,adam,500,ae_step)
    with torch.no_grad():
        means=[];scales=[];libraries=[]
        for i in range(0,len(dev),256):
            x=batch_x(slice(i,i+256))
            zm,zv,_=vae.z_encoder(torch.log1p(x),None)
            means.append(zm);scales.append(zv.sqrt())
            libraries.append(vae.sample_from_posterior_l(x,give_mean=False))
        zmean,zscale,libraries=map(torch.cat,(means,scales,libraries))
    flow=ConditionalFlatCouplingFlow(in_channels=10,conditioning_dim=10,embedding_dim=10,hidden_dim=1024,
        hidden_depth=2,n_flows=20,activation="none",conditioning_depth=2,conditioner_use_bn=True).cuda()
    opt=torch.optim.Adam(flow.parameters(),lr=4.5e-6,betas=(.5,.9),amsgrad=True)
    nll=NLL()
    def flow_step(ids,epoch):
        z=zmean[ids]+torch.randn_like(zscale[ids])*zscale[ids]
        c=gen.sampling(gm[code[ids]],gl[code[ids]])
        out,ld=flow(z[:,:,None,None],c)
        return nll(out,ld)[0]
    flow_sec,flow_n=fit_stage("flow",flow,opt,45,flow_step)
    decoder=scvi_predictive_z(SimpleNamespace(model=vae))
    predictions=[]; names=[]
    export_start=time.monotonic()
    with torch.no_grad():
        for g in spec["test"]:
            n=int(sizes[g+"+ctrl"])
            key=lookup[g+"+ctrl"]
            for start_i in range(0,n,128):
                k=min(128,n-start_i)
                c=gen.sampling(gm[key].expand(k,-1),gl[key].expand(k,-1))
                z=flow.sample(c).reshape(k,10)
                l=libraries[rng.integers(len(dev),size=k)]
                draws=decoder.posterior_predictive_sample_from_Z(z,l,batch_size=k).astype("float32")
                totals=draws.sum(1,keepdims=True)
                # Scanpy normalize_total leaves all-zero draws at zero.
                predictions.append(np.log1p(draws*10000/np.maximum(totals,1)))
                names.extend([g]*k)
    out=ad.AnnData(np.vstack(predictions),obs=pd.DataFrame({"perturbation":names},
        index=[f"perturbnet-{i}" for i in range(len(names))]),var=pd.DataFrame(index=genes))
    _atomic_write_h5ad(out,run.prediction_path)
    pd.DataFrame(history).to_csv(run.metrics_path,index=False)
    elapsed=time.monotonic()-start
    batches=(len(dev)+BATCH-1)//BATCH
    projection=(elapsed+max(0,500*batches-ae_n)*ae_sec+max(0,45*batches-flow_n)*flow_sec)/3600
    stats=dict(seconds=elapsed,projected_hours=projection,scvi_steps=ae_n,flow_steps=flow_n,
               export_seconds=time.monotonic()-export_start,peak_reserved_bytes=torch.cuda.max_memory_reserved())
    timing=run.handle.directory/"logs/resource-gate.json"
    timing.write_text(json.dumps(stats,indent=2)+"\n")
    print(stats,flush=True)
    run.complete(implementation_revision=REV,checkpoints=[checkpoint/"scvi.pt",checkpoint/"flow.pt"],
                 extra_artifacts={"resources":timing})


if __name__=="__main__":
    main()
