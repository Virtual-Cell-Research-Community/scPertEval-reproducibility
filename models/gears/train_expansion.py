"""Fit either published GEARS-family genetic recipe on a frozen Track 1 fold."""
import argparse
import importlib.util
import json
import math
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
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from workflows.model_runs import add_point_run_arguments, begin_point_model_run
from workflows.run_contract import file_checksum

DATASET="replogle-weissman-2022-k562-essential"
REVISIONS={"scelmo-gears":"HelloWorldLTY/scELMo@2bdbb6a80e5e184324209db0856e744dd784dcb5",
           "attentionpert":"BaiDing1234/AttentionPert@8746d1a7f29c06784321340da19c8a8f42fa4eaf"}


def read_development(raw, spec, processed):
    dev=["ctrl",*[g+"+ctrl" for g in spec["train"]+spec["val"]]]
    with h5py.File(raw) as f, h5py.File(processed) as ref:
        genes=f["var/gene_name"].asstr()[:].astype(str)
        node=f["obs/condition"]
        labels=node["categories"].asstr()[:][node["codes"][:]]
        keep=np.isin(labels,dev)
        refidx=ref["obs"].attrs["_index"]
        if not np.array_equal(f["obs/cell_barcode"][:],ref["obs"][refidx][:]):
            raise ValueError("GEARS reference cell mismatch")
        if not np.array_equal(genes,ref["var/gene_name"].asstr()[:]):
            raise ValueError("GEARS gene order mismatch")
        ptr=f["X/indptr"][:]
        chunks=[]
        for start in range(0,len(labels),1024):
            stop=min(len(labels),start+1024)
            a,b=ptr[start],ptr[stop]
            chunk=sparse.csr_matrix((f["X/data"][a:b],f["X/indices"][a:b],ptr[start:stop+1]-a),
                                    shape=(stop-start,len(genes)))
            chunks.append(chunk[keep[start:stop]])
        matrix=sparse.vstack(chunks,format="csr")
        filters={};de={}
        for g in dev[1:]:
            key="K562_"+g+"_1+1"
            filters[g]=ref["uns/non_zeros_gene_idx"][key][:]
            if g[:-5] in spec["val"]:
                top=ref["uns/rank_genes_groups_cov_all"][key].asstr()[:20]
                de[g]=np.flatnonzero(np.isin(genes,top))
                if len(de[g])!=20:
                    raise ValueError(f"Incorrect selection DE panel for {g}")
    return matrix, labels[keep], genes, filters, de


def coexpression(matrix, train):
    n=len(train);p=matrix.shape[1]
    total=torch.zeros(p,device="cuda",dtype=torch.float64)
    gram=torch.zeros((p,p),device="cuda",dtype=torch.float64)
    for i in range(0,n,512):
        x=torch.tensor(matrix[train[i:i+512]].toarray(),device="cuda",dtype=torch.float64)
        total+=x.sum(0)
        gram.addmm_(x.T,x)
    gram-=total[:,None]*total[None,:]/n
    sd=gram.diagonal().clamp(min=0).sqrt()
    cor=(gram/(sd[:,None]*sd[None,:])).abs().nan_to_num().cpu().numpy()
    order=np.argsort(cor,axis=1)[:,-21:]
    dst=np.repeat(np.arange(p),21)
    src=order.ravel()
    weight=cor[dst,src]
    keep=weight>.4
    return torch.as_tensor(np.stack([src[keep],dst[keep]])),torch.tensor(weight[keep],dtype=torch.float32)


def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=REVISIONS,required=True)
    parser.add_argument("--dataset",default=DATASET,choices=[DATASET])
    parser.add_argument("--fold",type=int,choices=range(5),required=True)
    for key in ["upstream","features","processed"]:
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--timing-only",action="store_true")
    add_point_run_arguments(parser)
    args=parser.parse_args()
    if args.seed!=42 or torch.cuda.device_count()!=1:
        raise ValueError("One GPU and seed 42 required")
    start=time.monotonic()
    att=args.model=="attentionpert"
    source=args.upstream/("attnpert" if att else "Perturbation Analysis/gears")
    batch=128 if att else 32
    inputs={"adapter":Path(__file__),"features":args.features,"model_source":source/"model.py",
            "loss_source":source/"utils.py","processed":args.processed}
    if att:
        inputs["gene2vec"]=args.features.with_suffix(".npy")
    if args.timing_only:
        args.runs_root=args.runs_root/"timing"
    run=begin_point_model_run(args,repository_root=ROOT,model_id=args.model,environment="models/pixi.lock#gears",
        configuration=dict(epochs=20,batch=batch,validation="mean condition top-20 DE MSE",timing=args.timing_only,
                           revision=REVISIONS[args.model],seed=42,lr=.001,weight_decay=.0005,step_lr=.5),
        additional_inputs=inputs)
    if run.skipped:
        print("Verified completed fold",flush=True);return
    np.random.seed(42);random.seed(42);torch.manual_seed(42)
    split=json.loads(run.split_manifest_path.read_text())
    if file_checksum(run.raw_path)!=split["model_view"]["sha256"]:
        raise ValueError("Frozen expression hash mismatch")
    spec=split["folds"][args.fold]
    x,labels,genes,filters,de=read_development(run.raw_path,spec,args.processed)
    ctr=np.flatnonzero(labels=="ctrl")
    train=np.flatnonzero(np.isin(labels,["ctrl",*[g+"+ctrl" for g in spec["train"]]]))
    val=np.flatnonzero(np.isin(labels,[g+"+ctrl" for g in spec["val"]]))
    assert len(genes)==8563 and len(split["perturbations"])==1352 and len(train)+len(val)==x.shape[0]
    rng=np.random.RandomState(42)
    paired=rng.choice(ctr,len(labels))
    paired[ctr]=ctr
    ref=torch.as_tensor(np.asarray(x[ctr].mean(0)).ravel(),device="cuda")
    feat=np.load(args.features,allow_pickle=False)
    if not np.array_equal(feat["genes"],genes):
        raise ValueError("Feature alignment changed")
    names=feat["pert_names"].tolist()
    mapping={g:i for i,g in enumerate(names)}
    if set(split["perturbations"])-mapping.keys():
        raise ValueError("Missing targets")
    config=dict(num_genes=len(genes),num_perts=len(names),hidden_size=64,num_go_gnn_layers=1,
                decoder_hidden_size=16,num_gene_gnn_layers=1,uncertainty=False,device="cuda",
                G_go=torch.from_numpy(feat["edges"]),G_go_weight=torch.from_numpy(feat["weights"]),
                no_perturb=False,cell_fitness_pred=False)
    if att:
        sys.path.insert(0,str(args.upstream.resolve()))
        from attnpert.model import PL_PW_non_add_Model
        from attnpert.utils import loss_fct
        config.update(gene2vec_args={"gene2vec_file":str(args.features.with_suffix(".npy"))},
            pert_local_min_weight=.75,pert_local_conv_K=1,pert_weight_heads=2,pert_weight_head_dim=64,
            pert_weight_act="softmax",non_add_beta=.05)
        model=PL_PW_non_add_Model(config)
    else:
        config["G_coexpress"],config["G_coexpress_weight"]=coexpression(x,train)
        config["gene_emb"]=feat["emb"]
        model=load_file("scelmo_model",source/"model.py").GEARS_Model(config)
        loss_fct=load_file("scelmo_utils",source/"utils.py").loss_fct
    model.cuda()
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0005)
    schedule=torch.optim.lr_scheduler.StepLR(optimizer,step_size=1,gamma=.5)
    indices=np.array([mapping[g[:-5]] if g!="ctrl" else -1 for g in labels])

    def forward(base, ids):
        n=len(ids)
        data=torch.as_tensor(x[base].toarray(),device="cuda")
        g=SimpleNamespace(batch=torch.arange(n,device="cuda").repeat_interleave(len(genes)))
        if att:
            flags=torch.zeros_like(data)
            rows=np.flatnonzero(ids>=0)
            flags[rows,ids[rows]]=1
            g.x=torch.stack((data,flags),dim=-1).reshape(-1,2)
            return model(g,is_train=model.training)
        g.x=data.reshape(-1,1)
        g.pert_idx=[[int(i)] for i in ids]
        return model(g)

    history=[]
    best=float("inf")
    ckpt=run.checkpoint_dir/"best.pt"
    run.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    timing={}
    for epoch in range(1 if args.timing_only else 20):
        model.train()
        order=rng.permutation(train)
        batches=len(order)//batch
        take=min(batches,28) if args.timing_only else batches
        for step in range(take):
            if step==4:
                torch.cuda.synchronize(); baseline=time.monotonic()
            idx=order[step*batch:(step+1)*batch]
            optimizer.zero_grad()
            pred=forward(paired[idx],indices[idx])
            y=torch.as_tensor(x[idx].toarray(),device="cuda")
            loss=loss_fct(pred,y,labels[idx],ctrl=ref,direction_lambda=.1,dict_filter=filters)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(),1.)
            optimizer.step()
            if step and step%500==0:
                print("Epoch",epoch+1,"step",step,"of",batches,flush=True)
        torch.cuda.synchronize()
        step_seconds=(time.monotonic()-baseline)/(take-4)
        timing["training_hours"]=20*batches*step_seconds/3600
        print("Measured training seconds per step",step_seconds,"projected training hours",timing["training_hours"],flush=True)
        if args.timing_only and timing["training_hours"]>24:
            (run.handle.directory/"logs/resource-gate.json").write_text(json.dumps(timing))
            return
        schedule.step()
        model.eval()
        sums={};counts={}
        with torch.no_grad():
            t=time.monotonic()
            for offset in range(0,len(val),batch):
                idx=val[offset:offset+batch]
                pred=forward(paired[idx],indices[idx]).cpu().numpy()
                truth=x[idx].toarray()
                for g in np.unique(labels[idx]):
                    mask=labels[idx]==g
                    delta=(pred[mask][:,de[g]]-truth[mask][:,de[g]]).sum(0,dtype=np.float64)
                    sums[g]=sums.get(g,0)+delta
                    counts[g]=counts.get(g,0)+mask.sum()
            timing["validation_hours"]=20*(time.monotonic()-t)/3600
        metric=float(np.mean([np.mean((sums[g]/counts[g])**2) for g in sums]))
        if not np.isfinite(metric) or len(sums)!=len(spec["val"]):
            raise ValueError("Invalid validation summary")
        if metric<best:
            best=metric;torch.save(model.state_dict(),ckpt)
        history.append(dict(epoch=epoch+1,validation_mse_de=metric))
        print("Epoch",epoch+1,"validation DE MSE",metric,flush=True)
    model.load_state_dict(torch.load(ckpt,map_location="cuda",weights_only=True))
    model.eval()
    out=[]
    t=time.monotonic()
    with torch.no_grad():
        for g in spec["test"]:
            chosen=rng.choice(ctr,300)
            values=[forward(i,np.full(len(i),mapping[g])).cpu().numpy() for i in np.array_split(chosen,math.ceil(300/batch))]
            out.append(np.concatenate(values).mean(0))
    timing["export_seconds"]=time.monotonic()-t
    pred=ad.AnnData(np.stack(out),obs=pd.DataFrame({"perturbation":spec["test"]},index=spec["test"]),
                    var=pd.DataFrame(index=genes))
    _atomic_write_h5ad(pred,run.prediction_path)
    pd.DataFrame(history).to_csv(run.metrics_path,index=False)
    timing["seconds"]=time.monotonic()-start
    timing["peak_reserved_bytes"]=torch.cuda.max_memory_reserved()
    timing["projected_hours"]=(timing["seconds"]/3600+(batches*20-take)*step_seconds/3600+
                               19*timing["validation_hours"]/20) if args.timing_only else timing["seconds"]/3600
    stats=run.handle.directory/"logs/resource-gate.json"
    stats.write_text(json.dumps(timing,indent=2)+"\n")
    print(json.dumps(timing),flush=True)
    run.complete(implementation_revision=REVISIONS[args.model],checkpoints=[ckpt],extra_artifacts={"resources":stats})


if __name__=="__main__":
    main()
