"""Fit the published single-prior RNA MORPH model on a frozen Track 1 fold."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import tomllib

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.baselines.perturbation_baselines import _atomic_write_h5ad
from workflows.model_runs import add_point_run_arguments, begin_population_model_run
from workflows.run_contract import file_checksum


def load_permitted_rows(path, rows, width):
    """Read CSR values only for the selected cells, coalescing adjacent reads."""
    output = np.empty((len(rows), width), dtype=np.float32)
    with h5py.File(path) as source:
        x = source["X"]
        if x.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected frozen CSR expression")
        indptr = x["indptr"][:]
        data, indices = x["data"], x["indices"]
        for offset in range(0, len(rows), 2048):
            part = rows[offset:offset+2048]
            runs = np.split(part, np.flatnonzero(np.diff(part) != 1) + 1)
            spans = [slice(indptr[r[0]], indptr[r[-1]+1]) for r in runs]
            local_ptr = np.r_[0, np.cumsum(indptr[part+1] - indptr[part])]
            matrix = sparse.csr_matrix((np.concatenate([data[s] for s in spans]),
                                        np.concatenate([indices[s] for s in spans]), local_ptr),
                                       shape=(len(part),width))
            output[offset:offset+len(part)] = matrix.toarray()
    return torch.from_numpy(output).to("cuda")


def atomic_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def grouped_batches(groups, size, rng):
    """Random same-condition full batches, as in the released SCDATA_sampler."""
    batches = []
    for group in groups:
        rows = rng.permutation(group)
        batches.extend(rows[:len(rows)//size*size].reshape(-1,size))
    return np.asarray(batches)[rng.permutation(len(batches))]


def epoch_loss(model, optimizer, kernel, batch_rows, expr, control_pairs, labels, features, alpha, beta):
    training = optimizer is not None
    model.train(training)
    running = torch.zeros((), dtype=torch.double, device="cuda")
    for rows in torch.as_tensor(batch_rows, device="cuda"):
        x = expr[control_pairs[rows]].double()
        y = expr[rows].double()
        c = features[labels[rows]]
        pred, recon, mu, logvar = model(x, c, torch.full_like(c, torch.nan))
        pred_mmd = kernel(pred,y)
        ctrl_mmd = kernel(recon,x)
        kl = -0.5 * (logvar - mu.square() - logvar.exp() + 1).sum() / len(rows)
        loss = ctrl_mmd + alpha * pred_mmd + beta * kl
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 0.5)
            optimizer.step()
        running += loss.detach()
    value = running.item()/len(batch_rows)
    if not np.isfinite(value):
        raise ValueError("Nonfinite MORPH loss")
    return value


def main():
    dataset = "replogle-weissman-2022-k562-essential"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[dataset], default=dataset)
    parser.add_argument("--fold", choices=range(5), type=int, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    add_point_run_arguments(parser)
    args = parser.parse_args()
    declaration = ROOT / "configs/models/morph.toml"
    conf = tomllib.loads(declaration.read_text())
    settings, revision = conf["training"], conf["implementation"]["revision"]
    upstream = args.upstream.resolve()
    if args.seed != settings["seed"] or file_checksum(args.features) != conf["input"]["features_sha256"]:
        raise ValueError("Incorrect seed or gene prior")
    if subprocess.check_output(["git","-C",upstream,"rev-parse","HEAD"],text=True).strip() != revision:
        raise ValueError("Incorrect MORPH revision")
    subprocess.run(["git","-C",upstream,"diff","--quiet","HEAD","--","morph"],check=True)
    sys.path.insert(0,str(upstream/"morph"))
    from model import MORPH
    from utils import MMD_loss
    experiment = ROOT / "configs/experiments" / (dataset + "-perturbation-generalization.json")
    frozen = json.loads(experiment.read_text())
    run = begin_population_model_run(args,repository_root=ROOT,model_id="morph",environment="models/pixi.lock#gears",
        configuration=settings,additional_inputs={"adapter": Path(__file__), "declaration": declaration,
        "features": args.features, "experiment": experiment, "model": upstream/"morph/model.py",
        "loss": upstream/"morph/utils.py", "recipe":upstream/"morph/train.py"})
    if run.skipped:
        print("Verified completed fold",run.handle.directory)
        return
    split = json.loads(run.split_manifest_path.read_text())
    if not (file_checksum(run.raw_path) == split["model_view"]["sha256"] == frozen["model_view_artifact"]["sha256"]):
        raise ValueError("Incorrect frozen expression view")
    spec = split["folds"][args.fold]
    targets = [*spec["train"], *spec["val"], *spec["test"]]
    if len(targets)!=1352 or set(targets)!=set(frozen["perturbations"]):
        raise ValueError("Incorrect frozen partitions")
    data = ad.read_h5ad(run.raw_path,backed="r")
    try:
        labels = data.obs.perturbation.astype(str)
        genes = data.var_names.copy()
        counts = labels.value_counts()
        permitted = np.flatnonzero(labels.isin(["control",*spec["train"],*spec["val"]]))
        local_labels = labels.iloc[permitted].to_numpy()
    finally:
        data.file.close()
    if len(genes)!=8563 or not genes.is_unique or counts[targets].min()<50:
        raise ValueError("Incorrect frozen gene or condition coverage")
    lookup = pd.Index(targets)
    with np.load(args.features,allow_pickle=False) as archive:
        idx = pd.Index(archive["targets"]).get_indexer(targets)
        if (idx<0).any():
            raise ValueError("Incomplete gene prior")
        prior = archive["genept"][idx]
    if prior.shape!=(1352,3072) or not np.isfinite(prior).all() or not prior.any(axis=1).all():
        raise ValueError("Invalid GenePT v2 rows")
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    expr = load_permitted_rows(run.raw_path,permitted,len(genes))
    controls = np.flatnonzero(local_labels=="control")
    if not len(controls): raise ValueError("Missing controls")
    control_pairs = torch.as_tensor(np_rng.choice(controls,len(permitted),replace=True),device="cuda")
    encoded = torch.as_tensor(lookup.get_indexer(local_labels),device="cuda")
    features = torch.as_tensor(prior,device="cuda",dtype=torch.double)
    train, val = ([np.flatnonzero(local_labels==target) for target in spec[k]] for k in ("train","val"))
    model = MORPH(len(genes),features.shape[1],argparse.Namespace(**settings),"cuda").double().to("cuda")
    optimizer = torch.optim.Adam(model.parameters(),lr=settings["learning_rate"])
    kernel = MMD_loss(fix_sigma=settings["mmd_sigma"],kernel_num=settings["kernel_num"])
    epochs, size = settings["epochs"], settings["batch_size"]
    alpha = torch.cat((torch.zeros(5),torch.linspace(0,2,45),torch.full((50,),2))).tolist()
    beta = torch.cat((torch.zeros(10),torch.linspace(0,2,90))).tolist()
    last, selected = run.checkpoint_dir/"last.pt", run.checkpoint_dir/"selected.pt"
    epoch0, best, best_epoch = 0, float("inf"), 0
    history = []
    if last.exists() and not args.force:
        state = torch.load(last,map_location="cuda",weights_only=False)
        if state["resolved"]!=run.handle.resolved_sha256: raise ValueError("Checkpoint provenance mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        np_rng.bit_generator.state = state["numpy_rng"]
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        best, best_epoch, epoch0, history = state["best"],state["best_epoch"],state["epoch"],state["history"]
        if not selected.is_file(): raise ValueError("Selected checkpoint is missing")
    print("permitted cells",len(permitted),"training batches",sum(len(g)//size for g in train),
          "validation batches",sum(len(g)//size for g in val),"resume epoch",epoch0,flush=True)
    for epoch in range(epoch0,epochs):
        if epoch-best_epoch >= settings["patience"]: break
        t = time.monotonic()
        loss = epoch_loss(model,optimizer,kernel,grouped_batches(train,size,np_rng),expr,control_pairs,
                          encoded,features,alpha[epoch],beta[epoch])
        with torch.no_grad():
            validation = epoch_loss(model,None,kernel,grouped_batches(val,size,np_rng),expr,control_pairs,
                                    encoded,features,1.,1.)
        if validation<best:
            best, best_epoch = validation,epoch+1
            atomic_checkpoint(selected,{"model":model.state_dict(),"epoch":best_epoch,"validation":best})
        history.append(dict(epoch=epoch+1,training_loss=loss,validation_loss=validation,
                            seconds=time.monotonic()-t))
        atomic_checkpoint(last,dict(resolved=run.handle.resolved_sha256,model=model.state_dict(),
                    optimizer=optimizer.state_dict(),cuda_rng=torch.cuda.get_rng_state(),
                    numpy_rng=np_rng.bit_generator.state,best=best,best_epoch=best_epoch,epoch=epoch+1,history=history))
        print(f"epoch={epoch+1} validation={validation:.6f} seconds={history[-1]['seconds']:.2f}",flush=True)
    model.load_state_dict(torch.load(selected,weights_only=True)["model"])
    model.eval()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    names = np.repeat(spec["test"],counts.loc[spec["test"]].to_numpy())
    out = np.empty((len(names),len(genes)),dtype=np.float32)
    offset = 0
    with torch.inference_mode():
        for target in spec["test"]:
            n = int(counts[target])
            chosen = rng.choice(controls,n,replace=True)
            for batch in range(0,n,size):
                ids = chosen[batch:batch+size]
                x = expr[torch.as_tensor(ids,device="cuda")].double()
                c = features[lookup.get_loc(target)].expand(len(ids),-1)
                pred,_,_,_ = model(x,c,torch.full_like(c,torch.nan))
                out[offset:offset+len(ids)] = pred.float().cpu().numpy()
                offset += len(ids)
    if offset!=len(names) or not np.isfinite(out).all(): raise ValueError("Incomplete or nonfinite predictions")
    _atomic_write_h5ad(ad.AnnData(out,obs=pd.DataFrame({"perturbation":names},index=[f"morph-{i}" for i in range(len(names))]),
                                  var=pd.DataFrame(index=genes)),run.prediction_path)
    pd.DataFrame(history).to_csv(run.metrics_path,index=False)
    timing = run.handle.directory/"logs/timing.json"
    timing.write_text(json.dumps(dict(seconds=time.monotonic()-start,epochs=len(history),selected_epoch=best_epoch,
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,cells=len(names),genes=len(genes))))
    run.complete(implementation_revision="uhlerlab/MORPH@"+revision,checkpoints=[selected,last],extra_artifacts={"timing":timing})


if __name__=="__main__":
    main()
