"""Summarise completed test and profiling artifacts, never substitute missing data."""
import argparse, json, statistics as st, math
from pathlib import Path
from common import *
from benchmark_supplement import expected_runs,marker,validate_run

METRICS=("precision","recall","map50","map5095")
def summary_metrics(rows,keys,metrics):
    groups={}
    for r in rows:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    result=[]
    for group,rr in sorted(groups.items()):
        row=dict(zip(keys,group));row["n"]=len(rr)
        for m in metrics:
            x=[r[m] for r in rr]
            row[m+"_mean"]=st.mean(x);row[m+"_sd"]=st.stdev(x) if len(x)>1 else None
        result.append(row)
    return result

def analyse(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    test=[];profiles=[];history=[];missing_train=[];missing_profile=[]
    info=json.loads((root/"dataset_info.json").read_text())
    manifest=info["manifest_sha256"];phash=info["profile_ids_sha256"]
    if path_sha(root/"split_manifest.csv")!=manifest or path_sha(root/"profile_image_ids.csv")!=phash:raise ValueError("Manifest hash mismatch")
    for seed in SEEDS:
        for model,size in CONFIGS:
            cfg=configuration_dir(root,"T4",model,size,seed,EPOCHS)
            cases=[("epoch3","fp32",cfg/"best_through_epoch3.pt"),("epoch10","fp32",cfg/"train/weights/best.pt")]
            if seed==42:cases.append(("epoch10","fp16",cfg/"train/weights/best.pt"))
            key=f"{model}-{size}-seed{seed}"
            complete=True
            for tag,mode,ckpt in cases:
                p=cfg/f"test_{tag}_{mode}.json"
                if not p.exists() or not ckpt.exists():complete=False;continue
                r=json.loads(p.read_text())
                if (r["model"],r["size"],r["seed"],r["checkpoint_tag"],r["precision_mode"],r["checkpoint_sha256"],r["manifest_sha256"])!=(model,size,seed,tag,mode,path_sha(ckpt),manifest):raise ValueError("Test provenance mismatch")
                test.append(r)
            if not complete:missing_train.append(key)
            h=cfg/"train/results.csv"
            if h.exists():
                for row in csv_read(h):
                    history.append({"model":model,"size":size,"seed":seed,**{k.strip():v for k,v in row.items()}})
            if seed!=42:continue
            ckpt=cfg/"train/weights/best.pt";d=cfg/"profiles"
            paths=[marker(d,*t) for t in expected_runs()]
            if not ckpt.exists() or not all(p.exists() for p in paths):
                missing_profile.append(f"{model}-{size}");continue
            sha=path_sha(ckpt);rr=[validate_run(p,sha,manifest,phash) for p in paths]
            if len({r["gpu_uuid"] for r in rr})!=1: raise ValueError("Mixed GPU profile series")
            profiles.extend(rr)
    if test:
        csv_write(out/"test_metrics_all.csv",test)
        csv_write(out/"test_seed_summary.csv",summary_metrics([r for r in test if r["precision_mode"]=="fp32"],("model","size","checkpoint_tag"),METRICS))
        deltas=[]
        for a in test:
            if a["precision_mode"]!="fp32" or a["checkpoint_tag"]!="epoch3":continue
            for b in test:
                if (b["model"],b["size"],b["seed"],b["checkpoint_tag"],b["precision_mode"])==(a["model"],a["size"],a["seed"],"epoch10","fp32"):
                    deltas.append({"model":a["model"],"size":a["size"],"seed":a["seed"],**{m+"_delta":b[m]-a[m] for m in METRICS}})
        if deltas:csv_write(out/"paired_training_duration.csv",deltas)
        precision=[]
        for a in test:
            if (a["seed"],a["checkpoint_tag"],a["precision_mode"])!=(42,"epoch10","fp32"):continue
            for b in test:
                if (b["model"],b["size"],b["seed"],b["checkpoint_tag"],b["precision_mode"])==(a["model"],a["size"],42,"epoch10","fp16"):
                    precision.append({"model":a["model"],"size":a["size"],**{m+"_fp16_minus_fp32":b[m]-a[m] for m in METRICS}})
        if precision:csv_write(out/"paired_precision_accuracy.csv",precision)
    if history:
        fields=list(dict.fromkeys(k for r in history for k in r));csv_write(out/"training_history_all.csv",history,fields)
    if profiles:
        csv_write(out/"profiles_all.csv",profiles)
        summ=summary_metrics(profiles,("model","size","precision_mode","workload"),("actual_fps","mean_power_w","energy_j_per_image","idle_power_w","missed_deadlines","min_temperature_c","max_temperature_c"))
        for r in summ:
            r["carbon_g_per_1000_images_400"]=r["energy_j_per_image_mean"]*1000*400/3600000
            # Continuous operation scenario only if paced workload actually sustains rate.
            r["paced_annual_board_energy_kwh"]=r["mean_power_w_mean"]*8760/1000 if r["workload"]=="paced10" and r["missed_deadlines_mean"]==0 and r["actual_fps_mean"]>=9.99 else None
        csv_write(out/"profile_summary.csv",summ)
        paired=[]
        for a in profiles:
            if a["precision_mode"]!="fp32":continue
            for b in profiles:
                if (b["model"],b["size"],b["repeat"],b["workload"],b["precision_mode"])==(a["model"],a["size"],a["repeat"],a["workload"],"fp16"):
                    paired.append({"model":a["model"],"size":a["size"],"repeat":a["repeat"],"workload":a["workload"],"energy_reduction_fraction":1-b["energy_j_per_image"]/a["energy_j_per_image"],"fps_fp16_minus_fp32":b["actual_fps"]-a["actual_fps"]})
        if paired:csv_write(out/"paired_precision_energy.csv",paired)
    status={"training_and_test_complete":len(CONFIGS)*len(SEEDS)-len(missing_train),"expected_training_runs":len(CONFIGS)*len(SEEDS),"missing_training_or_test":missing_train,"test_evaluations":len(test),"expected_test_evaluations":len(CONFIGS)*(2*len(SEEDS)+1),
            "profile_configurations_complete":len(CONFIGS)-len(missing_profile),"expected_profile_configurations":len(CONFIGS),"profile_runs":len(profiles),"expected_profile_runs":len(CONFIGS)*len(expected_runs()),"missing_profile_configurations":missing_profile,"complete":not missing_train and not missing_profile}
    json_write(out/"status.json",status);print(json.dumps(status,indent=2))
    return status
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--dest",required=True);a=p.parse_args();analyse(a.output,a.dest)
