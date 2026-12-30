"""Aggregate only completed, hash-verified GPU measurements."""
import argparse, json, math, statistics as st
from pathlib import Path
from common import *

def collect(root,stage,seed,epochs,repeats,mode="fp32"):
    rows=[]; runs=[]; missing=[]; manifests=set()
    for model in MODELS:
        for size in SIZES:
            cfg=configuration_dir(root,stage,model,size,seed,epochs)
            metric=cfg/"validation_metrics.json"; ckpt=cfg/"train/weights/best.pt"
            rawdir=cfg/"profile"/mode
            paths=[rawdir/f"run_{r:02d}.json" for r in range(1,repeats+1)]
            if not metric.exists() or not ckpt.exists() or not all(p.exists() for p in paths):
                missing.append(f"{stage} {model} {size}"); continue
            m=json.loads(metric.read_text()); sha=path_sha(ckpt); manifest=m["manifest_sha256"]; manifests.add(manifest)
            if (m["stage"],m["model"],m["size"],m["seed"],m["epochs"],m["checkpoint_sha256"])!=(stage,model,size,seed,epochs,sha): raise ValueError("Metric provenance mismatch")
            measurements=[json.loads(p.read_text()) for p in paths]
            for i,r in enumerate(measurements,1):
                if (r["stage"],r["model"],r["size"],r["seed"],r["epochs"],r["repeat"],r["checkpoint_sha256"],r["manifest_sha256"],r["precision_mode"],r["images"])!=(stage,model,size,seed,epochs,i,sha,manifest,mode,1993):
                    raise ValueError("Run provenance mismatch")
                if path_sha(rawdir/f"run_{i:02d}_power.csv")!=r["power_trace_sha256"] or path_sha(rawdir/f"run_{i:02d}_idle.csv")!=r["idle_trace_sha256"]: raise ValueError("Raw trace provenance mismatch")
                runs.append({k:v for k,v in r.items() if k!="environment"})
            if len({r["gpu_uuid"] for r in measurements})!=1: raise ValueError("Repeats used different physical GPUs")
            row={k:m[k] for k in ("stage","model","size","seed","epochs","precision","recall","map50","map5095","checkpoint_sha256","manifest_sha256")}
            row["precision_mode"]=mode
            for field in ("fps","mean_power_w","energy_j_per_image","peak_allocated_mib","peak_reserved_mib","idle_power_w"):
                vals=[r[field] for r in measurements]
                if not all(math.isfinite(v) and v>=0 for v in vals): raise ValueError("Invalid measured value")
                row[field]=st.mean(vals);row[field+"_sd"]=st.stdev(vals) if len(vals)>1 else None
            row["map50_per_w"]=row["map50"]/row["mean_power_w"]
            row["map5095_per_w"]=row["map5095"]/row["mean_power_w"]
            row["carbon_g_per_1000_images_400g_per_kwh"]=row["energy_j_per_image"]*1000*400/3_600_000
            rows.append(row)
    if len(manifests)>1: raise ValueError("Dataset split mismatch across configurations")
    return rows,runs,missing,manifests

def export(root,dest,seed,epochs):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    stage="T4"
    t4,runs,missing,manifests=collect(root,stage,seed,epochs,5)
    status={stage:{"completed":len(t4),"expected":18,"missing":missing}}
    if t4:
        csv_write(dest/"t4_summary.csv",t4)
        csv_write(dest/"t4_repeat_runs.csv",runs)
    json_write(dest/"status.json",status); print(json.dumps(status,indent=2))
    if t4:
        # Theoretical annual GPU-board energy for fixed image volume; excludes host and cooling.
        scenarios=[]
        for r in t4:
            for rate in (5,10,20):
                for grid,ci in (("reference",400),("France",50),("Greece",258),("Poland",614)):
                    kwh=r["energy_j_per_image"]*rate*365*24*3600/3_600_000
                    scenarios.append({"model":r["model"],"size":r["size"],"images_per_s":rate,"grid":grid,"g_co2e_per_kwh":ci,"annual_workload_energy_kwh":kwh,"annual_workload_carbon_kg":kwh*ci/1000,"rate_feasible_at_measured_mean_fps":rate<=r["fps"]})
        csv_write(dest/"t4_annual_workload_scenarios.csv",scenarios)
    if t4:
        import matplotlib.pyplot as plt
        rows=t4
        fields=[("map50","mAP@0.50"),("map5095","mAP@0.50:0.95"),("fps","Images/s"),("peak_allocated_mib","Peak CUDA allocation (MiB)"),("mean_power_w","GPU power (W)"),("energy_j_per_image","Energy (J/image)"),("map50_per_w","mAP@0.50/W"),("carbon_g_per_1000_images_400g_per_kwh","g CO₂e/1000 images")]
        fig,axes=plt.subplots(math.ceil(len(fields)/2),2,figsize=(11,3.2*math.ceil(len(fields)/2)),layout="constrained")
        for ax,(field,label) in zip(axes.flat,fields):
            for model in MODELS:
                rr=sorted([r for r in rows if r["model"]==model],key=lambda r:r["size"])
                if rr: ax.errorbar([r["size"] for r in rr],[r[field] for r in rr],yerr=[r.get(field+"_sd") or 0 for r in rr],marker="o",capsize=3,label=model)
            ax.set(xlabel="Input resolution (px)",ylabel=label);ax.grid(alpha=.25);ax.legend()
        fig.savefig(dest/"t4_results.pdf");fig.savefig(dest/"t4_results.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--dest",required=True);p.add_argument("--seed",type=int,default=42);p.add_argument("--epochs",type=int,default=3);a=p.parse_args();export(a.output,a.dest,a.seed,a.epochs)
