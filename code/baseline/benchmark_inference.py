"""Measure throughput, peak CUDA allocation and NVML board power."""
import argparse, csv, json, statistics, threading, time
from pathlib import Path
from common import *

def profile_one(args, name, size, env, manifest):
    import torch
    import pynvml as nv
    from ultralytics import YOLO
    cfg=configuration_dir(args.output,args.stage,name,size,args.seed,args.epochs).resolve()
    ckpt=cfg/"train/weights/best.pt"
    meta=json.loads((cfg/"validation_metrics.json").read_text())
    sha=path_sha(ckpt)
    if meta["checkpoint_sha256"]!=sha or meta["manifest_sha256"]!=manifest:
        raise ValueError("Checkpoint or split mismatch")
    imgs=Path(args.dataset).resolve()/"val.txt"
    n=len(imgs.read_text().splitlines())
    if n!=1993: raise ValueError("Expected 1993 validation images")
    mode="fp16" if args.half else "fp32"
    out=cfg/"profile"/mode
    out.mkdir(parents=True,exist_ok=True)
    nv.nvmlInit()
    try:
        # Match the CUDA device to the physical NVML GPU; never guess with multiple GPUs.
        uuid=env["gpu_uuid"]
        handles=[nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
        matches=[h for h in handles if uuid and str(nv.nvmlDeviceGetUUID(h)).lower().removeprefix("gpu-")==uuid.lower().removeprefix("gpu-")]
        if len(matches)==1: handle=matches[0]
        elif len(handles)==1: handle=handles[0]
        else:
            visible=os.getenv("CUDA_VISIBLE_DEVICES","").split(",")[0]
            if visible.startswith("GPU-"): handle=nv.nvmlDeviceGetHandleByUUID(visible)
            else: raise RuntimeError("Cannot safely identify NVML GPU; expose exactly one GPU")
        gpu_uuid=str(nv.nvmlDeviceGetUUID(handle))
        gpu_name=nv.nvmlDeviceGetName(handle)
        if args.stage not in str(gpu_name).upper(): raise RuntimeError("NVML GPU type mismatch")
        # Verify retained measurements before using them. Finished series may be reused on
        # a later execution session with another physical GPU of the same model.
        existing=[]
        for i in range(1,args.repeats+1):
            rp=out/f"run_{i:02d}.json"
            if not rp.exists(): continue
            old=json.loads(rp.read_text())
            if (old["checkpoint_sha256"],old["manifest_sha256"],old["sample_interval_s"],old["precision_mode"],old["stage"],old["model"],old["size"],old["repeat"])!=(sha,manifest,args.interval,mode,args.stage,name,size,i):
                raise ValueError("Existing run disagrees with current configuration")
            for kind,key in (("power","power_trace_sha256"),("idle","idle_trace_sha256")):
                trace=out/f"run_{i:02d}_{kind}.csv"
                if not trace.exists() or path_sha(trace)!=old[key]: raise ValueError("Raw trace missing or modified")
            existing.append(old)
        if len({r["gpu_uuid"] for r in existing})>1:
            raise ValueError("Existing repetitions use mixed physical GPUs")
        if len(existing)==args.repeats:
            print("Already profiled:",name,size,flush=True)
            return
        if existing and existing[0]["gpu_uuid"]!=gpu_uuid:
            # Do not mix repeats on different physical GPUs. Preserve evidence and
            # automatically rerun this incomplete series on the new GPU.
            archive=out.with_name(f"{mode}_interrupted_{time.time_ns()}")
            out.rename(archive)
            out.mkdir(parents=True,exist_ok=True)
            print("Preserved incomplete series:",archive,"; restarting inference repeats",flush=True)
        net=YOLO(str(ckpt))
        kw=dict(imgsz=size,device=0,batch=1,half=args.half,verbose=False,save=False,conf=0.25,iou=0.7)
        warm=out/"warmup.txt"
        warm.write_text("\n".join(imgs.read_text().splitlines()[:20])+"\n")
        for _ in net.predict(source=str(warm),stream=True,**kw): pass
        torch.cuda.synchronize()
        for rep in range(1,args.repeats+1):
            result=out/f"run_{rep:02d}.json"
            raw=out/f"run_{rep:02d}_power.csv"
            if result.exists():
                old=json.loads(result.read_text())
                if (old["checkpoint_sha256"],old["manifest_sha256"],old["gpu_uuid"],old["sample_interval_s"],old["precision_mode"])!=(sha,manifest,gpu_uuid,args.interval,mode):
                    raise ValueError("Existing run disagrees with current configuration; use a different output directory")
                if not raw.exists() or path_sha(raw)!=old["power_trace_sha256"]: raise ValueError("Power trace missing or modified")
                continue
            # A separate idle measurement records board power without inference.
            idle=[]
            for _ in range(40):
                idle.append(nv.nvmlDeviceGetPowerUsage(handle)/1000)
                time.sleep(args.interval)
            samples=[]; errors=[]; stop=threading.Event()
            def poll():
                while not stop.is_set():
                    try:
                        t=time.perf_counter()
                        p=nv.nvmlDeviceGetPowerUsage(handle)/1000
                        samples.append((t,p))
                    except Exception as e:
                        errors.append(str(e)); return
                    stop.wait(args.interval)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)
            start=time.perf_counter()
            th=threading.Thread(target=poll,daemon=True); th.start()
            try:
                count=sum(1 for _ in net.predict(source=str(imgs),stream=True,**kw))
                torch.cuda.synchronize()
                end=time.perf_counter()
            finally:
                stop.set(); th.join()
            if errors or count!=n: raise RuntimeError(f"Invalid measurement: {errors}, processed {count}/{n}")
            samples=[(t-start,p) for t,p in samples if start<=t<=end]
            if len(samples)<2: raise RuntimeError("Too few valid board-power samples")
            elapsed=end-start
            # Integrate linearly between samples; constant extension at boundaries.
            points=[(0,samples[0][1]),*samples,(elapsed,samples[-1][1])]
            joules=sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(points,points[1:]))
            csv_write(raw,[{"elapsed_s":t,"power_w":p} for t,p in samples])
            idle_path=out/f"run_{rep:02d}_idle.csv"
            csv_write(idle_path,[{"sample_index":i,"power_w":p} for i,p in enumerate(idle)])
            data={"stage":args.stage,"model":name,"size":size,"seed":args.seed,"epochs":args.epochs,"repeat":rep,"precision_mode":mode,"gpu_name":str(gpu_name),"gpu_uuid":gpu_uuid,"checkpoint_sha256":sha,"manifest_sha256":manifest,"sample_interval_s":args.interval,"power_trace_sha256":path_sha(raw),"idle_trace_sha256":path_sha(idle_path),"images":count,"duration_s":elapsed,"fps":count/elapsed,"mean_power_w":joules/elapsed,"energy_j":joules,"energy_j_per_image":joules/count,"peak_allocated_mib":torch.cuda.max_memory_allocated(0)/2**20,"peak_reserved_mib":torch.cuda.max_memory_reserved(0)/2**20,"idle_power_w":statistics.mean(idle),"power_samples":len(samples),"environment":env}
            json_write(result,data); print(name,size,rep,data["fps"],data["mean_power_w"],flush=True)
    finally:
        nv.nvmlShutdown()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True);p.add_argument("--output",required=True);p.add_argument("--stage",required=True,choices=["T4"])
    p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS);p.add_argument("--sizes",nargs="+",type=int,choices=SIZES,default=SIZES)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--epochs",type=int,default=3);p.add_argument("--repeats",type=int);p.add_argument("--interval",type=float,default=.05);p.add_argument("--half",action="store_true")
    a=p.parse_args();a.repeats=a.repeats or 5;env=device_check(a.stage);manifest=dataset_id(a.dataset)
    for m in a.models:
        for s in a.sizes: profile_one(a,m,s,env,manifest)
