"""Matched FP32/FP16 burst and 10 FPS workload on the same checkpoint and GPU."""
import argparse, json, os, random, statistics, threading, time
from pathlib import Path
from common import *

REPEATS=3
N=600
RATE=10
INTERVAL=.05
CONDITIONS=[("fp32","burst"),("fp32","paced10"),("fp16","burst"),("fp16","paced10")]

def expected_runs():
    return [(rep,mode,work) for rep in range(1,REPEATS+1) for mode,work in CONDITIONS]

def marker(out,rep,mode,work):
    return out/f"r{rep}_{mode}_{work}.json"

def validate_run(p,sha,manifest,profile_hash):
    r=json.loads(p.read_text())
    if (r["checkpoint_sha256"],r["manifest_sha256"],r["profile_ids_sha256"],r["images"])!=(sha,manifest,profile_hash,N):
        raise ValueError(f"Profile provenance mismatch: {p}")
    for kind in ("power","frames","idle"):
        trace=p.with_name(p.stem+f"_{kind}.csv")
        if not trace.exists() or path_sha(trace)!=r[f"{kind}_sha256"]: raise ValueError(f"Missing/changed {kind} trace")
    return r

def integrate(samples,elapsed):
    if len(samples)<2: raise ValueError("Too few power samples")
    points=[(0,samples[0][1]),*[(t,p) for t,p,_ in samples],(elapsed,samples[-1][1])]
    return sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(points,points[1:]))

def main(args):
    import torch
    import pynvml as nv
    from ultralytics import YOLO
    env=device_check("T4");manifest=dataset_id(args.dataset)
    dataset=Path(args.dataset).resolve()
    info=json.loads((dataset/"dataset_info.json").read_text())
    cfg=configuration_dir(args.output,"T4",args.model,args.size,42,EPOCHS).resolve()
    ckpt=cfg/"train/weights/best.pt";sha=path_sha(ckpt)
    for mode in ("fp32","fp16"):
        test=json.loads((cfg/f"test_epoch10_{mode}.json").read_text())
        if test["checkpoint_sha256"]!=sha or test["manifest_sha256"]!=manifest: raise ValueError("Test metric provenance mismatch")
    out=cfg/"profiles";out.mkdir(parents=True,exist_ok=True)
    phash=info["profile_ids_sha256"]
    source=dataset/"profile.txt";expected=[Path(x).stem for x in source.read_text().splitlines()]
    if len(expected)!=N or len(set(expected))!=N:raise ValueError("Invalid profile list")
    nv.nvmlInit()
    try:
        # The notebook explicitly exposes exactly one GPU by NVML UUID.
        visible=env["cuda_visible_devices"]
        if not visible or not visible.startswith("GPU-") or "," in visible: raise RuntimeError("Expected one GPU UUID")
        handle=nv.nvmlDeviceGetHandleByUUID(visible)
        gpu_uuid=str(nv.nvmlDeviceGetUUID(handle))
        if "T4" not in str(nv.nvmlDeviceGetName(handle)).upper(): raise RuntimeError("Wrong GPU")
        completed=[]
        for rep,mode,work in expected_runs():
            p=marker(out,rep,mode,work)
            if p.exists():
                old=validate_run(p,sha,manifest,phash)
                if (old["repeat"],old["precision_mode"],old["workload"])!=(rep,mode,work): raise ValueError("Run identity mismatch")
                completed.append(old)
        if len({r["gpu_uuid"] for r in completed})>1:raise ValueError("Mixed physical GPU measurements")
        if len(completed)==len(expected_runs()):
            print("Already profiled",args.model,args.size);return
        if completed and completed[0]["gpu_uuid"]!=gpu_uuid:
            archive=out.with_name(f"profiles_interrupted_{time.time_ns()}")
            out.rename(archive);out.mkdir()
            print("Previous physical GPU differs; preserved partial series and restarting:",archive)
        def telemetry():
            return nv.nvmlDeviceGetPowerUsage(handle)/1000, nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU)
        for rep in range(1,REPEATS+1):
            order=CONDITIONS.copy();random.Random(2026+rep).shuffle(order)
            for mode,work in order:
                path=marker(out,rep,mode,work)
                if path.exists(): continue
                # New model instance ensures no FP32/FP16 predictor-cache state is reused.
                net=YOLO(str(ckpt))
                kw=dict(imgsz=args.size,device=0,batch=1,half=mode=="fp16",verbose=False,save=False,conf=.25,iou=.7)
                for _ in net.predict(source=str(dataset/"warmup.txt"),stream=True,**kw): pass
                torch.cuda.synchronize()
                idle=[]
                for i in range(60):
                    power,temp=telemetry();idle.append({"sample":i,"power_w":power,"temperature_c":temp});time.sleep(INTERVAL)
                samples=[];errors=[];frames=[];stop=threading.Event()
                def poll():
                    while not stop.is_set():
                        try:
                            t=time.perf_counter();power,temp=telemetry();samples.append((t,power,temp))
                        except Exception as e: errors.append(str(e));return
                        stop.wait(INTERVAL)
                gen=net.predict(source=str(source),stream=True,**kw)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(0)
                start=time.perf_counter();thread=threading.Thread(target=poll,daemon=True);thread.start()
                try:
                    for i in range(N):
                        if work=="paced10":
                            release=start+i/RATE
                            time.sleep(max(0,release-time.perf_counter()))
                        else: release=time.perf_counter()
                        begin=time.perf_counter()
                        result=next(gen);torch.cuda.synchronize();finish=time.perf_counter()
                        image=Path(result.path).stem
                        frames.append({"frame":i,"image_id":image,"release_s":release-start,"start_s":begin-start,
                                       "finish_s":finish-start,"service_s":finish-begin,
                                       "deadline_missed":int(work=="paced10" and finish>release+1/RATE)})
                    if work=="paced10":time.sleep(max(0,start+N/RATE-time.perf_counter()))
                    # End of inference and scheduled idle time; generator cleanup excluded.
                    torch.cuda.synchronize();end=time.perf_counter()
                finally:
                    stop.set();thread.join();gen.close()
                if errors or len(frames)!=N or {f["image_id"] for f in frames}!=set(expected):raise RuntimeError(f"Invalid frame/power collection: {errors}")
                elapsed=end-start;samples=[(t-start,p,c) for t,p,c in samples if start<=t<=end]
                joules=integrate(samples,elapsed)
                trace=path.with_name(path.stem+"_power.csv")
                csv_write(trace,[{"elapsed_s":t,"power_w":p,"temperature_c":c} for t,p,c in samples])
                ftrace=path.with_name(path.stem+"_frames.csv");csv_write(ftrace,frames)
                itrace=path.with_name(path.stem+"_idle.csv");csv_write(itrace,idle)
                row={"stage":"T4","model":args.model,"size":args.size,"seed":42,"repeat":rep,"precision_mode":mode,
                     "workload":work,"checkpoint_sha256":sha,"manifest_sha256":manifest,"profile_ids_sha256":phash,
                     "gpu_uuid":gpu_uuid,"gpu_name":"Tesla T4","images":N,"duration_s":elapsed,
                     "target_fps":RATE if work=="paced10" else None,"actual_fps":N/elapsed,
                     "mean_power_w":joules/elapsed,"energy_j":joules,"energy_j_per_image":joules/N,
                     "idle_power_w":statistics.mean(x["power_w"] for x in idle),"samples":len(samples),
                     "sample_interval_s":INTERVAL,"min_temperature_c":min(t[2] for t in samples),"max_temperature_c":max(t[2] for t in samples),
                     "missed_deadlines":sum(f["deadline_missed"] for f in frames),"peak_allocated_mib":torch.cuda.max_memory_allocated(0)/2**20,
                     "power_sha256":path_sha(trace),"frames_sha256":path_sha(ftrace),"idle_sha256":path_sha(itrace)}
                json_write(path,row);print(args.model,args.size,rep,mode,work,row["actual_fps"],row["energy_j_per_image"],flush=True)
                del net,result,gen;torch.cuda.empty_cache()
    finally: nv.nvmlShutdown()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True);p.add_argument("--output",required=True);p.add_argument("--model",required=True,choices=MODELS);p.add_argument("--size",required=True,type=int,choices=SIZES)
    a=p.parse_args();assert (a.model,a.size) in CONFIGS;main(a)
