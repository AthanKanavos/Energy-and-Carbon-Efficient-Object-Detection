"""Fixed training schedule with independent seeds and held-out test evaluation."""
import argparse, json, math, shutil, os, time
from pathlib import Path
from common import *

def train(args,env,manifest):
    from ultralytics import YOLO
    cfg=configuration_dir(args.output,"T4",args.model,args.size,args.seed,EPOCHS).resolve()
    cfg.mkdir(parents=True,exist_ok=True)
    base=Path(args.model.lower()+".pt").resolve()
    if not base.exists(): YOLO(str(base.name))
    if not base.exists(): raise FileNotFoundError(base)
    spec={"stage":"T4","model":args.model,"size":args.size,"seed":args.seed,"epochs":EPOCHS,
          "manifest_sha256":manifest,"batch":BATCH,"nbs":64,"optimizer":"AdamW","lr0":0.001,
          "lrf":0.01,"weight_decay":0.0005,"warmup_epochs":3.0,"pretrained_sha256":path_sha(base),
          "train_amp":True,"workers":2,"ultralytics":env["ultralytics"]}
    sp=cfg/"training_spec.json"
    if sp.exists() and json.loads(sp.read_text())!=spec: raise ValueError("Training spec changed")
    json_write(sp,spec)
    run=cfg/"train";last=run/"weights/last.pt";best=run/"weights/best.pt";early=cfg/"best_through_epoch3.pt";history=run/"results.csv";done=cfg/"train_complete.json";backup=cfg/"resume_checkpoint.pt"
    def capture_after_save(trainer):
        # A rolling atomic copy protects against an interruption during the next checkpoint write.
        tmp=backup.with_suffix(".tmp");shutil.copy2(trainer.last,tmp);os.replace(tmp,backup)
        if trainer.epoch==2:
            if not Path(trainer.best).exists(): raise RuntimeError("Epoch 3 best checkpoint missing")
            tmp=early.with_suffix(".tmp");shutil.copy2(trainer.best,tmp);os.replace(tmp,early)
    if done.exists():
        d=json.loads(done.read_text())
        if not best.exists() or path_sha(best)!=d["checkpoint_sha256"]: raise ValueError("Changed best checkpoint")
        if not early.exists() or path_sha(early)!=d["epoch3_checkpoint_sha256"]: raise ValueError("Changed epoch 3 checkpoint")
        return cfg
    json_write(cfg/f"environment_{time.time_ns()}.json",env)
    def read_epochs():
        rows=csv_read(history) if history.exists() else []
        return rows,[int(float(next(v for k,v in r.items() if k.strip()=="epoch"))) for r in rows]
    rows,logged=read_epochs()
    count=len(logged)
    if count>=EPOCHS and best.exists() and early.exists():
        pass
    elif (last.exists() or backup.exists()) and count<EPOCHS:
        import torch
        candidates=[]
        for path in (last,backup):
            if not path.exists():continue
            try:
                payload=torch.load(path,map_location="cpu",weights_only=False)
                epoch=int(payload["epoch"])+1
                del payload
                if 1<=epoch<EPOCHS:candidates.append((epoch,path))
            except Exception as exc: print("Could not read checkpoint",path,str(exc))
        if not candidates:raise RuntimeError("No readable unfinished checkpoint; inspect retained files")
        completed,resume_path=max(candidates,key=lambda x:x[0])
        if logged!=list(range(1,completed+1)):
            keep=[r for r,e in zip(rows,logged) if e<=completed]
            if [e for e in logged if e<=completed]!=list(range(1,completed+1)):raise RuntimeError("Checkpoint/history mismatch")
            shutil.copy2(history,cfg/f"results_before_resume_{time.time_ns()}.csv");csv_write(history,keep)
        if completed>=3 and not early.exists():
            # Only recover the snapshot if exactly three epochs have completed.
            if completed==3 and best.exists():shutil.copy2(best,early)
            else:raise RuntimeError("Missing epoch-3 checkpoint; inspect retained files")
        m=YOLO(str(resume_path));m.add_callback("on_model_save",capture_after_save)
        m.train(resume=True,device=0)
    else:
        if run.exists():
            if count!=0: raise RuntimeError("Training history exists without a resumable checkpoint; preserve run and inspect")
            run.rename(cfg/f"train_interrupted_{time.time_ns()}")
        m=YOLO(str(base));m.add_callback("on_model_save",capture_after_save)
        m.train(data=str(Path(args.dataset).resolve()/"voc2007.yaml"),imgsz=args.size,epochs=EPOCHS,
                batch=BATCH,nbs=64,optimizer="AdamW",lr0=.001,lrf=.01,weight_decay=.0005,warmup_epochs=3.0,
                seed=args.seed,deterministic=True,pretrained=True,device=0,amp=True,
                project=str(cfg),name="train",exist_ok=True,workers=2,save=True,plots=True,patience=0)
    if not all(p.exists() for p in (best,last,early,history)) or read_epochs()[1]!=list(range(1,EPOCHS+1)):
        raise RuntimeError("Training not demonstrably complete; inspect retained outputs.")
    json_write(done,{"checkpoint_sha256":path_sha(best),"epoch3_checkpoint_sha256":path_sha(early),"epochs":EPOCHS})
    if backup.exists(): backup.unlink()
    return cfg

def evaluate(args,cfg,manifest):
    from ultralytics import YOLO
    cases=[("epoch3","fp32",cfg/"best_through_epoch3.pt"),("epoch10","fp32",cfg/"train/weights/best.pt")]
    if args.seed==42: cases.append(("epoch10","fp16",cfg/"train/weights/best.pt"))
    for tag,mode,ckpt in cases:
        out=cfg/f"test_{tag}_{mode}.json";sha=path_sha(ckpt)
        if out.exists():
            d=json.loads(out.read_text())
            if d["checkpoint_sha256"]!=sha or d["manifest_sha256"]!=manifest: raise ValueError("Test metric provenance mismatch")
            continue
        model=YOLO(str(ckpt))
        r=model.val(data=str(Path(args.dataset).resolve()/"voc2007.yaml"),split="test",imgsz=args.size,batch=1,
                    device=0,half=mode=="fp16",workers=2,project=str(cfg),name=f"test_{tag}_{mode}",exist_ok=True,
                    plots=True,save_json=True,verbose=False)
        b=r.box
        vals={"precision":float(b.mp),"recall":float(b.mr),"map50":float(b.map50),"map5095":float(b.map)}
        if not all(math.isfinite(x) and 0<=x<=1 for x in vals.values()): raise RuntimeError("Invalid detection metric")
        rows=[]
        for j,c in enumerate(b.ap_class_index):
            c=int(c);rows.append({"class_id":c,"class":r.names[c],"precision":float(b.p[j]),"recall":float(b.r[j]),"map50":float(b.ap50[j]),"map5095":float(b.ap[j])})
        if rows: csv_write(cfg/f"class_metrics_{tag}_{mode}.csv",rows)
        cm=getattr(r,"confusion_matrix",None)
        if cm is not None and hasattr(cm,"matrix"):
            import numpy as np
            np.savetxt(cfg/f"confusion_matrix_{tag}_{mode}.csv",cm.matrix,delimiter=",")
        json_write(out,{"model":args.model,"size":args.size,"seed":args.seed,"checkpoint_tag":tag,
                        "precision_mode":mode,"checkpoint_sha256":sha,"manifest_sha256":manifest,"test_images":4952,**vals})
        print(tag,mode,vals,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True);p.add_argument("--output",required=True);p.add_argument("--model",required=True,choices=MODELS);p.add_argument("--size",required=True,type=int,choices=SIZES);p.add_argument("--seed",required=True,type=int,choices=SEEDS)
    a=p.parse_args();assert (a.model,a.size) in CONFIGS;env=device_check("T4");manifest=dataset_id(a.dataset)
    cfg=train(a,env,manifest);evaluate(a,cfg,manifest)
