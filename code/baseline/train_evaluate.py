"""Train independently on each platform; preserve checkpoints, history and full validation metrics."""
import argparse, json, math
from pathlib import Path
from common import *

def train_one(args,model_name,size,env,manifest):
    from ultralytics import YOLO
    cfg=configuration_dir(args.output,args.stage,model_name,size,args.seed,args.epochs).resolve()
    cfg.mkdir(parents=True,exist_ok=True)
    expected={"stage":args.stage,"model":model_name,"size":size,"seed":args.seed,"epochs":args.epochs,"manifest_sha256":manifest,"batch":args.batch,"optimizer":"auto","pretrained":model_name.lower()+".pt","workers":args.workers}
    spec=cfg/"training_spec.json"
    if spec.exists() and json.loads(spec.read_text())!=expected: raise ValueError(f"Configuration conflict: {cfg}")
    json_write(spec,expected)
    if not (cfg/"environment.json").exists(): json_write(cfg/"environment.json",env)
    run=cfg/"train"; best=run/"weights/best.pt"; last=run/"weights/last.pt"; done=cfg/"train_complete.json"
    if done.exists():
        if not best.exists() or path_sha(best)!=json.loads(done.read_text())["checkpoint_sha256"]: raise ValueError("Previously completed checkpoint missing/changed")
    elif not args.evaluate_only:
        history=run/"results.csv"
        count=len(csv_read(history)) if history.exists() else 0
        if count>=args.epochs and best.exists():
            pass  # training finished but process was interrupted before marker
        elif last.exists() and count<args.epochs:
            YOLO(str(last)).train(resume=True,device=0)
        elif run.exists():
            raise RuntimeError(f"Incomplete run without resumable checkpoint: {run}. Preserve it and choose a new output directory.")
        else:
            YOLO(expected["pretrained"]).train(data=str(Path(args.dataset).resolve()/"voc2007.yaml"),imgsz=size,epochs=args.epochs,batch=args.batch,optimizer="auto",seed=args.seed,deterministic=True,pretrained=True,device=0,project=str(cfg),name="train",exist_ok=True,workers=args.workers,save=True,plots=True)
        if not best.exists() or not history.exists() or len(csv_read(history))<args.epochs:
            raise RuntimeError(f"Training not demonstrably complete: {cfg}")
        json_write(done,{"checkpoint_sha256":path_sha(best),"epochs":args.epochs})
    elif not best.exists() or not done.exists(): raise RuntimeError("Evaluation-only requires completed checkpoint and marker")
    metrics_file=cfg/"validation_metrics.json"
    if metrics_file.exists():
        m=json.loads(metrics_file.read_text())
        if m["checkpoint_sha256"]!=path_sha(best): raise ValueError("Validation checkpoint mismatch")
        return
    json_write(cfg/"validation_environment.json",env)
    results=YOLO(str(best)).val(data=str(Path(args.dataset).resolve()/"voc2007.yaml"),split="val",imgsz=size,batch=1,device=0,half=False,workers=args.workers,project=str(cfg),name="validation",exist_ok=True,plots=True,save_txt=True,save_conf=True,save_json=True,verbose=False)
    box=results.box
    vals={"precision":float(box.mp),"recall":float(box.mr),"map50":float(box.map50),"map5095":float(box.map)}
    if not all(math.isfinite(v) and 0<=v<=1 for v in vals.values()): raise RuntimeError("Invalid detection metrics")
    names=results.names; rows=[]
    for j,c in enumerate(box.ap_class_index):
        c=int(c); rows.append({"class_id":c,"class":names[c],"precision":float(box.p[j]),"recall":float(box.r[j]),"map50":float(box.ap50[j]),"map5095":float(box.ap[j])})
    if rows: csv_write(cfg/"class_metrics.csv",rows)
    # Depending on Ultralytics version, confusion_matrix may be attached to DetMetrics.
    cm=getattr(results,"confusion_matrix",None)
    if cm is not None and hasattr(cm,"matrix"):
        import numpy as np
        np.savetxt(cfg/"confusion_matrix.csv",cm.matrix,delimiter=",")
    json_write(metrics_file,{**expected,**vals,"checkpoint_sha256":path_sha(best),"validation_images":1993,"precision_mode":"FP32"})
    print(cfg,vals,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dataset",required=True);p.add_argument("--output",required=True);p.add_argument("--stage",choices=["T4"],required=True);p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS);p.add_argument("--sizes",nargs="+",type=int,choices=SIZES,default=SIZES);p.add_argument("--epochs",type=int,default=3);p.add_argument("--seed",type=int,default=42);p.add_argument("--batch",type=int,default=-1);p.add_argument("--workers",type=int,default=2);p.add_argument("--evaluate-only",action="store_true")
    a=p.parse_args();env=device_check(a.stage);manifest=dataset_id(a.dataset)
    for m in a.models:
        for size in a.sizes: train_one(a,m,size,env,manifest)
