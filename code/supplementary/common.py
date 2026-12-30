"""Shared configuration, audit and atomic-output functions."""
import csv, hashlib, json, os, platform, tempfile
from pathlib import Path

MODELS=("YOLO11n","YOLO11s")
SIZES=(256,768)
CONFIGS=(("YOLO11n",256),("YOLO11n",768),("YOLO11s",768))
SEEDS=(42,52)
EPOCHS=10
BATCH=4

def path_sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def json_write(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=p.parent,delete=False) as f:
        json.dump(data,f,indent=2,allow_nan=False); tmp=f.name
    os.replace(tmp,p)

def csv_write(p,rows,fields=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",newline="",dir=p.parent,delete=False) as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0])); w.writeheader();w.writerows(rows);tmp=f.name
    os.replace(tmp,p)

def csv_read(p):
    with open(p,newline="") as f: return list(csv.DictReader(f))

def device_check(stage):
    import torch, ultralytics
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required; CPU cannot reproduce power or throughput.")
    p=torch.cuda.get_device_properties(0)
    if stage not in p.name.upper(): raise RuntimeError(f"Requested {stage}, actual GPU {p.name}; use the correct hardware.")
    return {"python":platform.python_version(),"torch":torch.__version__,"ultralytics":ultralytics.__version__,"cuda":torch.version.cuda,"gpu":p.name,"gpu_uuid":str(getattr(p,"uuid","")),"device":0,"cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES"),"vram_bytes":p.total_memory}

def configuration_dir(root,stage,model,size,seed,epochs):
    return Path(root)/stage/f"{model}-{size}"/f"seed{seed}_epochs{epochs}"

def dataset_id(dataset):
    info=json.loads((Path(dataset)/"dataset_info.json").read_text())
    actual=path_sha(Path(dataset)/"split_manifest.csv")
    if actual!=info["manifest_sha256"]: raise ValueError("Dataset split manifest changed")
    if (info["train"],info["val"],info["test"])!=(4008,1003,4952): raise ValueError("Unexpected VOC split sizes")
    return actual
