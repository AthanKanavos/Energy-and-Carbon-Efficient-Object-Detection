"""VOC 2007 official test held out from every supplementary training run."""
import argparse, csv, json, random, shutil, tarfile
from pathlib import Path
from prepare_dataset import collect, labels, digest, CLASSES
from common import csv_write, json_write, path_sha

def official_ids(root,name):
    lists=sorted(Path(root).rglob(f"VOC2007/ImageSets/Main/{name}.txt"))
    if not lists: raise ValueError(f"Missing official VOC2007 ImageSets/Main/{name}.txt; attach original trainval and test archives.")
    sets=[]
    for p in lists:
        raw=[line.split()[0] for line in p.read_text().splitlines() if line.strip()]
        if len(set(raw))!=len(raw): raise ValueError(f"Duplicate ID in {p}")
        sets.append(set(raw))
    if any(s!=sets[0] for s in sets[1:]): raise ValueError(f"Conflicting official {name} lists")
    return sets[0]

def partition(trainval,test,seed=42):
    if trainval & test: raise ValueError("Trainval/test overlap")
    ids=sorted(trainval);random.Random(seed).shuffle(ids)
    cut=int(.8*len(ids))
    return {**{i:"train" for i in ids[:cut]},**{i:"val" for i in ids[cut:]},**{i:"test" for i in test}}

def prepare(root,dest,out):
    root=Path(root).resolve();dest=Path(dest).resolve();out=Path(out).resolve()
    pairs=collect(root)
    trainval=official_ids(root,"trainval");test=official_ids(root,"test")
    if len(trainval)!=5011 or len(test)!=4952: raise ValueError(f"Expected VOC2007 trainval/test 5011/4952, found {len(trainval)}/{len(test)}")
    split=partition(trainval,test)
    if set(split)!=set(pairs): raise ValueError("Image/annotation IDs differ from official split IDs")
    records=[{"image_id":i,"split":split[i],"image_sha256":digest(pairs[i][1]),"annotation_sha256":digest(pairs[i][0])} for i in sorted(pairs)]
    dest.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    for path in (dest/"split_manifest.csv",out/"split_manifest.csv"):
        if path.exists():
            with path.open(newline="") as f:
                if list(csv.DictReader(f))!=records: raise ValueError("Retained dataset manifest does not match")
        csv_write(path,records)
    for group in ("train","val","test"):
        (dest/"images"/group).mkdir(parents=True,exist_ok=True)
        (dest/"labels"/group).mkdir(parents=True,exist_ok=True)
        group_ids=sorted(i for i in split if split[i]==group)
        for i in group_ids:
            ann,img=pairs[i];target=dest/"images"/group/(i+".jpg")
            if not target.exists(): shutil.copy2(img,target)
            elif digest(target)!=digest(img): raise ValueError(f"Image changed: {target}")
            (dest/"labels"/group/(i+".txt")).write_text(labels(ann))
        if {p.stem for p in (dest/"images"/group).glob("*.jpg")}!=set(group_ids): raise ValueError("Unexpected destination images")
        (dest/f"{group}.txt").write_text("".join(str(dest/"images"/group/(i+".jpg"))+"\n" for i in group_ids))
    # Identical representative test subset for every inference condition.
    subset=sorted(random.Random(2026).sample(sorted(test),600))
    (dest/"profile.txt").write_text("".join(str(dest/"images"/"test"/(i+".jpg"))+"\n" for i in subset))
    (dest/"warmup.txt").write_text("".join(str(dest/"images"/"test"/(i+".jpg"))+"\n" for i in subset[:20]))
    csv_write(out/"profile_image_ids.csv",[{"image_id":i} for i in subset])
    yaml="path: "+json.dumps(str(dest))+"\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n"+"".join(f"  {n}: {name}\n" for n,name in enumerate(CLASSES))
    (dest/"voc2007.yaml").write_text(yaml)
    info={"split_seed":42,"profile_subset_seed":2026,"train":4008,"val":1003,"test":4952,"profile_images":600,"manifest_sha256":path_sha(dest/"split_manifest.csv"),"profile_ids_sha256":path_sha(out/"profile_image_ids.csv"),"class_names":CLASSES,"difficult_objects":"included (same annotation policy as baseline)","protocol":"VOC2007 official trainval split 80/20; official test excluded from supplementary training/checkpoint selection"}
    json_write(dest/"dataset_info.json",info);json_write(out/"dataset_info.json",info)
    print(json.dumps(info,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--dest",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--trainval-tar",type=Path);p.add_argument("--test-tar",type=Path)
    a=p.parse_args()
    for tag,archive in (("trainval",a.trainval_tar),("test",a.test_tar)):
        if archive:
            target=a.source/tag;target.mkdir(parents=True,exist_ok=True)
            with tarfile.open(archive) as tar: tar.extractall(target,filter="data")
    prepare(a.source,a.dest,a.out)
