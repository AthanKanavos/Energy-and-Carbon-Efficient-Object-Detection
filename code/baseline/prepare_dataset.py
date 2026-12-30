"""Create and audit a deterministic VOC 2007 split; source images remain untouched."""
import argparse, csv, hashlib, json, random, shutil, tarfile
from pathlib import Path
import xml.etree.ElementTree as ET

CLASSES = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def collect(root):
    pairs = {}
    for ann in sorted(Path(root).rglob("Annotations/*.xml")):
        if ann.parent.parent.name != "VOC2007":
            continue
        img = ann.parent.parent / "JPEGImages" / (ann.stem + ".jpg")
        if not img.exists():
            raise ValueError(f"Missing JPEG: {img}")
        if ann.stem in pairs:
            olda, oldi = pairs[ann.stem]
            if digest(olda) != digest(ann) or digest(oldi) != digest(img):
                raise ValueError(f"Conflicting duplicate VOC ID: {ann.stem}")
        else:
            pairs[ann.stem] = (ann, img)
    if not pairs:
        raise ValueError("No VOC2007/Annotations/*.xml and JPEGImages found")
    return pairs

def labels(xml):
    root = ET.parse(xml).getroot()
    w, h = (int(root.findtext(f"size/{k}")) for k in ("width", "height"))
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {xml}")
    out = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in CLASSES:
            raise ValueError(f"Unknown VOC class {name}: {xml}")
        box = obj.find("bndbox")
        x1,y1,x2,y2 = (float(box.findtext(k)) for k in ("xmin","ymin","xmax","ymax"))
        # VOC 1-based inclusive -> 0-based half-open coordinates, clipped to image bounds.
        x1,y1,x2,y2=max(0,x1-1),max(0,y1-1),min(w,x2),min(h,y2)
        if not (x2>x1 and y2>y1):
            raise ValueError(f"Degenerate bounding box: {xml}")
        out.append(f"{CLASSES.index(name)} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
    # Difficult-object annotations are included.
    return "\n".join(out) + ("\n" if out else "")

def make_split(ids, seed):
    ids=sorted(ids); random.Random(seed).shuffle(ids)
    cut=int(len(ids)*0.8)
    return {i:("train" if j<cut else "val") for j,i in enumerate(ids)}

def prepare(source, dest, seed=42, expected=9963, manifest=None):
    dest=Path(dest).resolve(); source=Path(source).resolve()
    if source==dest or source in dest.parents:
        raise ValueError("Destination must not be within source directory")
    pairs=collect(source)
    if len(pairs)!=expected:
        raise ValueError(f"Expected {expected} unique image/annotation pairs, found {len(pairs)}")
    if manifest:
        with open(manifest,newline="") as f:
            rows=list(csv.DictReader(f)); split={r["image_id"]:r["split"] for r in rows}
        if len(rows)!=len(split) or set(split)!=set(pairs) or set(split.values())!={"train","val"}:
            raise ValueError("Provided manifest must contain every VOC ID exactly once")
        if sum(v=="train" for v in split.values())!=int(expected*.8):
            raise ValueError("Provided manifest does not match expected 80/20 sizes")
    else:
        split=make_split(pairs,seed)
    dest.mkdir(parents=True,exist_ok=True)
    records=[{"image_id":i,"split":split[i],"image_sha256":digest(pairs[i][1]),"annotation_sha256":digest(pairs[i][0])} for i in sorted(pairs)]
    manifest_path=dest/"split_manifest.csv"
    # Never silently change dataset behind existing training outputs.
    if manifest_path.exists():
        with manifest_path.open(newline="") as f:
            if list(csv.DictReader(f))!=records: raise ValueError("Existing manifest differs; choose another destination")
    for group in ("train","val"):
        (dest/"images"/group).mkdir(parents=True,exist_ok=True)
        (dest/"labels"/group).mkdir(parents=True,exist_ok=True)
    for row in records:
        i,group=row["image_id"],row["split"]; ann,img=pairs[i]
        dst=dest/"images"/group/img.name
        if not dst.exists(): shutil.copy2(img,dst)
        elif digest(dst)!=row["image_sha256"]: raise ValueError(f"Destination image changed: {dst}")
        (dest/"labels"/group/(i+".txt")).write_text(labels(ann))
    for group in ("train","val"):
        expected_ids={i for i in split if split[i]==group}
        actual_ids={p.stem for p in (dest/"images"/group).glob("*.jpg")}
        if actual_ids!=expected_ids: raise ValueError(f"Extraneous/missing images in {group}")
        (dest/f"{group}.txt").write_text("".join(str(dest/"images"/group/(i+".jpg"))+"\n" for i in sorted(expected_ids)))
        assert len(expected_ids)==sum(v==group for v in split.values())
    with manifest_path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys()); writer.writeheader(); writer.writerows(records)
    # JSON string quoting is valid YAML; no PyYAML dependency in preparation.
    yaml="path: "+json.dumps(str(dest))+"\ntrain: train.txt\nval: val.txt\nnames:\n"+"".join(f"  {n}: {name}\n" for n,name in enumerate(CLASSES))
    (dest/"voc2007.yaml").write_text(yaml)
    summary={"seed":seed if not manifest else None,"split_source":"provided manifest" if manifest else "new Python random.Random split of sorted IDs","train":sum(v=="train" for v in split.values()),"val":sum(v=="val" for v in split.values()),"manifest_sha256":digest(manifest_path),"class_names":CLASSES,"difficult_objects":"included"}
    (dest/"dataset_info.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2)); return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--source",type=Path,required=True); p.add_argument("--dest",type=Path,required=True); p.add_argument("--seed",type=int,default=42); p.add_argument("--manifest",type=Path); p.add_argument("--trainval-tar",type=Path); p.add_argument("--test-tar",type=Path)
    a=p.parse_args()
    if a.trainval_tar or a.test_tar:
        a.source.mkdir(parents=True,exist_ok=True)
        for tag,archive in (("trainval",a.trainval_tar),("test",a.test_tar)):
            if archive:
                target=a.source/tag; target.mkdir(exist_ok=True)
                with tarfile.open(archive) as tar: tar.extractall(target,filter="data")
    prepare(a.source,a.dest,a.seed,manifest=a.manifest)
