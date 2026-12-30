"""Shared PASCAL VOC annotation conversion and image/annotation collection."""
import hashlib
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
