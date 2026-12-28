"""Make an offline editor from cached named marking previews and optional added references."""
import argparse
import base64
import json
from pathlib import Path
import cv2
import numpy as np

from hybrid_pitch import FIT, SIZE, SOURCE, labels_for, read, sha256, require
from pitch_pilot import DETECT, FRAMES
from tracking_experiments import sampled_images

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manual",type=Path)
parser.add_argument("--output-dir",type=Path,default=Path("outputs/hybrid-reference-editor"))
parser.add_argument("--priority",nargs="*",type=int,default=[])
parser.add_argument("--review-only", action="store_true", help="Edit only the priority validation frames, using full-resolution source stills and the existing parent reference cache")
args=parser.parse_args()
labels=labels_for(args.manual)
fit=json.loads(args.manual.read_text()).get("fit_frames",FIT) if args.manual else FIT
folder=args.output_dir
folder.mkdir(parents=True,exist_ok=True)
images={}
display_frames=args.priority if args.review_only else list(labels)
if args.review_only:
    require(args.manual is not None and display_frames and len(set(display_frames))==len(display_frames)
            and all(i in labels and i in FRAMES and i not in fit for i in display_frames),
            "Choose priority frames that are currently validation frames")
    meta=read(DETECT/"metrics.json")
    require(meta["source_sha256"]==SOURCE and sha256(Path(meta["source"]))==SOURCE
            and tuple(meta["output_size"])==SIZE,"Source recording mismatch")
    stills={i:image for i,image in sampled_images(meta,min(display_frames),max(display_frames)+1)
            if i in display_frames}
    parent=args.manual.resolve().relative_to(Path.cwd().resolve()).as_posix()
for i in display_frames:
    path=Path("outputs/keeper-context-review")/f"{i}.jpg"
    image=cv2.imread(str(path))
    if image is None or image.shape[:2] != (537,960):
        raise ValueError(f"Missing aligned cached preview {i}")
    if args.review_only:
        full=stills[i]
        preview=cv2.resize(full,(960,537),interpolation=cv2.INTER_AREA)
        require(np.mean(cv2.absdiff(preview,image))<8,f"Source frame does not match cached preview {i}")
        ok,encoded=cv2.imencode(".png",full)
        require(ok,f"Could not encode source frame {i}")
        images[i]="data:image/png;base64,"+base64.b64encode(encoded).decode()
        continue
    raw=path.read_bytes()
    images[i]="data:image/jpeg;base64,"+base64.b64encode(raw).decode()
data=dict(labels={i:{k:v.tolist() for k,v in g.items()} for i,g in labels.items()},
          images=images,source_sha256=SOURCE,image_size=SIZE,fps=11.158771210496434,
          fit=fit,priority=args.priority,reviewOnly=args.review_only,
          parentManual=parent if args.review_only else None)
template=Path(__file__).with_name("calibration_editor.html").read_text()
(folder/"editor.html").write_text(template.replace("__PACKAGE__",json.dumps(data)))
print(folder/"editor.html")
