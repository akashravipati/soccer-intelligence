"""Make an offline editor from cached named marking previews and optional added references."""
import argparse
import base64
import json
from pathlib import Path
import cv2

from hybrid_pitch import FIT, SIZE, SOURCE, labels_for

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manual",type=Path)
parser.add_argument("--output-dir",type=Path,default=Path("outputs/hybrid-reference-editor"))
parser.add_argument("--priority",nargs="*",type=int,default=[])
args=parser.parse_args()
labels=labels_for(args.manual)
fit=json.loads(args.manual.read_text()).get("fit_frames",FIT) if args.manual else FIT
folder=args.output_dir
folder.mkdir(parents=True,exist_ok=True)
images={}
for i in labels:
    path=Path("outputs/keeper-context-review")/f"{i}.jpg"
    image=cv2.imread(str(path))
    if image is None or image.shape[:2] != (537,960):
        raise ValueError(f"Missing aligned cached preview {i}")
    raw=path.read_bytes()
    images[i]="data:image/jpeg;base64,"+base64.b64encode(raw).decode()
data=dict(labels={i:{k:v.tolist() for k,v in g.items()} for i,g in labels.items()},
          images=images,source_sha256=SOURCE,image_size=SIZE,fps=11.158771210496434,
          fit=fit,priority=args.priority)
template=Path(__file__).with_name("calibration_editor.html").read_text()
(folder/"editor.html").write_text(template.replace("__PACKAGE__",json.dumps(data)))
print(folder/"editor.html")
