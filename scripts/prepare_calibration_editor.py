"""Make an offline editor from the existing named marking previews."""
import base64
import json
from pathlib import Path

from hybrid_pitch import FIT, SIZE, SOURCE, labels_for

labels = labels_for()
folder = Path("outputs/hybrid-reference-editor")
folder.mkdir(exist_ok=True)
images = {i:"data:image/jpeg;base64,"+base64.b64encode(
    (Path("outputs/pitch-audit-25s/views")/f"{i}.jpg").read_bytes()).decode()
          for i in labels}
data = dict(labels={i:{k:v.tolist() for k,v in g.items()} for i,g in labels.items()},
            images=images, source_sha256=SOURCE, image_size=SIZE, fps=11.158771210496434, fit=FIT)
template=Path(__file__).with_name("calibration_editor.html").read_text()
(folder/"editor.html").write_text(template.replace("__PACKAGE__",json.dumps(data)))
print(folder/"editor.html")
