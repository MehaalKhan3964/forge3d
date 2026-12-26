"""Generate a self-contained HTML inspection copy with no server or asset uploads."""
import base64
import json
from io import BytesIO
from pathlib import Path
import re

from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "docs/bazaar"


def uri(kind, data):
    return "data:"+kind+";base64,"+base64.b64encode(data).decode("ascii")


def write_preview(folder, views, summary):
    sheet = Image.new("RGBA",(1024,1024))
    for i,(rgb,mask) in enumerate(zip(views.images,views.masks)):
        tile = Image.fromarray(rgb)
        tile.putalpha(Image.fromarray(mask))
        tile.thumbnail((492,492),Image.Resampling.LANCZOS)
        sheet.paste(tile,(i%2*512+(512-tile.width)//2,i//2*512+(512-tile.height)//2))
    stream = BytesIO()
    sheet.save(stream,format="PNG")
    data = dict(sheet=uri("image/png",stream.getvalue()),files=[],notes=[])
    for i,record in enumerate(summary["levels"]):
        data["files"].append(uri("model/gltf-binary",(folder/f"lod{i}.glb").read_bytes()))
        match = min(record["silhouetteIoU"].values())
        memory = record["estimatedAstc6x6Bytes"]/1024
        data["notes"].append(f"Lowest silhouette overlap {match:.1%} · Estimated ASTC 6×6 maps with mipmaps {memory:.0f} KiB")
    html = (ROOT/"index.html").read_text(encoding="utf8")
    html = re.sub(r'<link rel="stylesheet".*?>','',html)
    html = re.sub(r'<script src=.*?</script>','',html)
    html = html.replace('href="./"','href="#model"').replace('href="../"','href="https://mehaalkhan3964.github.io/forge3d/"')
    html = html.replace("Old Bazaar","Local preview").replace("Chai vendor","My assembly")
    css = (ROOT/"bazaar.css").read_text(encoding="utf8")
    js = "\n".join((ROOT/name).read_text(encoding="utf8") for name in ("parts.js","bazaar.js"))
    html = html.replace("</head>",f"<style>{css}</style></head>")
    script = '<script type="application/json" id="local-build">'+json.dumps(data)+'</script>'
    html = html.replace("</body>",script+"<script>"+js+"</script></body>")
    (folder/"preview.html").write_text(html,encoding="utf8")
