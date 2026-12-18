#!/usr/bin/env python3
"""PDF vector layers -> GeoJSON.   pip install pymupdf shapely numpy
  python pdf_layer_scraper.py                      dashboard at http://localhost:8000
  python pdf_layer_scraper.py map.pdf --list       list layers
  python pdf_layer_scraper.py map.pdf -o out [--layers A B] [--gcp gcp.csv]
gcp.csv: 3+ lines of x,y,lon,lat (x,y = PDF points from top-left; overrides any georeferencing in the PDF)
"""
import argparse, io, json, re, webbrowser, zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np, pymupdf
from shapely.geometry import Polygon, LineString, Point, mapping
from shapely.ops import unary_union, transform
from shapely import make_valid

def rings(d):
    out, cur = [], []
    for it in d["items"]:
        k = it[0]
        if k == "l": pts = [it[1], it[2]]
        elif k == "c":
            a, b, c, e = it[1:]
            pts = [a*(1-t)**3 + b*3*t*(1-t)**2 + c*3*t*t*(1-t) + e*t**3 for t in np.linspace(0, 1, 9)]
        else:
            q = it[1].quad if k == "re" else it[1]
            pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
        pts = [(p.x, p.y) for p in pts]
        if cur and np.hypot(cur[-1][0]-pts[0][0], cur[-1][1]-pts[0][1]) > 0.01:
            out.append(cur); cur = []
        cur += pts[1:] if cur else pts
    return out + ([cur] if cur else [])

def area(d):
    g = Polygon()
    for r in rings(d):
        if len(r) > 2: g = g.symmetric_difference(make_valid(Polygon(r)))
    return g

hexc = lambda c: "#%02x%02x%02x" % tuple(round(v*255) for v in c) if c else None

def legend(page, draws):
    """Match small filled swatches in a 'Legend' layer to the text beside them."""
    lines = [(pymupdf.Rect(l["bbox"]), "".join(s["text"] for s in l["spans"]).strip())
             for b in page.get_text("dict")["blocks"] for l in b.get("lines", [])]
    groups = {}
    for d in draws:
        r = d["rect"]
        if d.get("fill") and 8 < r.width < 40 and 5 < r.height < 20:
            near = [(t.x0-r.x1, x) for t, x in lines if x and -1 < t.x0-r.x1 < 15 and t.y0-3 < (r.y0+r.y1)/2 < t.y1+3]
            if near:
                name = min(near)[1]
                key = (round(r.x0), round(r.width), round(r.height))
                named = "legend" in (d.get("layer") or "").lower()
                groups.setdefault(key, []).append((hexc(d["fill"]), name + (" Park" if name.endswith("Great") else ""), named))
    out = {}
    for items in groups.values():
        # a legend is a Legend layer, or 3+ same-size swatches in one column
        if items[0][2] or len({n for _, n, _ in items}) >= 3:
            for color, name, _ in items:
                if name not in out.setdefault(color, []): out[color].append(name)
    return out

def read(data):
    doc = pymupdf.open(stream=data, filetype="pdf")
    layers, keys = {}, {}
    for n, page in enumerate(doc, 1):
        draws = page.get_drawings()
        for d in draws:
            name = d.get("layer") or "unlayered"
            if len(doc) > 1: name = f"p{n} {name}"
            layers.setdefault(name, []).append((page, d))
        keys[page.number] = legend(page, draws)
    return doc, layers, keys

R = 6378137.0
def merc(lon, lat):
    return R*np.radians(lon), R*np.log(np.tan(np.pi/4 + np.radians(lat)/2))

def georef(doc, page):
    """Affine (page points -> Web Mercator) from the GeoPDF /VP dictionary, if present."""
    kind, val = doc.xref_get_key(page.xref, "VP")
    if kind == "xref": val = doc.xref_object(int(val.split()[0]))
    nums = {}
    for key in ("BBox", "GPTS", "LPTS"):
        m = re.search(r"/%s\s*\[([^\]]*)\]" % key, val)
        if not m: return None
        nums[key] = [float(v) for v in m.group(1).split()]
    x0, y0, x1, y1 = nums["BBox"]
    l = np.array(nums["LPTS"]).reshape(-1, 2); g = np.array(nums["GPTS"]).reshape(-1, 2)
    xy = np.c_[x0 + l[:, 0]*(x1-x0), page.mediabox.height - (y0 + l[:, 1]*(y1-y0)), np.ones(len(l))]
    return np.linalg.lstsq(xy, np.c_[merc(g[:, 1], g[:, 0])], rcond=None)[0]

def extract(data, wanted=None, gcps=None):
    doc, layers, keys = read(data)
    if not layers: raise ValueError("There is no vector data in this PDF.")
    M = None
    if gcps:
        g = np.array(gcps, float)
        if len(g) < 3: raise ValueError("Need at least 3 control points.")
        M = np.linalg.lstsq(np.c_[g[:, :2], np.ones(len(g))], np.c_[merc(g[:, 2], g[:, 3])], rcond=None)[0]
    words, result = {}, {}
    for name, items in layers.items():
        if wanted and name not in wanted: continue
        feats = []
        for page, d in items:
            if d.get("fill"): geoms = [area(d)]
            else: geoms = [LineString(r) for r in rings(d) if len(r) > 1]
            if page.number not in words: words[page.number] = page.get_text("words")
            for geom in geoms:
                if geom.is_empty: continue
                p = {"layer": name, "fill": hexc(d.get("fill")), "stroke": hexc(d.get("color"))}
                if d.get("fill"):
                    p["land_use"] = " / ".join(keys[page.number].get(p["fill"], [])) or None
                    codes = [w[4] for w in words[page.number] if re.fullmatch(r"[A-Z]{1,4}[-0-9]*", w[4])
                             and geom.contains(Point((w[0]+w[2])/2, (w[1]+w[3])/2))]
                    p["label"] = ",".join(sorted(set(codes))) or None
                A = M if M is not None else georef(doc, page)
                if A is not None:
                    def to_ll(x, y):
                        X, Y = (np.c_[x, y, np.ones(len(x))] @ A).T
                        return tuple(np.degrees(X/R)), tuple(np.degrees(2*np.arctan(np.exp(Y/R)) - np.pi/2))
                    geom = transform(to_ll, geom)
                feats.append({"type": "Feature", "properties": p, "geometry": mapping(geom)})
        fc = {"type": "FeatureCollection", "features": feats}
        if M is None and georef(doc, items[0][0]) is None: fc["coordinate_note"] = "PDF page points, NOT georeferenced"
        if feats: result[name] = fc
    return result

def files(result):
    for name, fc in result.items():
        yield re.sub(r"[^\w-]+", "_", name) + ".geojson", json.dumps(fc)

PAGE = """<!doctype html><meta charset=utf-8><title>PDF Layer Scraper</title>
<style>body{font:15px system-ui;margin:0;display:flex;height:100vh}aside{width:320px;padding:16px;overflow:auto;box-sizing:border-box}
#d{display:block;border:2px dashed #888;border-radius:8px;padding:28px 8px;text-align:center;cursor:pointer}#d.on{background:#def}
#l label{display:block;margin:6px 0}canvas{flex:1;min-width:0;background:#f4f4f4}button{padding:8px 14px}</style>
<aside><h3>PDF Layer Scraper</h3><label id=d>Drag your PDF here<br>or click to choose<input type=file id=f accept=.pdf hidden></label>
<p id=m></p><div id=l></div><p><button id=b hidden>Download GeoJSON</button></p></aside><canvas id=c></canvas>
<script>
let file,data={};
const boxes=()=>[...document.querySelectorAll('#l input:checked')].map(x=>x.value);
async function load(x){if(!x)return;file=x;data={};l.textContent='';b.hidden=true;draw();m.textContent='Reading layers…';
let r=await fetch('/preview',{method:'POST',body:x});if(!r.ok){m.textContent=await r.text();return}
data=await r.json();for(let n in data){let e=document.createElement('label'),i=document.createElement('input');i.type='checkbox';i.value=n;
i.checked=!/legend|neatline|scale|rectangle|arrow|unlayered|default/i.test(n);i.onchange=draw;e.append(i,` ${n} (${data[n].features.length})`);l.append(e)}
m.textContent=Object.keys(data).length+' layers found';b.hidden=false;draw()}
for(let t of ['dragover','drop'])addEventListener(t,e=>{e.preventDefault();d.classList.toggle('on',t=='dragover');if(t=='drop')load(e.dataTransfer.files[0])});
f.onchange=()=>load(f.files[0]);
function draw(){c.width=c.clientWidth;c.height=c.clientHeight;let g=c.getContext('2d'),sel=boxes(),
rings=q=>q.type=='LineString'?[q.coordinates]:q.type=='Polygon'||q.type=='MultiLineString'?q.coordinates:q.type=='MultiPolygon'?q.coordinates.flat():(q.geometries||[]).flatMap(rings);
let F=sel.flatMap(n=>data[n].features);if(!F.length)return;
let geo=!data[sel[0]].coordinate_note,x0=1e9,y0=1e9,x1=-1e9,y1=-1e9;
for(let ft of F)for(let r of rings(ft.geometry))for(let[x,y]of r){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
let k=geo?Math.cos((y0+y1)/2*Math.PI/180):1,s=Math.min((c.width-40)/((x1-x0)*k),(c.height-40)/(y1-y0));
for(let ft of F){g.beginPath();for(let r of rings(ft.geometry)){r.forEach(([x,y],i)=>g[i?'lineTo':'moveTo'](20+(x-x0)*k*s,20+(geo?y1-y:y-y0)*s))}
let p=ft.properties;if(p.fill){g.fillStyle=p.fill;g.fill('evenodd')}g.strokeStyle=p.stroke||'#555';g.lineWidth=.5;g.stroke()}}
onresize=draw;
b.onclick=async()=>{let q=new URLSearchParams();boxes().forEach(n=>q.append('layer',n));if(!q.has('layer')){m.textContent='Tick at least one layer.';return}
let r=await fetch('/extract?'+q,{method:'POST',body:file});if(!r.ok){m.textContent=await r.text();return}
let a=document.createElement('a');a.href=URL.createObjectURL(await r.blob());a.download='layers.zip';a.click()}
</script>"""

parse_gcp = lambda s: [[float(v) for v in l.split(",")] for l in s.splitlines() if l.strip()]

class H(BaseHTTPRequestHandler):
    def send(self, code, body, kind="text/plain; charset=utf-8"):
        self.send_response(code); self.send_header("Content-Type", kind); self.end_headers()
        self.wfile.write(body.encode() if isinstance(body, str) else body)
    def do_GET(self): self.send(200, PAGE, "text/html; charset=utf-8")
    def do_POST(self):
        try:
            u = urlparse(self.path); q = parse_qs(u.query)
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if u.path == "/list":
                layers = read(data)[1]
                if not layers: raise ValueError("There is no vector data in this PDF.")
                return self.send(200, json.dumps([[k, len(v)] for k, v in layers.items()]), "application/json")
            if u.path == "/preview":
                return self.send(200, json.dumps(extract(data)), "application/json")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for n, s in files(extract(data, q.get("layer"), parse_gcp(q.get("gcp", [""])[0]))): z.writestr(n, s)
            self.send(200, buf.getvalue(), "application/zip")
        except Exception as e:
            self.send(400, str(e))

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("pdf", nargs="?"); a.add_argument("-o", "--out", default="geojson")
    a.add_argument("--layers", nargs="+"); a.add_argument("--gcp"); a.add_argument("--list", action="store_true")
    a = a.parse_args()
    if not a.pdf:
        print("Open http://localhost:8000"); webbrowser.open("http://localhost:8000"); HTTPServer(("127.0.0.1", 8000), H).serve_forever()
    data = open(a.pdf, "rb").read()
    if a.list:
        for k, v in read(data)[1].items(): print(f"{len(v):6}  {k}")
    else:
        from pathlib import Path
        Path(a.out).mkdir(exist_ok=True)
        res = extract(data, a.layers, parse_gcp(open(a.gcp).read()) if a.gcp else None)
        for n, s in files(res): (Path(a.out)/n).write_text(s)
        print({k: len(v["features"]) for k, v in res.items()})
