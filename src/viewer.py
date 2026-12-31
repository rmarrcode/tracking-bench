"""Writes runs/<name>/viewer.html: a local, dependency-free frame scrubber."""
import json
from pathlib import Path
import cv2
import numpy as np
from .evaluate import load_truth


def write_viewer(run):
    run = Path(run)
    cfg = json.load(open(run / "truth" / "run.json"))
    data = dict(cfg={k: cfg[k] for k in ("scenario", "seed", "fps", "frames", "sensors", "artifacts")},
                conditions=list(cfg.get("conditions", {})), aux=cfg["aux"], truth={}, meta={}, results={})
    for s in cfg["sensors"]:
        data["truth"][s] = [dict(d=f["delivered"], t=[dict(
            n=t["name"], v=round(t["visibility"], 3), r=round(t["range_m"], 1), b=t["bbox_visible"], a=t["bbox_amodal"],
            c=t["center_px"]) for t in f["targets"]]) for f in load_truth(run, s)]
        data["meta"][s] = {r["frame"]: r for r in map(json.loads, open(run / "sensor" / f"{s}.jsonl"))}
        if cfg["aux"]:
            d = run / "truth" / f"{s}_depth_preview"
            d.mkdir(exist_ok=True)
            for p in sorted((run / "truth" / f"{s}_depth").glob("*.png")):
                z = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 10
                near = 1 - np.clip((np.log(np.maximum(z, 1)) - np.log(100)) / (np.log(3000) - np.log(100)), 0, 1)
                img = cv2.applyColorMap((near * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
                img[z == 0] = 0
                mask = cv2.imread(str(run / "truth" / f"{s}_mask" / p.name), cv2.IMREAD_UNCHANGED)
                img[mask > 0] = (90, 90, 255)
                cv2.imwrite(str(d / (p.stem + ".jpg")), img)
    for p in sorted((run / "results").glob("*.json")):
        r = json.load(open(p))
        data["results"].setdefault(r["summary"]["sensor"], []).append(
            dict(name=p.stem, epoch=r["summary"].get("epoch"), target=r["summary"]["target"],
                 frames={f["frame"]: f for f in r["frames"]}))
    (run / "viewer.html").write_text(PAGE.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/")))
    return run / "viewer.html"


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Bird tracking run viewer</title><style>
:root{color-scheme:dark}body{margin:0;padding:16px;background:#14171a;color:#dfe3e6;font:14px/1.45 system-ui}
h1{font-size:17px;margin:0 0 2px}p{margin:0 0 12px;color:#98a2aa}
#g{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:12px}
/* fit controls, frame and timeline in one window; --ar is the frame's width/height, set in draw() */
figure{margin:0;width:100%;max-width:max(240px,min(720px,calc((100vh - 270px)*var(--ar,1.3333))))}figcaption{display:flex;justify-content:space-between;gap:12px;padding:0 0 4px;font-variant-numeric:tabular-nums}
figcaption span{color:#98a2aa}canvas{width:100%;display:block;background:#000}
#bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:12px 0}#s{flex:1;min-width:200px}
button{font:inherit;padding:4px 14px}label{white-space:nowrap}.a{color:#6fdc8c}.b{color:#ffb454}
#tl{height:70px;margin-top:4px}</style>
<h1 id="h"></h1><p id="p"></p><div id="bar"><button id="play">Play</button><input id="s" type="range" min="0" value="0" aria-label="Frame">
<span id="n"></span><label><input type="checkbox" id="gt" checked> <span class="a">Truth</span></label>
<label><input type="checkbox" id="es" checked> <span class="b">Tracker or detections</span></label><select id="tr" aria-label="Tracker result"></select></div>
<div id="g"></div><p style="margin:14px 0 0">Visible fraction of each target (green), tracker or detection IoU (orange), first sensor</p><canvas id="tl" width="1200" height="70"></canvas>
<script>
const D=/*DATA*/null,C=D.cfg,$=i=>document.getElementById(i),pad=i=>String(i).padStart(6,'0');let f=0,timer=null;
$('h').textContent=C.scenario+', seed '+C.seed;$('p').textContent='Artifacts: '+(C.artifacts.join(', ')||'none')+(D.conditions.length?'. Conditions: '+D.conditions.join(', '):'');$('s').max=C.frames-1;
const names=[...new Set(Object.values(D.results).flat().map(r=>r.name.replace(/^[a-z0-9]+_/,'')))];
names.forEach(n=>$('tr').add(new Option(n)));if(!names.length)$('tr').hidden=true;
const res=s=>(D.results[s]||[]).find(r=>r.name===s+'_'+$('tr').value);
const views=[];for(const s of C.sensors){for(const k of D.aux?['image','depth']:['image']){const e=document.createElement('figure');
e.innerHTML='<figcaption><b></b><span></span></figcaption><canvas></canvas>';e.querySelector('b').textContent=s+(k=='depth'?' truth: depth and mask':' sensor');
$('g').append(e);views.push({s,k,c:e.querySelector('canvas'),i:e.querySelector('span')})}}
function load(src){return new Promise(r=>{const m=new Image;m.onload=()=>r(m);m.onerror=()=>r(null);m.src=src})}
async function draw(){const at=f;$('s').value=f;$('n').textContent='frame '+f+' / '+(C.frames-1);
await Promise.all(views.map(async v=>{const T=D.truth[v.s][at],M=D.meta[v.s][at];
const src=v.k=='depth'?'truth/'+v.s+'_depth_preview/'+pad(at)+'.jpg':T.d?'sensor/'+v.s+'/'+pad(at)+'.png':null;
const m=src&&await load(src);if(at!==f)return;const x=v.c.getContext('2d');
if(!m){x.fillStyle='#000a';x.fillRect(0,0,v.c.width,v.c.height);v.i.textContent=T.d?'image missing':'frame dropped';return}
const z=Math.max(1,Math.round(960/m.width));v.c.width=m.width*z;v.c.height=m.height*z;v.c.parentNode.style.setProperty('--ar',m.width/m.height);x.imageSmoothingEnabled=false;x.drawImage(m,0,0,v.c.width,v.c.height);
const box=(b,c,d)=>{if(!b)return;x.strokeStyle=c;x.lineWidth=2;x.setLineDash(d||[]);x.strokeRect(b[0]*z,b[1]*z,(b[2]-b[0])*z,(b[3]-b[1])*z)};
if($('gt').checked)T.t.forEach(t=>{box(t.a,'#6fdc8c',[6,5]);box(t.b,'#6fdc8c')});
const r=res(v.s),e=r&&r.frames[at],est=v.k=='image'&&$('es').checked&&e;if(est)box(e.box,'#ffb454');
v.i.textContent=v.k=='depth'?T.t.map(t=>t.n+' '+t.r+' m').join(', '):M.exposure_s!==undefined?(M.exposure_s*1e3).toFixed(2)+' ms, gain '+M.gain.toFixed(1)+'x':M.nuc?'shutter calibration, frozen':'live';
if(est)v.i.textContent+=(r.epoch!=null?', epoch '+r.epoch:'')+(e.box?', confidence ':', no detection, confidence ')+e.score.toFixed(2)}));tl()}
function tl(){const c=$('tl'),x=c.getContext('2d'),W=c.width,H=c.height,s=C.sensors[0],n=C.frames;x.clearRect(0,0,W,H);
const line=(g,col)=>{x.strokeStyle=col;x.lineWidth=2;x.beginPath();let on=false;for(let i=0;i<n;i++){const y=g(i);if(y==null){on=false;continue}const X=i/Math.max(1,n-1)*W,Y=H-4-y*(H-8);on?x.lineTo(X,Y):x.moveTo(X,Y);on=true}x.stroke()};
D.truth[s][0].t.forEach((_,k)=>line(i=>D.truth[s][i].t[k].v,'#6fdc8c'));const r=res(s);if(r)line(i=>r.frames[i]?r.frames[i].iou:null,'#ffb454');
x.fillStyle='#fff';x.fillRect(f/Math.max(1,n-1)*W-1,0,2,H)}
$('s').oninput=e=>{f=+e.target.value;draw()};$('gt').onchange=$('es').onchange=$('tr').onchange=draw;
$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>{f=(f+1)%C.frames;draw()},1000/C.fps);$('play').textContent=timer?'Pause':'Play'};
$('tl').onclick=e=>{f=Math.round(e.offsetX/$('tl').clientWidth*(C.frames-1));draw()};
addEventListener('keydown',e=>{if(e.target.id=='s')return;const d={ArrowRight:1,ArrowLeft:-1}[e.key];if(d){f=Math.min(C.frames-1,Math.max(0,f+d));draw()}});
f=Math.min(C.frames-1,Math.max(0,parseInt(location.hash.slice(1))||0));draw();</script></html>"""
