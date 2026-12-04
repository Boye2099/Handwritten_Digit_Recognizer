import io, time, base64
from flask import Flask, request, jsonify, Response
from PIL import Image
import digit_core as dc

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024   # 15 MB upload cap
model = dc.get_model()


def b64(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="That image is too large (max 15 MB)."), 413


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image received."), 400
    try:
        img = Image.open(f.stream).convert("RGBA")
    except Exception:
        return jsonify(error="That file isn't a readable image."), 400
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img).convert("RGB")
    t0 = time.perf_counter()
    res = dc.read_digits(img, model)
    ms = round((time.perf_counter() - t0) * 1000)
    if res is None:
        return jsonify(error="No digits found. Use dark pen on plain paper in good light.")
    return jsonify(
        text=res["text"], ms=ms, threshold=dc.LOW_CONF,
        annotated=b64(res["annotated"]),
        digits=[{"d": int(d), "c": float(c), "img": b64(t), "low": bool(c < dc.LOW_CONF)}
                for d, c, t in zip(res["digits"], res["conf"], res["tiles"])])


@app.get("/")
def home():
    return Response(PAGE, mimetype="text/html")


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Digit Reader · Handwriting to number</title>
<style>
:root{--bg:#f5f6fa;--surface:#fff;--surface-2:#f1f3f9;--text:#0f172a;--muted:#64748b;--border:#e3e7ef;
--accent:#4f46e5;--accent-2:#7c3aed;--accent-soft:#eef0ff;--ok:#16a34a;--ok-soft:#e8f7ee;--bad:#dc2626;--bad-soft:#fdeceb;
--shadow:0 1px 2px rgba(15,23,42,.05),0 8px 24px rgba(15,23,42,.06);--r:18px}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#0b1020;--surface:#131a2e;--surface-2:#1a2240;--text:#e8ecf8;--muted:#8d9ac0;--border:#242d4d;--accent:#818cf8;--accent-2:#a78bfa;--accent-soft:#1d2450;--ok:#4ade80;--ok-soft:#12301f;--bad:#f87171;--bad-soft:#3a1717;--shadow:0 1px 2px rgba(0,0,0,.4),0 10px 30px rgba(0,0,0,.35)}}
:root[data-theme=dark]{--bg:#0b1020;--surface:#131a2e;--surface-2:#1a2240;--text:#e8ecf8;--muted:#8d9ac0;--border:#242d4d;--accent:#818cf8;--accent-2:#a78bfa;--accent-soft:#1d2450;--ok:#4ade80;--ok-soft:#12301f;--bad:#f87171;--bad-soft:#3a1717;--shadow:0 1px 2px rgba(0,0,0,.4),0 10px 30px rgba(0,0,0,.35)}
*{box-sizing:border-box}html{color-scheme:light dark}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
body::before{content:"";position:fixed;inset:0 0 auto 0;height:340px;background:radial-gradient(60% 100% at 50% 0,var(--accent-soft),transparent);pointer-events:none;z-index:-1}
button,input{font:inherit;color:inherit}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:8px}
.wrap{max-width:1080px;margin:0 auto;padding:20px 20px 56px}
header{display:flex;align-items:center;justify-content:space-between;padding:6px 0 26px}
.brand{display:flex;align-items:center;gap:12px;font-weight:700;font-size:17px}
.logo{width:38px;height:38px;border-radius:11px;display:grid;place-items:center;color:#fff;font-weight:800;background:linear-gradient(135deg,var(--accent),var(--accent-2));box-shadow:0 6px 16px rgba(79,70,229,.35)}
.icon-btn{width:40px;height:40px;border-radius:12px;border:1px solid var(--border);background:var(--surface);cursor:pointer;display:grid;place-items:center}
.icon-btn:hover{background:var(--surface-2)}
.hero h1{font-size:clamp(26px,4vw,38px);line-height:1.15;margin:0 0 8px;letter-spacing:-.02em}
.hero p{margin:0 0 26px;color:var(--muted);max-width:620px}
.tags{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:26px}
.tag{font-size:12px;padding:4px 10px;border-radius:99px;border:1px solid var(--border);background:var(--surface);color:var(--muted)}
.grid{display:grid;gap:20px;grid-template-columns:1fr}
@media (min-width:900px){.grid{grid-template-columns:1.05fr .95fr;align-items:start}}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--r);box-shadow:var(--shadow);padding:20px}
.card h2{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 14px;font-weight:600}
.seg{display:grid;grid-template-columns:1fr 1fr;gap:4px;padding:4px;background:var(--surface-2);border-radius:12px;margin-bottom:16px}
.seg button{border:0;background:transparent;padding:9px;border-radius:9px;cursor:pointer;color:var(--muted);font-weight:600}
.seg button[aria-selected=true]{background:var(--surface);color:var(--text);box-shadow:0 1px 3px rgba(0,0,0,.12)}
.padbox{position:relative;border-radius:14px;overflow:hidden;border:1px solid var(--border);background:#fff}
canvas{display:block;width:100%;height:auto;touch-action:none;cursor:crosshair}
.hint{position:absolute;inset:0;display:grid;place-items:center;color:#94a3b8;pointer-events:none;font-size:18px;transition:opacity .2s}
.hint.hide{opacity:0}
.tools{display:flex;align-items:center;gap:10px;margin-top:12px;flex-wrap:wrap}
.tools label{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;flex:1;min-width:150px}
input[type=range]{flex:1;accent-color:var(--accent)}
.btn{border:1px solid var(--border);background:var(--surface);padding:9px 14px;border-radius:10px;cursor:pointer;font-weight:600;font-size:14px}
.btn:hover:not(:disabled){background:var(--surface-2)}.btn:disabled{opacity:.45;cursor:not-allowed}
.primary{width:100%;margin-top:16px;padding:14px;font-size:16px;border:0;border-radius:12px;color:#fff;font-weight:700;cursor:pointer;background:linear-gradient(135deg,var(--accent),var(--accent-2));box-shadow:0 8px 20px rgba(79,70,229,.3);display:flex;gap:10px;align-items:center;justify-content:center;transition:transform .12s,filter .12s}
.primary:hover:not(:disabled){filter:brightness(1.07);transform:translateY(-1px)}
.primary:disabled{opacity:.7;cursor:progress}
kbd{font:12px ui-monospace,monospace;padding:2px 6px;border-radius:6px;background:rgba(255,255,255,.22)}
.spin{width:18px;height:18px;border-radius:50%;border:2.5px solid rgba(255,255,255,.4);border-top-color:#fff;animation:sp .7s linear infinite;display:none}
.loading .spin{display:block}.loading kbd{display:none}
@keyframes sp{to{transform:rotate(360deg)}}
.drop{display:grid;place-items:center;text-align:center;gap:6px;padding:42px 16px;border:2px dashed var(--border);border-radius:14px;cursor:pointer;color:var(--muted);transition:.15s}
.drop:hover,.drop.over{border-color:var(--accent);background:var(--accent-soft);color:var(--text)}
.drop b{color:var(--text)}.drop svg{opacity:.7}
.file{display:none;gap:14px;align-items:center;padding:12px;border:1px solid var(--border);border-radius:14px;background:var(--surface-2)}
.file.show{display:flex}.file img{width:76px;height:76px;object-fit:cover;border-radius:10px;background:#fff}
.file .meta{flex:1;min-width:0}.file .name{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.file .size{color:var(--muted);font-size:13px}
.empty{text-align:center;padding:36px 12px;color:var(--muted)}
.empty svg{margin-bottom:10px;opacity:.8}.empty b{display:block;color:var(--text);margin-bottom:4px}
.number{display:flex;align-items:center;justify-content:space-between;gap:12px}
.num{font-size:clamp(44px,8vw,72px);font-weight:800;letter-spacing:.06em;line-height:1;font-variant-numeric:tabular-nums;background:linear-gradient(135deg,var(--accent),var(--accent-2));-webkit-background-clip:text;background-clip:text;color:transparent;word-break:break-all}
.summary{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0 4px}
.pill{font-size:12px;padding:4px 10px;border-radius:99px;background:var(--surface-2);color:var(--muted)}
.pill.ok{background:var(--ok-soft);color:var(--ok)}.pill.bad{background:var(--bad-soft);color:var(--bad)}
.digits{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:12px;margin-top:16px}
.dcard{border:1px solid var(--border);border-radius:14px;padding:10px;background:var(--surface-2);animation:in .35s both}
.dcard.low{border-color:var(--bad);background:var(--bad-soft)}
.dcard img{width:100%;aspect-ratio:1;border-radius:9px;image-rendering:pixelated;background:#000;display:block}
.drow{display:flex;justify-content:space-between;align-items:baseline;margin:8px 0 6px}
.drow strong{font-size:22px}.drow span{font-size:12px;color:var(--muted)}
.bar{height:6px;border-radius:9px;background:var(--border);overflow:hidden}
.bar i{display:block;height:100%;border-radius:9px;background:var(--ok);transform-origin:left;animation:grow .6s both}
.low .bar i{background:var(--bad)}
.flag{font-size:11px;font-weight:700;color:var(--bad);margin-top:6px;text-transform:uppercase;letter-spacing:.05em}
@keyframes in{from{opacity:0;transform:translateY(8px)}}@keyframes grow{from{transform:scaleX(0)}}
details{margin-top:16px;border-top:1px solid var(--border);padding-top:12px}
summary{cursor:pointer;color:var(--muted);font-weight:600;font-size:13px}
details img{width:100%;margin-top:10px;border-radius:10px;background:#000}
.steps{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));margin-top:20px}
.step{padding:14px;border-radius:14px;border:1px solid var(--border);background:var(--surface)}
.step b{display:flex;gap:8px;align-items:center}.step b em{font-style:normal;width:22px;height:22px;border-radius:7px;background:var(--accent-soft);color:var(--accent);display:grid;place-items:center;font-size:12px}
.step p{margin:6px 0 0;color:var(--muted);font-size:13px}
footer{margin-top:30px;text-align:center;color:var(--muted);font-size:13px}
#toasts{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);display:grid;gap:8px;z-index:10;width:min(92vw,420px)}
.toast{background:var(--text);color:var(--bg);padding:12px 16px;border-radius:12px;box-shadow:var(--shadow);animation:in .25s both;font-size:14px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body>
<div class="wrap">
<header>
  <div class="brand"><div class="logo">7</div>Digit Reader</div>
  <button class="icon-btn" id="theme" aria-label="Toggle dark mode" title="Toggle theme">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg></button>
</header>

<section class="hero">
  <h1>Turn handwriting into numbers.</h1>
  <p>Draw digits or drop in a photo. The network reads each one and tells you how sure it is.</p>
  <div class="tags"><span class="tag">scikit-learn</span><span class="tag">MLPClassifier 256 → 128</span><span class="tag">Trained on MNIST</span></div>
</section>

<div class="grid">
<section class="card" aria-labelledby="in-h">
  <h2 id="in-h">Input</h2>
  <div class="seg" role="tablist">
    <button role="tab" id="t-draw" aria-selected="true">✏️ Draw</button>
    <button role="tab" id="t-up" aria-selected="false">🖼️ Upload photo</button>
  </div>

  <div id="p-draw">
    <div class="padbox"><canvas id="pad" width="900" height="320" aria-label="Drawing area"></canvas>
      <div class="hint" id="hint">Write a number here</div></div>
    <div class="tools">
      <label>Brush <input type="range" id="brush" min="8" max="30" value="16" aria-label="Brush size"></label>
      <button class="btn" id="undo" disabled>Undo</button>
      <button class="btn" id="clear" disabled>Clear</button>
    </div>
  </div>

  <div id="p-up" hidden>
    <label class="drop" id="drop" tabindex="0">
      <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4m0 0L7 9m5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>
      <span><b>Drop an image</b> or click to browse</span>
      <span style="font-size:13px">You can also paste with Ctrl+V</span>
      <input type="file" id="file" accept="image/*" hidden>
    </label>
    <div class="file" id="filebox"><img id="thumb" alt="Selected image preview">
      <div class="meta"><div class="name" id="fname"></div><div class="size" id="fsize"></div></div>
      <button class="btn" id="rmfile">Remove</button></div>
  </div>

  <button class="primary" id="go"><span class="spin"></span><span id="golabel">Read number</span><kbd>Ctrl ⏎</kbd></button>
</section>

<section class="card" aria-labelledby="out-h" aria-live="polite">
  <h2 id="out-h">Result</h2>
  <div class="empty" id="empty">
    <svg width="54" height="54" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="3"/><path d="M8 15l2.5-6L13 15m-3.8-2h3.6M16 9v6"/></svg>
    <b>Nothing read yet</b>Draw or upload digits, then press Read number.
  </div>
  <div id="result" hidden>
    <div class="number"><div class="num" id="num"></div><button class="btn" id="copy">Copy</button></div>
    <div class="summary" id="summary"></div>
    <div class="digits" id="digits"></div>
    <details><summary>What the pipeline saw</summary><img id="ann" alt="Detected digits with boxes"></details>
  </div>
</section>
</div>

<div class="steps">
  <div class="step"><b><em>1</em>Train</b><p>Neural net learns from 70,000 digits plus shifted copies.</p></div>
  <div class="step"><b><em>2</em>Clean</b><p>Remove shadows, then Otsu threshold gives white ink on black.</p></div>
  <div class="step"><b><em>3</em>Cut</b><p>Find each digit as a blob and box it, left to right.</p></div>
  <div class="step"><b><em>4</em>Shape</b><p>Resize to 20×20 and center by mass in 28×28.</p></div>
  <div class="step"><b><em>5</em>Read</b><p>Predict each digit and report confidence.</p></div>
</div>
<footer>Tip: leave gaps between digits. Touching digits are read as one.</footer>
</div>
<div id="toasts" role="status"></div>

<script>
const $=id=>document.getElementById(id);
const el=(t,c,x)=>{const n=document.createElement(t);if(c)n.className=c;if(x!==undefined)n.textContent=x;return n};

/* theme */
const root=document.documentElement;
try{const s=localStorage.getItem('theme');if(s)root.dataset.theme=s}catch(e){}
$('theme').onclick=()=>{const dark=getComputedStyle(root).colorScheme==='dark'&&(root.dataset.theme==='dark'||(!root.dataset.theme&&matchMedia('(prefers-color-scheme:dark)').matches));
 root.dataset.theme=dark?'light':'dark';try{localStorage.setItem('theme',root.dataset.theme)}catch(e){}};

/* toast */
function toast(m){const t=el('div','toast',m);$('toasts').appendChild(t);setTimeout(()=>t.remove(),4200)}

/* tabs */
let mode='draw',file=null;
function setMode(m){mode=m;
 $('t-draw').setAttribute('aria-selected',m==='draw');$('t-up').setAttribute('aria-selected',m==='up');
 $('p-draw').hidden=m!=='draw';$('p-up').hidden=m!=='up'}
$('t-draw').onclick=()=>setMode('draw');$('t-up').onclick=()=>setMode('up');

/* canvas */
const pad=$('pad'),ctx=pad.getContext('2d',{willReadFrequently:true});
let drawing=false,history=[],inked=false;
function blank(){ctx.fillStyle='#fff';ctx.fillRect(0,0,pad.width,pad.height)}blank();
function sync(){$('hint').classList.toggle('hide',inked);$('undo').disabled=!history.length;$('clear').disabled=!inked}
function xy(e){const r=pad.getBoundingClientRect();return[(e.clientX-r.left)*pad.width/r.width,(e.clientY-r.top)*pad.height/r.height]}
pad.addEventListener('pointerdown',e=>{pad.setPointerCapture(e.pointerId);
 history.push(ctx.getImageData(0,0,pad.width,pad.height));if(history.length>20)history.shift();
 drawing=inked=true;const[x,y]=xy(e);const w=+$('brush').value;
 ctx.fillStyle='#000';ctx.strokeStyle='#000';ctx.lineWidth=w;ctx.lineCap=ctx.lineJoin='round';
 ctx.beginPath();ctx.arc(x,y,w/2,0,7);ctx.fill();ctx.beginPath();ctx.moveTo(x,y);sync()});
pad.addEventListener('pointermove',e=>{if(!drawing)return;const[x,y]=xy(e);ctx.lineTo(x,y);ctx.stroke()});
['pointerup','pointercancel'].forEach(n=>pad.addEventListener(n,()=>drawing=false));
$('undo').onclick=()=>{const s=history.pop();if(s)ctx.putImageData(s,0,0);inked=history.length>0;sync()};
$('clear').onclick=()=>{history=[];inked=false;blank();sync()};
sync();

/* upload */
const fmt=b=>b>1048576?(b/1048576).toFixed(1)+' MB':Math.round(b/1024)+' KB';
function setFile(f){
 if(!f||!f.type.startsWith('image/')){toast('Please choose an image file.');return}
 file=f;$('thumb').src=URL.createObjectURL(f);$('fname').textContent=f.name||'Pasted image';
 $('fsize').textContent=fmt(f.size);$('filebox').classList.add('show');$('drop').hidden=true;setMode('up')}
$('rmfile').onclick=()=>{file=null;$('file').value='';$('filebox').classList.remove('show');$('drop').hidden=false};
$('file').onchange=e=>setFile(e.target.files[0]);
const drop=$('drop');
drop.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('file').click()}};
['dragenter','dragover'].forEach(n=>drop.addEventListener(n,e=>{e.preventDefault();drop.classList.add('over')}));
['dragleave','drop'].forEach(n=>drop.addEventListener(n,e=>{e.preventDefault();drop.classList.remove('over')}));
drop.addEventListener('drop',e=>setFile(e.dataTransfer.files[0]));
window.addEventListener('paste',e=>{const it=[...(e.clipboardData?.items||[])].find(i=>i.type.startsWith('image/'));if(it)setFile(it.getAsFile())});

/* predict */
let busy=false;
async function read(){
 if(busy)return;
 let blob;
 if(mode==='draw'){if(!inked){toast('Draw some digits first.');return}blob=await new Promise(r=>pad.toBlob(r,'image/png'))}
 else{if(!file){toast('Choose an image first.');return}blob=file}
 busy=true;$('go').classList.add('loading');$('go').disabled=true;$('golabel').textContent='Reading…';
 try{
  const fd=new FormData();fd.append('image',blob,'input.png');
  const r=await fetch('/predict',{method:'POST',body:fd});
  const d=await r.json().catch(()=>({error:'Unexpected server response.'}));
  if(d.error)toast(d.error);else render(d);
 }catch(e){toast('Could not reach the server. Is app.py still running?')}
 finally{busy=false;$('go').classList.remove('loading');$('go').disabled=false;$('golabel').textContent='Read number'}
}
$('go').onclick=read;
window.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter')read()});

function render(d){
 $('empty').hidden=true;$('result').hidden=false;
 $('num').textContent=d.text;$('ann').src=d.annotated;
 const low=d.digits.filter(x=>x.low).length,s=$('summary');s.replaceChildren(
  el('span','pill',d.digits.length+(d.digits.length===1?' digit':' digits')),
  el('span','pill '+(low?'bad':'ok'),low?low+' to double-check':'All confident'),
  el('span','pill',d.ms+' ms'));
 const box=$('digits');box.replaceChildren();
 d.digits.forEach((x,i)=>{
  const c=el('div','dcard'+(x.low?' low':''));c.style.animationDelay=i*70+'ms';
  const im=el('img');im.src=x.img;im.alt='Digit '+(i+1)+' as seen by the network';
  const row=el('div','drow');row.append(el('strong',0,x.d),el('span',0,(x.c*100).toFixed(1)+'%'));
  const bar=el('div','bar'),fill=el('i');fill.style.width=(x.c*100)+'%';fill.style.animationDelay=i*70+'ms';bar.append(fill);
  c.append(im,row,bar);if(x.low)c.append(el('div','flag','Check this one'));
  box.append(c)});
}
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('num').textContent);toast('Copied '+$('num').textContent)}catch(e){toast('Copy not available here.')}};
</script></body></html>"""

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
