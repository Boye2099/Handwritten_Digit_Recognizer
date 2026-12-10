import os
from flask import Flask, request, jsonify, Response
from PIL import Image
import digit_reader

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024   # 8 MB uploads

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Real-World Digit Reader</title>
<style>
  :root { --bg:#f7f6f2; --ink:#1b1f2a; --muted:#5d6472; --line:#d9d6cc;
          --accent:#2447d6; --ok:#15803d; --bad:#c62828; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.5 Georgia, "Times New Roman", serif; }
  main { max-width:680px; margin:0 auto; padding:28px 18px 60px; }
  h1 { font-size:1.9rem; margin:0 0 6px; line-height:1.2; }
  p.lead { margin:0 0 24px; color:var(--muted); max-width:60ch; }
  h2 { font-size:1.1rem; margin:28px 0 10px; }
  .tabs { display:flex; gap:8px; margin-bottom:14px; }
  .tabs button { flex:1; padding:10px; border:1px solid var(--line); background:#fff;
         font:inherit; cursor:pointer; border-radius:6px; }
  .tabs button[aria-pressed="true"] { background:var(--ink); color:#fff; border-color:var(--ink); }
  .panel { background:#fff; border:1px solid var(--line); border-radius:8px; padding:16px; }
  canvas { width:100%; height:auto; border:1px solid var(--line); border-radius:6px;
           background:#fff; touch-action:none; display:block; }
  input[type=file] { width:100%; padding:10px 0; font:inherit; }
  .row { display:flex; gap:8px; margin-top:12px; }
  .row button { padding:11px 18px; border-radius:6px; font:inherit; cursor:pointer;
         border:1px solid var(--accent); }
  .go { background:var(--accent); color:#fff; flex:1; }
  .alt { background:#fff; color:var(--accent); }
  button:focus-visible, input:focus-visible { outline:3px solid #9bb0ff; outline-offset:2px; }
  .hint { color:var(--muted); font-size:.92rem; margin:10px 0 0; }
  #out { display:none; }
  .number { font-size:3rem; letter-spacing:.12em; margin:0; }
  #annot { max-width:100%; border:1px solid var(--line); border-radius:6px; margin-top:10px; background:#000; }
  ul.digits { list-style:none; padding:0; margin:12px 0 0; display:flex; flex-wrap:wrap; gap:8px; }
  ul.digits li { border:1px solid var(--line); border-radius:6px; padding:6px 12px; background:#fff; }
  ul.digits li.low { border-color:var(--bad); color:var(--bad); }
  .err { color:var(--bad); margin-top:10px; }
</style>
</head>
<body>
<main>
  <h1>Real-World Digit Reader</h1>
  <p class="lead">Read handwritten digits and whole numbers from a photo or from your own drawing. Digits the model is unsure about are marked in red.</p>

  <div class="tabs" role="group" aria-label="Input method">
    <button id="tabPhoto" aria-pressed="true">Upload a photo</button>
    <button id="tabDraw" aria-pressed="false">Draw a number</button>
  </div>

  <div class="panel" id="photoPanel">
    <input type="file" id="file" accept="image/*">
    <p class="hint">Best results: dark pen on plain paper, good light, digits not touching.</p>
    <div class="row"><button class="go" id="readPhoto">Read number</button></div>
  </div>

  <div class="panel" id="drawPanel" hidden>
    <canvas id="pad" width="600" height="240"></canvas>
    <p class="hint">Write one or more digits, leaving a small gap between them.</p>
    <div class="row">
      <button class="go" id="readDraw">Read number</button>
      <button class="alt" id="clear">Clear</button>
    </div>
  </div>

  <div id="msg" class="err" role="alert"></div>

  <section id="out" aria-live="polite">
    <h2>Result</h2>
    <p class="number" id="text"></p>
    <ul class="digits" id="list"></ul>
    <img id="annot" alt="Detected digits with boxes">
  </section>
</main>

<script>
const $ = id => document.getElementById(id);
const pad = $("pad"), ctx = pad.getContext("2d");

function resetPad() { ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, pad.width, pad.height); }
resetPad();
ctx.lineWidth = 16; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = "#000";

let drawing = false;
function pos(e) {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height];
}
pad.addEventListener("pointerdown", e => { drawing = true; pad.setPointerCapture(e.pointerId);
  const [x, y] = pos(e); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 0.1, y + 0.1); ctx.stroke(); });
pad.addEventListener("pointermove", e => { if (!drawing) return;
  const [x, y] = pos(e); ctx.lineTo(x, y); ctx.stroke(); });
["pointerup", "pointercancel"].forEach(t => pad.addEventListener(t, () => drawing = false));
$("clear").onclick = () => { resetPad(); $("out").style.display = "none"; $("msg").textContent = ""; };

function showTab(photo) {
  $("photoPanel").hidden = !photo; $("drawPanel").hidden = photo;
  $("tabPhoto").setAttribute("aria-pressed", photo); $("tabDraw").setAttribute("aria-pressed", !photo);
}
$("tabPhoto").onclick = () => showTab(true);
$("tabDraw").onclick = () => showTab(false);

async function send(blob, name) {
  $("msg").textContent = "Reading..."; $("out").style.display = "none";
  const fd = new FormData(); fd.append("image", blob, name);
  try {
    const res = await fetch("/predict", { method: "POST", body: fd });
    let data = null;
    try { data = await res.json(); } catch (e) {}
    if (!res.ok || !data) {
      $("msg").textContent = (data && data.error) || ("Server error (" + res.status + "). Wait a minute and try again.");
      return;
    }
    $("msg").textContent = "";
    $("text").textContent = data.text;
    $("annot").src = data.image;
    $("list").innerHTML = "";
    data.digits.forEach((d, i) => {
      const li = document.createElement("li");
      li.className = d.low ? "low" : "";
      li.textContent = "Digit " + (i + 1) + ": " + d.digit + " (" + Math.round(d.confidence * 100) + "%)" +
                       (d.low ? " check this one" : "");
      $("list").appendChild(li);
    });
    $("out").style.display = "block";
  } catch (e) { $("msg").textContent = "Could not reach the server. Try again."; }
}
$("readPhoto").onclick = () => {
  const f = $("file").files[0];
  if (!f) { $("msg").textContent = "Choose a photo first."; return; }
  send(f, f.name);
};
$("readDraw").onclick = () => pad.toBlob(b => send(b, "drawing.png"), "image/png");
</script>
</body>
</html>
"""


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(status="ok", model_loaded=digit_reader.model_available())


@app.post("/predict")
def predict():
    if not digit_reader.model_available():
        return jsonify(error="The model file digit_model.npz is missing from the server. "
                             "Upload it to the GitHub repo and redeploy."), 503
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image received."), 400
    try:
        img = Image.open(f.stream)
        img.load()
    except Exception:
        return jsonify(error="That file is not a readable image."), 400
    try:
        result = digit_reader.read_image(img)
    except Exception as e:
        app.logger.exception("prediction failed")
        return jsonify(error="Could not read this image (%s). Try another photo." % type(e).__name__), 500
    if result is None:
        return jsonify(error="No digits found. Try dark pen on plain paper in good light."), 422
    return jsonify(result)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="Image is too large. Keep it under 8 MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
