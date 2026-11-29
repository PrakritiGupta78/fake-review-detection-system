"""
ReviewCheck - fake review detector (Flask + Groq free API + SQLite).
Run:  pip install flask requests scikit-learn
      python app.py   ->  open http://localhost:5000
"""
import csv, io, json, os, pickle, re, sqlite3, time
import requests
from flask import Flask, request, jsonify



def load_env():
    """Read KEY=value lines from a local .env file (which is git-ignored) into the environment."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


load_env()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")  # never hardcode the key; set it in .env or the environment

BASE = "https://api.groq.com/openai/v1"
HEADERS = {"Authorization": f"Bearer {GROQ_API_KEY}"}
PREFERRED = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "llama-3.1-8b-instant",
             "openai/gpt-oss-20b", "meta-llama/llama-4-scout-17b-16e-instruct"]
SKIP = ("whisper", "tts", "guard", "orpheus", "embed", "safeguard")
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reviews.db")
_model = None
app = Flask(__name__)

SYSTEM = """You are an expert at detecting fake, paid, or AI-generated product/service reviews.
Judge the text (and reviewer info if given). Look for: generic praise with no concrete detail,
exaggerated or repetitive superlatives, marketing language, no personal experience, unnatural
phrasing, keyword stuffing, mentions of incentives or free products, and rating/text mismatch.
Genuine reviews usually have specific details, mixed feelings, and natural imperfections.
Be calibrated: short or vague reviews are uncertain, not automatically fake.
Reply with ONLY a JSON object, no markdown:
{"fake_probability": <integer 0-100>, "confidence": "low"|"medium"|"high",
 "red_flags": [<short strings>], "genuine_signals": [<short strings>],
 "explanation": "<2-3 plain sentences>"}"""


def db():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS checks(id INTEGER PRIMARY KEY, ts REAL, batch TEXT,
                 review TEXT, verdict TEXT, prob INTEGER)""")
    return c


def get_model():
    global _model
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Copy .env.example to .env and add your Groq key.")
    if _model:
        return _model
    if os.getenv("GROQ_MODEL"):
        _model = os.getenv("GROQ_MODEL")
    else:
        r = requests.get(f"{BASE}/models", headers=HEADERS, timeout=15)
        r.raise_for_status()
        ids = [m["id"] for m in r.json()["data"]]
        _model = next((p for p in PREFERRED if p in ids), None) or \
                 next(i for i in ids if not any(s in i.lower() for s in SKIP))
    print("Using model:", _model)
    return _model


def ask(msg):
    body = {"model": get_model(), "temperature": 0, "max_tokens": 1500,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}]}
    for _ in range(3):
        r = requests.post(f"{BASE}/chat/completions", headers=HEADERS, json=body, timeout=40)
        if r.status_code == 400 and "response_format" in body:
            body.pop("response_format")
        elif r.status_code == 429:
            time.sleep(4)
        else:
            break
    if not r.ok:
        raise RuntimeError(f"Groq error {r.status_code}: {r.text[:200]}")
    m = re.search(r"\{.*\}", r.json()["choices"][0]["message"]["content"], re.S)
    return json.loads(m.group(0))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def local_signals(d, batch, review):
    """Rule-based checks: reviewer history and near-duplicates inside one upload."""
    flags, bonus = [], 0
    n, age = num(d.get("reviewer_reviews")), num(d.get("account_age_days"))
    if n is not None and n <= 1:
        flags.append("Reviewer has only 1 review"); bonus += 10
    if age is not None and age < 14:
        flags.append(f"Account is only {int(age)} days old"); bonus += 10
    if batch:
        words = set(re.findall(r"\w+", review.lower()))
        with db() as c:
            rows = c.execute("SELECT review FROM checks WHERE batch=?", (batch,)).fetchall()
        for r in rows:
            w2 = set(re.findall(r"\w+", r["review"].lower()))
            if words and w2 and len(words & w2) / len(words | w2) >= 0.8:
                flags.append("Near-duplicate of another review in this upload"); bonus += 20
                break
    return flags, bonus


MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_model.pkl")
_ml = None
try:
    with open(MODEL_PATH, "rb") as fh:
        _ml = pickle.load(fh)
except Exception:
    pass


def ml_predict(text):
    """Fake probability (0-100) from the model YOU trained, or None if not trained yet."""
    if not _ml:
        return None
    return round(float(_ml["pipe"].predict_proba([text])[0][1]) * 100)


@app.get("/api/ml")
def ml_status():
    return jsonify(_ml["metrics"] if _ml else {})


@app.post("/api/train")
def train():
    """Train TF-IDF + logistic regression on an uploaded labeled CSV (review/text + label)."""
    global _ml
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
    except ImportError:
        return jsonify(error="Install scikit-learn first: pip install scikit-learn"), 500
    up = request.files.get("file")
    if not up:
        return jsonify(error="Choose a CSV file."), 400
    X, y = [], []
    for row in csv.DictReader(io.StringIO(up.read().decode("utf-8-sig", "ignore"))):
        row = {(k or "").strip().lower(): (v or "") for k, v in row.items()}
        text = row.get("review") or row.get("text") or row.get("text_") or ""
        lab = row.get("label", "").strip().lower()
        if len(text) < 10 or not lab:
            continue
        X.append(text)
        y.append(1 if re.match(r"(fake|1|true|yes|cg)", lab) else 0)  # CG = computer-generated
        if len(X) >= 20000:
            break
    if len(X) < 40 or len(set(y)) < 2:
        return jsonify(error="Need at least 40 labeled reviews with both fake and genuine examples."), 400
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2 if len(X) > 500 else 1),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    m = dict(n=len(X), test=len(yte), accuracy=round(accuracy_score(yte, pred) * 100), precision=round(pr * 100),
             recall=round(rc * 100), f1=round(f1 * 100), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    _ml = {"pipe": pipe, "metrics": m}
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(_ml, fh)
    return jsonify(m)


@app.post("/api/analyze")
def analyze():
    d = request.get_json(silent=True) or {}
    review = (d.get("review") or "").strip()[:4000]
    if len(review) < 10:
        return jsonify(error="Review is too short (at least 10 characters)."), 400
    msg = (f"Star rating: {d.get('rating') or 'not given'}\n"
           f"Reviewer's total reviews: {d.get('reviewer_reviews') or 'unknown'}; "
           f"account age in days: {d.get('account_age_days') or 'unknown'}\n\n"
           f"Review text:\n<review>\n{review}\n</review>")
    try:
        out = ask(msg)
    except Exception as e:
        return jsonify(error=str(e)), 500
    flags, bonus = local_signals(d, d.get("batch"), review)
    out["red_flags"] = (out.get("red_flags") or []) + flags
    p = max(0, min(100, int(num(out.get("fake_probability")) or 0) + bonus))
    out["fake_probability"] = p
    out["verdict"] = "likely_fake" if p >= 70 else "suspicious" if p >= 40 else "genuine"
    out["ml_probability"] = ml_predict(review)
    with db() as c:
        c.execute("INSERT INTO checks(ts,batch,review,verdict,prob) VALUES(?,?,?,?,?)",
                  (time.time(), d.get("batch"), review, out["verdict"], p))
    return jsonify(out)


@app.get("/api/stats")
def stats():
    with db() as c:
        rows = c.execute("SELECT ts, review, verdict, prob FROM checks ORDER BY id DESC").fetchall()
    verdicts, days = {}, {}
    for r in rows:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
        day = time.strftime("%d %b", time.localtime(r["ts"]))
        days.setdefault(day, [0, 0])[0 if r["verdict"] == "genuine" else 1] += 1
    return jsonify(total=len(rows), verdicts=verdicts,
                   avg=round(sum(r["prob"] for r in rows) / len(rows)) if rows else 0,
                   days=[[k, *v] for k, v in list(days.items())[:7][::-1]],
                   recent=[{"review": r["review"][:90], "verdict": r["verdict"], "prob": r["prob"]}
                           for r in rows[:10]])


@app.delete("/api/history")
def clear():
    with db() as c:
        c.execute("DELETE FROM checks")
    return jsonify(ok=True)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ReviewCheck</title>
<style>
:root{--bg:#eef1f8;--ink:#16213e;--mute:#667089;--line:#dbe0ee;--card:#fff;--pri:#3d5afe;--ok:#0ca678;--warn:#e8890c;--bad:#d6336c}
@media(prefers-color-scheme:dark){:root{--bg:#0e1424;--ink:#e8ecf8;--mute:#93a0c0;--line:#25304d;--card:#161e36;--ok:#38d9a9;--warn:#ffa94d;--bad:#ff6b9a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;padding:14px 24px;background:#16213e;color:#fff}
.brand{font-size:1.25rem;font-weight:700}.brand b{color:#8da2ff}
nav{display:flex;gap:6px;flex-wrap:wrap}
nav button{background:transparent;color:#c9d2f2;border:0;padding:8px 14px;border-radius:8px;font:600 .9rem inherit;cursor:pointer}
nav button.on{background:#3d5afe;color:#fff}
main{max-width:960px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:2.2rem;line-height:1.15;margin:0 0 6px}
h2{margin:0 0 4px}
.mute{color:var(--mute)}.small{font-size:.85rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px;margin-top:20px}
label{display:block;font-weight:600;font-size:.85rem;margin:0 0 5px}
textarea,select,input[type=number]{width:100%;padding:11px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);font:inherit}
textarea{min-height:130px;resize:vertical}
.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:12px}
.btn{background:var(--pri);color:#fff;border:0;border-radius:8px;padding:11px 20px;font:600 .95rem inherit;cursor:pointer}
.btn.ghost{background:transparent;color:var(--ink);border:1px solid var(--line);font-weight:500;padding:7px 12px;font-size:.85rem}
.btn:disabled{opacity:.5;cursor:wait}
:focus-visible{outline:3px solid var(--warn);outline-offset:2px}
.actions{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:16px}
.gauge{width:230px;display:block}
.trk,.val{fill:none;stroke-width:16;stroke-linecap:round}.trk{stroke:var(--line)}
.val{transition:stroke-dasharray .6s}
.gp{font-size:30px;font-weight:700;fill:var(--ink)}.gl{font-size:10px;fill:var(--mute)}
.res{display:flex;gap:28px;flex-wrap:wrap;align-items:center}.res>div:last-child{flex:1;min-width:240px}
.verdict{font-size:1.5rem;font-weight:700;margin:0}
h3{font-size:.95rem;margin:16px 0 4px}ul{margin:0;padding-left:20px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-top:16px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.tile b{display:block;font-size:1.8rem;line-height:1.2}
.tw{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.9rem}
th,td{padding:9px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:.8rem;font-weight:600;white-space:nowrap;color:var(--c);background:color-mix(in srgb,var(--c) 15%,transparent)}
.prog{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:14px}.prog i{display:block;height:100%;width:0;background:var(--pri);transition:width .3s}
.drop{display:block;border:2px dashed var(--line);border-radius:12px;padding:22px;text-align:center;cursor:pointer;color:var(--mute)}
.drop input{display:none}
.dashgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px;margin-top:16px}
.donut{position:relative;width:150px;height:150px;border-radius:50%;margin:8px auto}
.donut i{position:absolute;inset:26px;background:var(--card);border-radius:50%;display:grid;place-items:center;font:700 1.3rem inherit;font-style:normal}
.legend{display:flex;gap:12px;justify-content:center;flex-wrap:wrap;font-size:.8rem;margin-top:8px}
.days{display:flex;gap:10px;height:150px;align-items:stretch;margin-top:8px}
.day{flex:1;display:flex;flex-direction:column;justify-content:flex-end;text-align:center;font-size:.72rem;color:var(--mute)}
.day span{display:block;border-radius:4px 4px 0 0}
.mx{display:grid;grid-template-columns:auto auto auto;gap:6px;width:max-content;margin-top:12px;text-align:center}
.mx div{padding:10px 16px;border-radius:8px;background:var(--bg);min-width:90px}
.err{color:var(--bad)}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
</style></head><body>
<header><div class="brand">Review<b>Check</b></div><nav>
<button class="on" data-t="chk">Check one</button><button data-t="bulk">Bulk upload</button>
<button data-t="acc">Accuracy test</button><button data-t="dash">Dashboard</button></nav></header>
<main>

<section id="chk">
<h1>Is this review real?</h1>
<p class="mute">Paste a review. The AI looks for the habits of paid, bot-written and templated reviews, and adds reviewer-history checks when you provide them.</p>
<div class="card">
<label for="review">Review text</label><textarea id="review" placeholder="Paste the review here"></textarea>
<div class="fields">
<div><label for="rating">Star rating</label><select id="rating"><option value="">Not given</option><option>5</option><option>4</option><option>3</option><option>2</option><option>1</option></select></div>
<div><label for="rr">Reviewer's total reviews</label><input type="number" id="rr" min="0" placeholder="e.g. 1"></div>
<div><label for="age">Account age (days)</label><input type="number" id="age" min="0" placeholder="e.g. 3"></div></div>
<div class="actions"><button class="btn" id="go">Check review</button>
<span class="small mute">Examples:</span><button class="btn ghost" data-s="0">Looks fake</button><button class="btn ghost" data-s="1">Looks genuine</button></div>
</div><div id="out" aria-live="polite"></div>
</section>

<section id="bulk" hidden>
<h1>Bulk upload</h1>
<p class="mute">Check a whole CSV at once. Columns: <b>review</b> (required), rating, reviewer_reviews, account_age_days. Near-duplicate reviews inside the file are flagged. Max 50 rows per run (free API limits).</p>
<div class="card"><label class="drop"><input type="file" id="bf" accept=".csv">Click to choose a CSV file</label>
<div class="prog" id="bp" hidden><i></i></div></div>
<div id="bout"></div>
</section>

<section id="acc" hidden>
<h1>Accuracy test</h1>
<p class="mute">Measure how well the detector works on reviews with known answers. Upload a CSV with columns <b>review</b> and <b>label</b> (fake or genuine), or run the built-in set. A review counts as predicted fake at 50% or higher.</p>
<div class="card"><h2>1. Train your own model</h2><p class="small mute">Upload a labeled CSV with a review (or text) column and a label column: fake/genuine, or CG/OR as in the public "Fake Reviews Dataset". It trains TF-IDF + logistic regression, tests it on 20% of the data it never saw, and saves it as review_model.pkl. Needs scikit-learn.</p>
<div class="actions"><label class="btn" style="cursor:pointer">Choose CSV and train<input type="file" id="tf" accept=".csv" hidden></label><span class="small mute" id="tstat"></span></div><div id="tout"></div></div>
<div class="card"><h2>2. Compare on test reviews</h2><div class="actions" style="margin:12px 0 0"><button class="btn" id="sample">Run built-in test (8 reviews)</button>
<label class="btn ghost" style="margin:0;cursor:pointer">Upload labeled CSV<input type="file" id="af" accept=".csv" hidden></label></div>
<div class="prog" id="ap" hidden><i></i></div></div>
<div id="aout"></div>
</section>

<section id="dash" hidden>
<h1>Dashboard</h1><p class="mute">Everything you have checked so far.</p>
<div id="dashbody"></div>
</section>
</main>
<script>
const $=s=>document.querySelector(s),esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const COL={genuine:'var(--ok)',suspicious:'var(--warn)',likely_fake:'var(--bad)',error:'var(--mute)'},NAME={genuine:'Looks genuine',suspicious:'Suspicious',likely_fake:'Likely fake',error:'Error'};
const pill=v=>`<span class="pill" style="--c:${COL[v]}">${NAME[v]||v}</span>`;
const SAMPLES=[
"Amazing product!!! Best product ever, highly recommended to everyone. Perfect quality, perfect price, fast shipping. Five stars, buy now, you will not regret it. Great seller, A+++",
"Bought this for my small kitchen in March. The lid fits fine but the handle gets hot after ~10 min on the stove, so I use a cloth. Cleaning is easy, though the non-stick has a tiny scratch after 2 months. Decent for the price, wouldn't buy again at full price."];
const TEST=[["Best product ever!!! Perfect, amazing, five stars. Everyone must buy this now!!!","fake"],
["Great quality and fast delivery. Highly recommended seller. Will buy again. A++++","fake"],
["I received this product for free in exchange for my review and it is absolutely the best thing I have ever used.","fake"],
["Wow wow wow! Life changing product. Changed my life completely. Buy it today, you won't regret it. 5 stars.","fake"],
["Battery lasts about a day and a half with normal use. Camera is mediocre in low light, but the screen is great for the price.","genuine"],
["Arrived two days late and the box was dented, but the blender works fine. A bit loud for early mornings.","genuine"],
["Used it for a month on my commute. The strap frayed near the buckle, but support replaced it quickly.","genuine"],
["Okay for the price. Sizing runs small, I had to go up one size, and the color is duller than the photos.","genuine"]];

document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('on',x===b));
 document.querySelectorAll('section').forEach(s=>s.hidden=s.id!==b.dataset.t);if(b.dataset.t==='dash')loadStats()});
document.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>$('#review').value=SAMPLES[b.dataset.s]);

async function api(body){const r=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const d=await r.json();if(!r.ok)throw new Error(d.error||'Request failed');return d}
const gauge=(p,c)=>`<svg class="gauge" viewBox="0 0 200 115"><path class="trk" d="M10 100A90 90 0 0 1 190 100" pathLength="100"/><path class="val" stroke="${c}" d="M10 100A90 90 0 0 1 190 100" pathLength="100" stroke-dasharray="${Math.max(p,1)} 100"/><text class="gp" x="100" y="88" text-anchor="middle">${p}%</text><text class="gl" x="100" y="108" text-anchor="middle">fake probability</text></svg>`;
const list=a=>a&&a.length?'<ul>'+a.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':'<p class="small mute">None found.</p>';

$('#go').onclick=async()=>{const go=$('#go');$('#out').innerHTML='';go.disabled=true;go.textContent='Checking…';
 try{const d=await api({review:$('#review').value,rating:$('#rating').value,reviewer_reviews:$('#rr').value,account_age_days:$('#age').value});
 $('#out').innerHTML=`<div class="card res"><div>${gauge(d.fake_probability,COL[d.verdict])}</div><div><p class="verdict" style="color:${COL[d.verdict]}">${NAME[d.verdict]}</p>
 <p class="small mute">Confidence: ${esc(d.confidence)}${d.ml_probability!=null?' · Your trained model: '+d.ml_probability+'% fake':''}</p><p>${esc(d.explanation)}</p><h3>Red flags</h3>${list(d.red_flags)}<h3>Signs it's genuine</h3>${list(d.genuine_signals)}
 <p class="small mute" style="margin-top:14px">An AI estimate, not proof. Use it with reviewer history and purchase verification.</p></div></div>`}
 catch(e){$('#out').innerHTML='<p class="err">'+esc(e.message)+'</p>'}
 go.disabled=false;go.textContent='Check review'};

function parseCSV(t){const rows=[];let r=[],f='',q=false;
 for(let i=0;i<t.length;i++){const c=t[i];
  if(q){if(c=='"'){if(t[i+1]=='"'){f+='"';i++}else q=false}else f+=c}
  else if(c=='"')q=true;else if(c==','){r.push(f);f=''}
  else if(c=='\n'||c=='\r'){if(c=='\r'&&t[i+1]=='\n')i++;r.push(f);f='';rows.push(r);r=[]}else f+=c}
 if(f||r.length){r.push(f);rows.push(r)}
 const h=rows.shift().map(x=>x.trim().toLowerCase());
 return rows.filter(x=>x.some(v=>v.trim())).map(x=>Object.fromEntries(h.map((k,i)=>[k,(x[i]||'').trim()])))}
async function readRows(file){const rows=parseCSV(await file.text());if(!rows.length||!('review' in rows[0]||'text' in rows[0]))throw new Error('CSV needs a "review" column.');return rows.slice(0,50)}

async function runBatch(rows,prog,onRow){const batch='b'+Date.now(),out=[];prog.hidden=false;
 for(let i=0;i<rows.length;i++){prog.firstChild.style.width=(i/rows.length*100)+'%';const r=rows[i];let d;
  try{d=await api({review:r.review||r.text||'',rating:r.rating,reviewer_reviews:r.reviewer_reviews,account_age_days:r.account_age_days,batch})}
  catch(e){d={verdict:'error',fake_probability:0,red_flags:[e.message]}}
  out.push({...r,review:r.review||r.text||'',...d});onRow(out);await new Promise(s=>setTimeout(s,400))}
 prog.firstChild.style.width='100%';return out}
const tile=(n,l,c)=>`<div class="tile"><b style="color:${c||'inherit'}">${n}</b><span class="small mute">${l}</span></div>`;

$('#bf').onchange=async e=>{const f=e.target.files[0];if(!f)return;$('#bout').innerHTML='';
 try{const rows=await readRows(f);
  const show=out=>{const c=v=>out.filter(x=>x.verdict===v).length;
   $('#bout').innerHTML=`<div class="tiles">${tile(out.length+'/'+rows.length,'reviews checked')}${tile(c('genuine'),'genuine','var(--ok)')}${tile(c('suspicious'),'suspicious','var(--warn)')}${tile(c('likely_fake'),'likely fake','var(--bad)')}</div>
   <div class="card"><div class="actions" style="margin:0 0 10px"><button class="btn ghost" id="dl">Download results (CSV)</button></div><div class="tw"><table><tr><th>Review</th><th>Verdict</th><th>Fake %</th><th>Main flag</th></tr>
   ${out.map(x=>`<tr><td>${esc(x.review.slice(0,110))}</td><td>${pill(x.verdict)}</td><td>${x.fake_probability}</td><td>${esc((x.red_flags||[])[0]||'')}</td></tr>`).join('')}</table></div></div>`;
   $('#dl').onclick=()=>{const q=s=>'"'+String(s??'').replace(/"/g,'""')+'"';
    const csv='review,verdict,fake_probability,red_flags\n'+out.map(x=>[x.review,x.verdict,x.fake_probability,(x.red_flags||[]).join('; ')].map(q).join(',')).join('\n');
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='review-results.csv';a.click()}};
  await runBatch(rows,$('#bp'),show)}catch(err){$('#bout').innerHTML='<p class="err">'+esc(err.message)+'</p>'}};

async function runAcc(rows){$('#aout').innerHTML='';const out=await runBatch(rows,$('#ap'),()=>{});
 const fk=x=>/^(fake|1|true|yes)/i.test(x.label||''),pf=x=>x.verdict!=='error'&&x.fake_probability>=50,ok=out.filter(x=>x.verdict!=='error');
 const TP=ok.filter(x=>fk(x)&&pf(x)).length,FN=ok.filter(x=>fk(x)&&!pf(x)).length,FP=ok.filter(x=>!fk(x)&&pf(x)).length,TN=ok.filter(x=>!fk(x)&&!pf(x)).length;
 const pc=(a,b)=>b?Math.round(a/b*100)+'%':'n/a',pr=TP/(TP+FP||1),rc=TP/(TP+FN||1),f1=pr+rc?Math.round(2*pr*rc/(pr+rc)*100)+'%':'n/a';
 const bad=ok.filter(x=>fk(x)!==pf(x));
 const mk=ok.filter(x=>x.ml_probability!=null);let mlrow='';
 if(mk.length){const a=mk.filter(x=>fk(x)&&x.ml_probability>=50).length,b=mk.filter(x=>fk(x)&&x.ml_probability<50).length,c=mk.filter(x=>!fk(x)&&x.ml_probability>=50).length,e=mk.filter(x=>!fk(x)&&x.ml_probability<50).length,p2=a/(a+c||1),r2=a/(a+b||1);
  mlrow=`<tr><td>Your trained model</td><td>${pc(a+e,mk.length)}</td><td>${pc(a,a+c)}</td><td>${pc(a,a+b)}</td><td>${p2+r2?Math.round(2*p2*r2/(p2+r2)*100)+'%':'n/a'}</td></tr>`}
 $('#aout').innerHTML=`<div class="card"><div class="tw"><table><tr><th>Method</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr><tr><td>AI language model</td><td>${pc(TP+TN,ok.length)}</td><td>${pc(TP,TP+FP)}</td><td>${pc(TP,TP+FN)}</td><td>${f1}</td></tr>${mlrow}</table></div><p class="small mute">Test with reviews your model was not trained on, or its numbers will look too good.</p></div>
 <div class="card"><h2>Confusion matrix</h2><p class="small mute">Rows are the true label, columns are the prediction.</p><div class="mx"><div></div><div class="small mute">Predicted fake</div><div class="small mute">Predicted genuine</div>
 <div class="small mute">Actually fake</div><div><b>${TP}</b></div><div><b>${FN}</b></div><div class="small mute">Actually genuine</div><div><b>${FP}</b></div><div><b>${TN}</b></div></div>
 <h3>Mistakes (${bad.length})</h3>${bad.length?'<div class="tw"><table>'+bad.map(x=>`<tr><td>${esc(x.review.slice(0,120))}</td><td>${esc(x.label)}</td><td>${x.fake_probability}%</td></tr>`).join('')+'</table></div>':'<p class="small mute">None.</p>'}</div>`}
$('#sample').onclick=()=>runAcc(TEST.map(([review,label])=>({review,label})));
$('#af').onchange=async e=>{const f=e.target.files[0];if(!f)return;try{const rows=await readRows(f);if(!('label' in rows[0]))throw new Error('CSV needs a "label" column.');await runAcc(rows)}catch(err){$('#aout').innerHTML='<p class="err">'+esc(err.message)+'</p>'}};

const mrow=m=>`<div class="tiles">${tile(m.accuracy+'%','test accuracy','var(--pri)')}${tile(m.precision+'%','precision')}${tile(m.recall+'%','recall')}${tile(m.f1+'%','F1 score')}</div><p class="small mute">Trained on ${m.n-m.test} reviews, tested on ${m.test} unseen ones (true fake ${m.tp}, false alarms ${m.fp}, missed fakes ${m.fn}, true genuine ${m.tn}).</p>`;
fetch('/api/ml').then(r=>r.json()).then(m=>{if(m.n)$('#tout').innerHTML=mrow(m)});
$('#tf').onchange=async e=>{const f=e.target.files[0];if(!f)return;$('#tstat').textContent='Training…';const fd=new FormData();fd.append('file',f);
 const r=await fetch('/api/train',{method:'POST',body:fd}),d=await r.json();$('#tstat').textContent='';
 $('#tout').innerHTML=r.ok?mrow(d):'<p class="err">'+esc(d.error)+'</p>'};

async function loadStats(){const s=await(await fetch('/api/stats')).json(),v=s.verdicts,t=s.total;
 if(!t){$('#dashbody').innerHTML='<div class="card"><p class="mute" style="margin:0">No checks yet. Run a check and it will appear here.</p></div>';return}
 const g=(v.genuine||0)/t*100,w=g+(v.suspicious||0)/t*100,flagged=Math.round((t-(v.genuine||0))/t*100),mx=Math.max(...s.days.map(d=>d[1]+d[2]));
 $('#dashbody').innerHTML=`<div class="tiles">${tile(t,'total checks')}${tile(s.avg+'%','average fake probability')}${tile(flagged+'%','flagged as suspicious or fake','var(--bad)')}</div>
 <div class="dashgrid"><div class="card" style="margin:0"><h2>Verdicts</h2><div class="donut" style="background:conic-gradient(var(--ok) 0 ${g}%,var(--warn) ${g}% ${w}%,var(--bad) ${w}% 100%)"><i>${t}</i></div>
 <div class="legend"><span>● Genuine ${v.genuine||0}</span><span>● Suspicious ${v.suspicious||0}</span><span>● Fake ${v.likely_fake||0}</span></div></div>
 <div class="card" style="margin:0"><h2>Last days</h2><p class="small mute" style="margin:0">Genuine (green) and flagged (pink) checks</p><div class="days">${s.days.map(d=>`<div class="day"><span style="height:${d[2]/mx*100}%;background:var(--bad)"></span><span style="height:${d[1]/mx*100}%;background:var(--ok)"></span>${esc(d[0])}</div>`).join('')}</div></div></div>
 <div class="card"><div class="actions" style="margin:0 0 8px;justify-content:space-between"><h2>Recent checks</h2><button class="btn ghost" id="clr">Clear history</button></div><div class="tw"><table>
 ${s.recent.map(r=>`<tr><td>${esc(r.review)}</td><td>${pill(r.verdict)}</td><td>${r.prob}%</td></tr>`).join('')}</table></div></div>`;
 $('#clr').onclick=async()=>{if(confirm('Delete all saved checks?')){await fetch('/api/history',{method:'DELETE'});loadStats()}}}
</script></body></html>"""


@app.get("/")
def home():
    return PAGE


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1", port=int(os.getenv("PORT", 5000)))
