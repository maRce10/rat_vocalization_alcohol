"""Review page for calls where the models (cross-validation: they never trained on that session) confidently disagree with the manual subtype.
Writes output/label_review/label_review.html and disputed_calls.csv. Local use only."""
import os, glob, io, json, base64, numpy as np, pandas as pd, soundfile as sf
from scipy.signal import stft
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); O = P + "/output/v6_representations/"; W = P + "/output/label_review/"
AUDIO = "/home/m/perch_work/usv_data/c3188/"; SR = 250000
C = pd.read_csv(O + "calls.csv"); L = C.groupby("y").subtype.first().tolist()
pr = np.mean([np.load(f) for n in ("zoom_augment", "zoom_effnet", "effnet", "zoom_noise", "zoom_augment_effnet") for f in glob.glob(O + n + "_s?.npy")], 0)
cur = pd.read_csv(P + "/data/processed/curated_final_data_set_single_unit_and_composed_annotations_and_spectrogram_and_mel_features.csv", usecols=["call_id", "annotation", "start", "end"])
name = lambda d: {os.path.basename(p)[:-5] for p in glob.glob(P + "/output/" + d + "/*/*.jpeg")}
r1, r2 = name("spectros revisados JC"), name("manually_fixed_labeled_spectros_2nd_batch"); a = cur.annotation.str.replace(".jpeg", "", regex=False)
cur["round"] = np.where(a.isin(r1), "1", np.where(a.isin(r2), "2", "unknown")); C["round"] = C.call_id.map(cur.groupby("call_id")["round"].agg(lambda s: "/".join(sorted(set(s)))))
C["model_subtype"] = np.array(L)[pr.argmax(1)]; C["model_probability"] = pr.max(1).round(3); C["label_probability"] = pr[np.arange(len(C)), C.y].round(3)
X = C[(C.model_subtype != C.subtype) & (C.model_probability > 0.8)].sort_values("model_probability", ascending=False).reset_index(drop=True)
X.insert(0, "id", np.arange(1, len(X) + 1)); X = X.rename(columns={"subtype": "manual_subtype"})[["id", "call_id", "file", "start", "end", "session", "round", "manual_subtype", "model_subtype", "model_probability", "label_probability"]]
X.to_csv(W + "disputed_calls.csv", index=False)
fig, ax = plt.subplots(figsize=(5.2, 2.5), dpi=100); items = []
for _, r in X.iterrows():
    info = sf.info(AUDIO + r.file); sr = info.samplerate; mid = (r.start + r.end) / 2; win = max(0.12, r.end - r.start + 0.06); t0 = max(mid - win / 2, 0); t1 = min(mid + win / 2, info.duration)
    x = sf.read(AUDIO + r.file, start=int(t0 * sr), stop=int(t1 * sr), dtype="float32", always_2d=True)[0][:, 0]
    f, t, S = stft(x, sr, nperseg=512, noverlap=512 - 64); d = 20 * np.log10(np.abs(S) + 1e-10); d -= np.median(d, 1, keepdims=True); q = (f >= 15000) & (f <= 120000)
    ax.clear(); ax.imshow(np.clip(d[q], 0, 40), origin="lower", aspect="auto", cmap="gray_r", extent=[0, (t1 - t0) * 1000, 15, 120])
    for v in (r.start, r.end): ax.axvline((v - t0) * 1000, color="#2a78d6", lw=1, ls="--")
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Frequency (kHz)"); fig.tight_layout(); b = io.BytesIO(); fig.savefig(b, format="webp", pil_kwargs=dict(quality=70))
    items.append(dict(id=int(r.id), call_id=int(r.call_id), file=r.file, start=round(r.start, 4), end=round(r.end, 4), round=r["round"], manual=r.manual_subtype, model=r.model_subtype, p=float(r.model_probability), img=base64.b64encode(b.getvalue()).decode()))
html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Disputed calls</title><style>
body{font:15px/1.45 system-ui;margin:0;background:#f6f6f4;color:#222}header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 18px;z-index:2}h1{font-size:18px;margin:0 0 4px}header p{margin:2px 0;max-width:95ch}
#g{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:14px;padding:16px}.c{background:#fff;border:1px solid #ddd;border-radius:6px;padding:10px}.c.done{background:#eef4ea}.c img{width:100%;display:block}.m{font-size:12px;color:#555;overflow-wrap:anywhere}
button,select{font:inherit;padding:5px 10px;margin:4px 4px 0 0;border:1px solid #999;border-radius:5px;background:#fff;cursor:pointer}button.on{background:#2a5f9e;color:#fff;border-color:#2a5f9e}</style>
<header><h1>Calls where the models disagree with the manual subtype</h1><p>Choose the subtype you see in each call (between the dashed lines). The order of the two options is alphabetical and says nothing about which one is the manual label. Answers are kept in this browser; download the table when you finish.</p>
<button id="dl">Download my answers</button><label><input type="checkbox" id="rev"> show which one is the manual label</label> &nbsp; <select id="f"></select> <span id="n"></span></header><div id="g"></div><script>
const D=__DATA__,K="label_review_v1";let A={};try{A=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}const $=s=>document.querySelector(s),pair=d=>[d.manual,d.model].sort().join(" / "),cnt={};D.forEach(d=>cnt[pair(d)]=(cnt[pair(d)]||0)+1);
$("#f").innerHTML=`<option value="">all pairs (${D.length})</option>`+Object.entries(cnt).sort((a,b)=>b[1]-a[1]).map(([k,v])=>`<option value="${k}">${k} (${v})</option>`).join("");
function count(){$("#n").textContent=Object.keys(A).length+" of "+D.length+" answered"}
function draw(){const r=$("#rev").checked,f=$("#f").value;$("#g").innerHTML="";D.filter(d=>!f||pair(d)==f).forEach(d=>{const c=document.createElement("div");c.className="c"+(A[d.id]?" done":"");
c.innerHTML=`<img alt="Spectrogram of call ${d.id}" src="data:image/webp;base64,${d.img}"><div class="m">#${d.id} · ${d.file} · ${d.start}–${d.end} s${r?` · round ${d.round} · manual: <b>${d.manual}</b> · models: <b>${d.model}</b> (${d.p})`:""}</div>`;
[...[d.manual,d.model].sort(),"another subtype","unclear"].forEach(o=>{const b=document.createElement("button");b.textContent=o;if(A[d.id]==o)b.className="on";b.onclick=()=>{if(A[d.id]==o)delete A[d.id];else A[d.id]=o;try{localStorage.setItem(K,JSON.stringify(A))}catch(e){}c.querySelectorAll("button").forEach(q=>q.className=A[d.id]==q.textContent?"on":"");c.className="c"+(A[d.id]?" done":"");count()};c.append(b)});$("#g").append(c)});count()}
$("#rev").onchange=$("#f").onchange=draw;$("#dl").onclick=()=>{const h=["id","call_id","file","start","end","round","manual","model","p"],q=[h.concat("answer").join(",")].concat(D.map(d=>h.map(k=>d[k]).concat(A[d.id]||"").join(",")));const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([q.join("\\n")],{type:"text/csv"}));a.download="label_review_answers.csv";a.click()};draw()</script></html>"""
open(W + "label_review.html", "w").write(html.replace("__DATA__", json.dumps(items)))
print(len(X), X["round"].value_counts().to_dict()); print(X.groupby(["manual_subtype", "model_subtype"]).size().sort_values(ascending=False).head(12).to_string())
