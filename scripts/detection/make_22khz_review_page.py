"""Builds output/review_22khz/index.html from data.json (written by make_22khz_review.py). Local use only."""
import json, os
O = "/home/m/Dropbox/Projects/rat_vocalization_alcohol/output/review_22khz"; D = json.load(open(f"{O}/data.json"))
html = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>22-kHz calls in bedding set 1</title><style>
body{font:15px/1.45 system-ui;margin:0;background:#f6f6f4;color:#222}header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 18px;z-index:5}
h1{font-size:18px;margin:0 0 4px}header p{margin:3px 0;max-width:110ch}main{padding:8px 18px 60px}section{background:#fff;border:1px solid #ddd;border-radius:6px;margin:16px 0;padding:10px 14px}
section.ok{border-color:#7aa86a}h2{font-size:16px;margin:2px 0 8px}.ov{position:relative;display:inline-block;max-width:100%;cursor:crosshair}.ov img{display:block;max-width:100%}
.box{position:absolute;border:2px solid #e08a00;box-sizing:border-box;pointer-events:none}.box span{position:absolute;top:-15px;left:0;font-size:11px;color:#b06a00;background:#fff;padding:0 2px}
.mk{position:absolute;width:12px;height:12px;margin:-6px 0 0 -6px;border-radius:50%;background:#d0302a;border:2px solid #fff;cursor:pointer}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:12px;margin-top:10px}.c{border:1px solid #ddd;border-radius:6px;padding:8px}.c.done{background:#eef4ea}
.c img{width:100%;display:block}.m{font-size:12px;color:#555}audio{width:100%;height:32px;margin-top:4px}
button{font:inherit;padding:4px 10px;margin:4px 4px 0 0;border:1px solid #999;border-radius:5px;background:#fff;cursor:pointer}button.on{background:#2a5f9e;color:#fff;border-color:#2a5f9e}
.missed{font-size:13px;color:#8a2a26;margin:6px 0}label{font-size:14px}</style>
<header><h1>22-kHz calls in bedding set 1</h1>
<p><b>Candidates</b> (orange boxes, numbered cards): calls proposed by the 22-kHz counter with a low threshold. For each, choose <i>22-kHz call</i>, <i>not a call</i> or <i>unsure</i>. The dashed lines mark the candidate; the sound is slowed down 10 times.</p>
<p><b>Missed calls</b>: each recording's 15-40 kHz band is shown in strips of 60 s (left to right, top to bottom). 22-kHz calls look like horizontal or slightly curved dark lines; movement noise looks like vertical marks. Click on any call without an orange box to mark it (click the red dot again to remove it). Tick <i>overview checked</i> when done with a recording, even if you found nothing.</p>
<p>Answers are kept in this browser. <button id="dl">Download my answers</button> <label><input type="checkbox" id="todo"> show only recordings not yet checked</label> &nbsp; <span id="n"></span></p></header><main id="main"></main><script>
const D=__DATA__,K="review22_v1";let A={cand:{},missed:{},checked:{}};try{Object.assign(A,JSON.parse(localStorage.getItem(K)||"{}"))}catch(e){}
const save=()=>{try{localStorage.setItem(K,JSON.stringify(A))}catch(e){}count()},$=s=>document.querySelector(s);
function count(){const nc=Object.keys(A.cand).length,nr=Object.values(A.checked).filter(x=>x).length,nm=Object.values(A.missed).reduce((s,v)=>s+v.length,0);
$("#n").textContent=`${nc} of ${D.cands.length} candidates answered · ${nr} of ${D.recs.length} recordings checked · ${nm} missed calls marked`}
function draw(){const M=$("#main");M.innerHTML="";D.recs.filter(r=>!$("#todo").checked||!A.checked[r.file]).forEach(r=>{
 const s=document.createElement("section");s.className=A.checked[r.file]?"ok":"";const W=r.strip_px,H=r.strips*r.strip_h;
 s.innerHTML=`<h2>${r.file} <span class="m">(${r.split}, ${r.minutes} min, ${r.n_cand} candidates)</span></h2>`;
 const ov=document.createElement("div");ov.className="ov";ov.innerHTML=`<img loading="lazy" alt="15-40 kHz band of ${r.file} in strips of 60 s" src="img/${r.file.slice(0,-5)}_overview.png">`;
 const pos=t=>{const px=t/r.s_per_px,k=Math.floor(px/W);return[k,px-k*W]};
 D.cands.filter(c=>c.file==r.file).forEach(c=>{const[k,x]=pos(c.start),[k2,x2]=pos(c.end),b=document.createElement("div");b.className="box";
  b.style.cssText=`left:${100*x/W}%;top:${100*k*r.strip_h/H}%;width:${Math.max(100*((k2==k?x2:W)-x)/W,0.4)}%;height:${100*(r.strip_h-6)/H}%`;b.innerHTML=`<span>${c.id}</span>`;ov.appendChild(b)});
 const marks=()=>{ov.querySelectorAll(".mk").forEach(e=>e.remove());(A.missed[r.file]||[]).forEach(t=>{const[k,x]=pos(t),m=document.createElement("div");m.className="mk";m.title=`${t.toFixed(1)} s`;
  m.style.left=`${100*x/W}%`;m.style.top=`${100*(k*r.strip_h+(r.strip_h-6)/2)/H}%`;m.onclick=e=>{e.stopPropagation();A.missed[r.file]=A.missed[r.file].filter(v=>v!=t);save();marks();ml()};ov.appendChild(m)})};
 const ml=()=>{s.querySelector(".missed").textContent=(A.missed[r.file]||[]).length?"Missed calls marked at: "+A.missed[r.file].map(t=>t.toFixed(1)+" s").join(", "):""};
 ov.onclick=e=>{const R=ov.getBoundingClientRect(),x=(e.clientX-R.left)/R.width*W,y=(e.clientY-R.top)/R.height*H,k=Math.floor(y/r.strip_h);if(y-k*r.strip_h>r.strip_h-6)return;
  const t=Math.round((k*W+x)*r.s_per_px*10)/10;(A.missed[r.file]=A.missed[r.file]||[]).push(t);save();marks();ml()};
 s.appendChild(ov);const mm=document.createElement("div");mm.className="missed";s.appendChild(mm);marks();ml();
 const ck=document.createElement("label");ck.innerHTML=`<input type="checkbox" ${A.checked[r.file]?"checked":""}> overview checked`;ck.firstChild.onchange=e=>{A.checked[r.file]=e.target.checked;s.className=e.target.checked?"ok":"";save()};s.appendChild(ck);
 const g=document.createElement("div");g.className="g";D.cands.filter(c=>c.file==r.file).forEach(c=>{const d=document.createElement("div");d.className="c"+(A.cand[c.id]?" done":"");
  d.innerHTML=`<img loading="lazy" alt="Spectrogram of candidate ${c.id}" src="img/c${c.id}.jpg"><div class="m">#${c.id} · ${c.start}–${c.end} s · ${c.dur_ms} ms · score ${c.p_max}</div><audio controls preload="none" src="audio/c${c.id}.wav"></audio><div></div>`;
  ["22-kHz call","not a call","unsure"].forEach(o=>{const b=document.createElement("button");b.textContent=o;if(A.cand[c.id]==o)b.className="on";
   b.onclick=()=>{if(A.cand[c.id]==o)delete A.cand[c.id];else A.cand[c.id]=o;save();d.className="c"+(A.cand[c.id]?" done":"");d.querySelectorAll("button").forEach(x=>x.className=A.cand[c.id]==x.textContent?"on":"")};d.lastChild.appendChild(b)});g.appendChild(d)});
 s.appendChild(g);M.appendChild(s)});count()}
$("#todo").onchange=draw;$("#dl").onclick=()=>{const q=["type,id,file,start,end,answer"];D.cands.forEach(c=>q.push(["candidate",c.id,c.file,c.start,c.end,A.cand[c.id]||""].join(",")));
 Object.entries(A.missed).forEach(([f,v])=>v.forEach(t=>q.push(["missed","",f,t,"",""].join(","))));D.recs.forEach(r=>q.push(["overview","",r.file,"","",A.checked[r.file]?"checked":""].join(",")));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([q.join("\n")+"\n"],{type:"text/csv"}));a.download="review_22khz_answers.csv";a.click()};draw();
</script></html>"""
open(f"{O}/index.html", "w").write(html.replace("__DATA__", json.dumps(D)))
print("written", f"{O}/index.html")
