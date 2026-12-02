"""Local web interface for the Magahi BIM question-answering prototype.
usage:  python -m src.web [--bim data/sample_bim.json] [--emb outputs/emb.pkl] [--port 8000]
Uses only the Python standard library (no Flask/Streamlit needed)."""
import argparse, json, os, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .assistant import Assistant

EX_BIM = [
    "ई मकान में केतना माला हइ?",
    "पहिला माला में केतना खिड़की हइ?",
    "रसोईघर के क्षेत्रफल केतना हइ?",
    "सबसे बड़ा कमरा कउन हइ?",
    "रसोईघर कउन माला में हइ?",
    "बैठक में केतना खिड़की हइ?",
    "बरामदा में खिड़की हइ?",
    "कउन कमरा में खिड़की नञ् हइ?",
    "10 वर्ग मीटर से बड़ा कमरा केतना हइ?",
    "कमरा के औसत क्षेत्रफल केतना हइ?",
    "छत काहे के बनल हइ?",
]
EX_LIT = [
    'इसमें शब्द "आउ" का हिंदी अर्थ क्या है?',
    'हिंदी शब्द "और" के लिए मगही में कौन-सा शब्द आता है?',
    "खाली जगह भरिए: ऊ _____ कि एकरो पेट फट गेल हे।",
    "वाक्य पूरा कीजिए: बिसेसरा के रगेद ...",
    'इस मगही वाक्य के ठीक बाद पाठ में कौन-सा वाक्य आता है? "चिकनी बजार से पाव भर मसका ले आल हल।"',
    "मगही कौन-से क्षेत्र की भाषा है?",
    "राजा के बेटा के बारे में बतावऽ",
    "रानी आउ वजीर के कहानी",
]
WORDS = ["केतना", "कउन", "कहाँ", "सबसे", "बड़ा", "छोटा", "कुल", "सब", "में", "के", "हइ", "आउ",
         "भूतल", "पहिला माला", "दोसर माला", "दरवाजा", "खिड़की", "देवाल", "कमरा", "माला", "छत",
         "बैठक", "रसोईघर", "स्नानघर", "बरामदा", "सुतेवला कमरा", "क्षेत्रफल", "लंबाई", "चौड़ाई", "ऊँचाई", "मोटाई", "औसत", "बेसी", "कम", "से", "नञ्"]

PAGE = r"""<!doctype html>
<html lang="mag"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>मगही BIM सवाल-जवाब</title>
<style>
:root{--bg:#f7f6f2;--card:#fff;--ink:#1f1d1a;--mut:#6b675f;--line:#e2dfd6;--acc:#b4531a;--accbg:#fbeee3;--ok:#e9f2ea}
@media (prefers-color-scheme:dark){:root{--bg:#171614;--card:#201f1c;--ink:#efece4;--mut:#a39e92;--line:#34312b;--acc:#e58a4d;--accbg:#2c2118;--ok:#1f2a21}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Nirmala UI","Noto Sans Devanagari","Mangal",system-ui,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:1.35rem;margin:6px 0 2px}.sub{color:var(--mut);margin:0 0 16px;font-size:.92rem}
.tabs{display:flex;gap:6px;margin-bottom:14px}
.tab{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:7px 16px;border-radius:999px;cursor:pointer;font:inherit}
.tab.on{background:var(--acc);border-color:var(--acc);color:#fff}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px}
.row{display:flex;gap:8px}
input[type=text]{flex:1;font:inherit;padding:11px 14px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--ink);min-width:0}
input[type=text]:focus{outline:2px solid var(--acc);border-color:transparent}
button.go{font:inherit;padding:0 20px;border:0;border-radius:10px;background:var(--acc);color:#fff;cursor:pointer}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{font:inherit;font-size:.86rem;border:1px solid var(--line);background:var(--card);color:var(--ink);padding:4px 11px;border-radius:999px;cursor:pointer}
.chip:hover{border-color:var(--acc)}.chip.w{background:var(--accbg)}
.lab{font-size:.78rem;color:var(--mut);margin:14px 0 2px;text-transform:uppercase;letter-spacing:.04em}
#log{margin-top:16px;display:flex;flex-direction:column;gap:12px}
.q{align-self:flex-end;background:var(--accbg);padding:9px 14px;border-radius:14px 14px 4px 14px;max-width:85%}
.a{align-self:flex-start;background:var(--card);border:1px solid var(--line);padding:10px 14px;border-radius:14px 14px 14px 4px;max-width:92%}
.a.bad{background:#fff3f0;border-color:#f0c9c0}@media (prefers-color-scheme:dark){.a.bad{background:#2d1d19;border-color:#5a342b}}
.meta{font-size:.78rem;color:var(--mut);margin-top:6px;font-family:ui-monospace,Consolas,monospace;word-break:break-word}
table{border-collapse:collapse;width:100%;font-size:.88rem}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left}
th{color:var(--mut);font-weight:600;position:sticky;top:0;background:var(--card)}
.scroll{max-height:60vh;overflow:auto}.stat{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:10px}
.stat div{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:6px 12px;font-size:.88rem}
.hide{display:none}.modes{display:flex;gap:16px;flex-wrap:wrap;margin-top:10px;font-size:.92rem}.a{white-space:pre-wrap}
.pas{margin-top:8px;padding:8px 10px;border-left:3px solid var(--acc);background:var(--bg);border-radius:6px;font-size:.93rem}.tag{display:inline-block;font-size:.72rem;background:var(--accbg);color:var(--acc);padding:1px 8px;border-radius:999px;margin-bottom:3px}.pm{font-size:.76rem;color:var(--mut)}.tog{font-size:.85rem;color:var(--mut);margin-top:8px}
</style></head><body><div class="wrap">
<h1>मगही सवाल-जवाब</h1>
<p class="sub">Magahi question answering: building model (BIM) + Magahi literature &mdash; prototype</p>
<div class="tabs"><button class="tab on" data-t="ask">सवाल पूछऽ</button><button class="tab" data-t="data">मकान के डाटा</button></div>

<div id="ask">
 <div class="card">
  <div class="row"><input id="q" type="text" placeholder="अपन सवाल मगही में लिखऽ…" autocomplete="off" autofocus>
  <button class="go" id="go">पूछऽ</button></div>
  <div class="modes"><label><input type="radio" name="mode" value="auto" checked> अपने आप</label>
   <label><input type="radio" name="mode" value="bim"> मकान (BIM)</label>
   <label><input type="radio" name="mode" value="lit"> साहित्य / भाषा</label></div>
  <div class="lab">मकान के सवाल (क्लिक करऽ)</div><div class="chips" id="exb"></div>
  <div class="lab">साहित्य / भाषा के सवाल</div><div class="chips" id="exl"></div>
  <div class="lab">शब्द (क्लिक करके सवाल बनावऽ)</div><div class="chips" id="wd"></div>
  <div class="tog"><label><input type="checkbox" id="dbg"> parsing detail देखाव</label> &nbsp;·&nbsp; <a href="#" id="clr" style="color:var(--mut)">साफ करऽ</a></div>
 </div>
 <div id="log"></div>
</div>

<div id="data" class="hide"><div class="card"><div class="stat" id="stat"></div><div class="scroll"><table id="tbl"></table></div></div></div>
</div>
<script>
const $=s=>document.querySelector(s), log=$('#log'), inp=$('#q');
function bubble(cls,text,meta,passages){const d=document.createElement('div');d.className=cls;d.textContent=text;
 (passages||[]).forEach(p=>{const b=document.createElement('div');b.className='pas';
  const t=document.createElement('span');t.className='tag';t.textContent=p.label;b.appendChild(t);
  b.appendChild(document.createElement('br'));b.appendChild(document.createTextNode(p.text));
  const m=document.createElement('div');m.className='pm';m.textContent='मिलल शब्द: '+p.matched.join(', ')+'  ·  score '+p.score;b.appendChild(m);d.appendChild(b)});
 if(meta){const m=document.createElement('div');m.className='meta';m.textContent=meta;d.appendChild(m)}
 log.appendChild(d);d.scrollIntoView({block:'end',behavior:'smooth'});return d}
async function ask(q){q=q.trim();if(!q)return;bubble('q',q);inp.value='';
 const mode=document.querySelector('input[name=mode]:checked').value;
 const w=bubble('a','सोचऽ हिअइ …');
 try{const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q,mode})});
  const j=await r.json();w.remove();
  bubble('a'+(j.source==='none'?' bad':''),j.answer,$('#dbg').checked?j.meta:null,j.passages)}
 catch(e){w.remove();bubble('a bad','सर्वर से जुड़ नञ् सकलिअइ: '+e)}}
$('#go').onclick=()=>ask(inp.value);inp.addEventListener('keydown',e=>{if(e.key==='Enter')ask(inp.value)});
$('#clr').onclick=e=>{e.preventDefault();log.innerHTML=''};
function chips(id,list,cls,fn){const box=$(id);list.forEach(t=>{const b=document.createElement('button');b.className='chip '+cls;b.textContent=t;b.onclick=()=>fn(t);box.appendChild(b)})}
fetch('/api/meta').then(r=>r.json()).then(m=>{chips('#exb',m.bim,'',t=>ask(t));chips('#exl',m.lit,'',t=>ask(t));
 chips('#wd',m.words,'w',t=>{inp.value=(inp.value?inp.value.replace(/\s*$/,' '):'')+t+' ';inp.focus()})});
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{document.querySelectorAll('.tab').forEach(x=>x.classList.remove('on'));b.classList.add('on');
 $('#ask').classList.toggle('hide',b.dataset.t!=='ask');$('#data').classList.toggle('hide',b.dataset.t!=='data')});
fetch('/api/model').then(r=>r.json()).then(m=>{
 const st=$('#stat');[['प्रोजेक्ट',m.project],['माला',m.storeys.length],['कुल element',m.elements.length]].forEach(([a,b])=>{const d=document.createElement('div');d.textContent=a+': '+b;st.appendChild(d)});
 const t=$('#tbl');const H=['ID','Class','नाम','माला','प्रकार','लंबाई','चौड़ाई','ऊँचाई','मोटाई','क्षेत्रफल','सामग्री'];
 const tr=document.createElement('tr');H.forEach(h=>{const th=document.createElement('th');th.textContent=h;tr.appendChild(th)});t.appendChild(tr);
 const sn={};m.storeys.forEach(s=>sn[s.level]=s.name);
 m.elements.forEach(e=>{const p=e.props,tr=document.createElement('tr');
  [e.id,e.ifc_class,e.name,sn[e.storey],e.kind||e.predefined_type||'',p.Length??'',p.Width??'',p.Height??'',p.Thickness??'',p.Area??'',e.material||''].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.appendChild(td)});t.appendChild(tr)})});
</script></body></html>"""


def make_handler(asst):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html")
            elif self.path == "/api/model":
                self._json(asst.bim.bim.data)
            elif self.path == "/api/meta":
                self._json({"bim": EX_BIM, "lit": EX_LIT, "words": WORDS})
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/ask":
                return self._send(404, "not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                q, mode = body.get("q", "")[:600], body.get("mode", "auto")
                r = asst.ask(q, mode if mode in ("auto", "bim", "lit") else "auto")
                fr = r.get("frame") or {}
                meta = f"source={r['source']} | type={r['type']}"
                if r.get("mode"):
                    meta += f" | {'पाठ से मिलल' if r['mode'] == 'open' else 'अंदाज (भाषा-मॉडल)' if r['mode'] == 'guess' else r['mode']}"
                if fr:
                    meta += f" | class={fr.get('ifc_class') or '-'} | room={fr.get('kind') or fr.get('container') or '-'} | floor={fr.get('storey') if fr.get('storey') is not None else '-'} | prop={fr.get('prop') or '-'}"
                self._json({"answer": r["answer"], "source": r["source"], "type": r["type"],
                            "passages": r["passages"], "meta": meta})
            except Exception as e:  # keep the server alive
                self._json({"answer": f"गड़बड़ी: {e}", "source": "none", "type": "ERROR", "passages": [], "meta": ""}, 500)

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bim", default="data/sample_bim.json")
    ap.add_argument("--emb", default="outputs/emb.pkl")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    asst = Assistant(a.bim, a.emb)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(asst))
    url = f"http://127.0.0.1:{a.port}"
    print(f"Open {url} in your browser.  Press Ctrl+C here to stop.")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
