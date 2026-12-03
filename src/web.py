from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .corpus import connect
from .qa import answer
from .retrieval import DenseIndex, search


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>西浦文章问答</title><style>
:root{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#202a33;background:#f5f7f6}
*{box-sizing:border-box}body{margin:0}header{background:#fff;border-bottom:1px solid #d9e1df;padding:18px max(24px,calc((100vw - 1120px)/2))}
h1{font-size:21px;margin:0;font-weight:650}main{max-width:1120px;margin:0 auto;padding:24px;display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:28px}
form{display:grid;gap:12px}label{font-size:13px;font-weight:600;color:#45545b}textarea{font:inherit;resize:vertical;width:100%;min-height:80px;padding:12px;border:1px solid #b8c7c4;border-radius:4px;background:#fff;color:inherit}
.row{display:flex;gap:12px;align-items:end;flex-wrap:wrap}.field{display:grid;gap:5px}select{font:inherit;border:1px solid #b8c7c4;border-radius:4px;background:#fff;padding:8px;min-height:38px}
.modes{display:flex;border:1px solid #aebebc;border-radius:4px;overflow:hidden}.modes input{position:absolute;opacity:0}.modes label{padding:9px 13px;cursor:pointer;border-right:1px solid #aebebc;background:white;white-space:nowrap}.modes label:last-child{border:0}.modes input:checked+label{background:#174f4b;color:white}
button{font:inherit;border:1px solid #174f4b;background:#174f4b;color:#fff;border-radius:4px;padding:8px 16px;min-height:38px;cursor:pointer}button.secondary{background:#fff;color:#174f4b}button:disabled{opacity:.55;cursor:default}
h2{font-size:17px;margin:28px 0 12px}.status{font-size:13px;color:#52616a;min-height:20px}.answer{background:#fff;border-left:3px solid #1b7770;padding:15px;white-space:pre-wrap;line-height:1.7}.answer:empty{display:none}
.evidence{padding:13px 0;border-top:1px solid #d9e1df}.evidence h3{font-size:15px;line-height:1.4;margin:0 0 4px}.evidence small{color:#64747a}.evidence p{line-height:1.55;margin:9px 0;white-space:pre-wrap;max-height:150px;overflow:auto}.evidence a{color:#086d66;overflow-wrap:anywhere}
aside{border-left:1px solid #d9e1df;padding-left:24px}aside h2{margin-top:0}.sources{list-style:none;margin:0;padding:0}.sources li{padding:10px 0;border-bottom:1px solid #d9e1df;font-size:14px;line-height:1.4}.sources a{color:#086d66;overflow-wrap:anywhere}
@media(max-width:760px){main{display:block;padding:18px}aside{border-left:0;border-top:1px solid #d9e1df;padding:18px 0 0;margin-top:24px}.row{align-items:stretch}.field{width:100%}.modes label{flex:1;text-align:center;padding-inline:8px}}
</style></head><body><header><h1>西浦文章问答</h1></header><main><section><form id="form"><label for="query">问题</label><textarea id="query" required placeholder="输入关于西浦公众号文章的问题"></textarea><div class="row"><div class="field"><label>检索方式</label><div class="modes"><input id="lexical" type="radio" name="mode" value="lexical"><label for="lexical">关键词</label><input id="dense" type="radio" name="mode" value="dense"><label for="dense">向量</label><input id="hybrid" type="radio" name="mode" value="hybrid" checked><label for="hybrid">混合</label></div></div><div class="field"><label for="action">操作</label><select id="action"><option value="ask">生成答案</option><option value="search">查看检索结果</option></select></div><div class="field"><label for="agent">问答模式</label><select id="agent"><option value="agent">Agent</option><option value="fixed">固定检索</option></select></div><button id="submit" type="submit">运行</button></div></form><p class="status" id="status" role="status"></p><div class="answer" id="answer"></div><h2>证据段落</h2><div id="evidence"></div></section><aside><h2>引用来源</h2><ol class="sources" id="sources"></ol></aside></main><script>
const $=id=>document.getElementById(id);const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const safeUrl=s=>String(s).startsWith('https://')||String(s).startsWith('http://')?esc(s):'#';
$('form').addEventListener('submit',async e=>{e.preventDefault();const b=$('submit');b.disabled=true;$('status').textContent='正在检索…';$('answer').textContent='';$('evidence').replaceChildren();$('sources').replaceChildren();
try{const action=$('action').value,mode=document.querySelector('input[name=mode]:checked').value;const res=await fetch('/api/'+action,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({question:$('query').value,mode,agent:$('agent').value==='agent'})});const data=await res.json();if(!res.ok)throw Error(data.error||'请求失败');
let hits=action==='ask'?data.evidence:data.results;$('status').textContent=action==='ask'?({answered:'已生成答案 · 引用经模型初核',abstained:'证据不足',clarification:'需要澄清',needs_review:data.citation_check?.status==='model_unsupported'?'引用初核未通过，请核对证据':'答案需要人工核查'}[data.status]||data.status):`找到 ${hits.length} 条证据`;
if(action==='ask')$('answer').textContent=data.answer;
hits.forEach((h,i)=>{const el=document.createElement('article');el.className='evidence';el.innerHTML=`<h3>[${i+1}] ${esc(h.title)}</h3><small>${esc(h.date)} · ${esc(h.article_id)} · ${esc(h.chunk_id)}</small><p>${esc(h.text)}</p><a href="${safeUrl(h.url)}" target="_blank" rel="noopener noreferrer">打开原文</a>`;$('evidence').append(el)});
(action==='ask'?data.citations:hits.map((h,i)=>({...h,number:i+1}))).forEach(h=>{const li=document.createElement('li');li.innerHTML=`[${h.number}] <a href="${safeUrl(h.url)}" target="_blank" rel="noopener noreferrer">${esc(h.title)}</a> <small>${esc(h.date)}</small>`;$('sources').append(li)});
}catch(err){$('status').textContent=err.message}finally{b.disabled=false}});
</script></body></html>"""


def serve(db_path: Path, vector_path: Path | None, host: str, port: int) -> None:
    dense = DenseIndex(vector_path) if vector_path else None

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            payload = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            if self.path not in {"/api/search", "/api/ask"}:
                self.send_error(404)
                return
            if int(self.headers.get("Content-Length", "0")) > 10000:
                self.send_error(413)
                return
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                question = str(data.get("question") or "").strip()[:1000]
                mode = str(data.get("mode") or "hybrid")
                if not question or mode not in {"lexical", "dense", "hybrid"}:
                    raise ValueError("请提供问题和有效的检索方式")
                con = connect(db_path)
                try:
                    if self.path == "/api/search":
                        result = {"results": search(con, question, mode, 6, dense)}
                    else:
                        result = answer(con, question, mode, dense, agent=bool(data.get("agent", True)))
                finally:
                    con.close()
                status = 200
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                result = {"error": str(exc)}
                status = 400
            payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving http://{host}:{port}", flush=True)
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8074)
    args = parser.parse_args()
    serve(args.db, args.vectors, args.host, args.port)


if __name__ == "__main__":
    main()
