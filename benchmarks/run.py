"""Fresh SQuAD v2 evaluation using the same tenant-local FTS5 and model as the app."""
import argparse,hashlib,json,tempfile,sys,time,statistics,urllib.request,re,string
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from engine import connect,ingest,search,LocalGenerator
URL="https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SHA="80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
MODEL="6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
def norm(s):
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",s.lower().translate(str.maketrans("","",string.punctuation))).split())
def score(pred,golds):
    p=norm(pred); ps=p.split()
    def f1(g):
        gs=norm(g).split();n=sum((Counter(ps)&Counter(gs)).values());return 2*n/(len(ps)+len(gs)) if n else float(not ps and not gs)
    return max(p==norm(g) for g in golds),max(f1(g) for g in golds)
def main(a):
    if a.source:raw=Path(a.source).read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=60) as r:raw=r.read()
    assert hashlib.sha256(raw).hexdigest()==SHA
    data=json.loads(raw);docs=[];qs=[]
    for article in data["data"]:
        title=article["title"];tenant=int(hashlib.sha256(title.encode()).hexdigest(),16)%3
        for p in article["paragraphs"]:
            text=p["context"];id=hashlib.sha256(text.encode()).hexdigest()[:24];docs.append((tenant,id,title,text))
            for q in p["qas"]:qs.append(dict(id=q["id"],query=q["question"],answers=[x["text"] for x in q["answers"]],gold=id,tenant=tenant,context=text,impossible=q["is_impossible"],title=title))
    good=sorted([q for q in qs if not q["impossible"] and q["answers"]],key=lambda q:hashlib.sha256(q["id"].encode()).hexdigest())[:240]
    impossible=sorted([q for q in qs if q["impossible"]],key=lambda q:hashlib.sha256(q["id"].encode()).hexdigest())[:12]
    with tempfile.TemporaryDirectory() as t:
        c=[connect(Path(t)/f"tenant-{i}.sqlite") for i in range(3)];seen=set()
        for tenant,id,title,text in docs:
            if (tenant,id) in seen:continue
            ingest(c[tenant],id,title,text);seen.add((tenant,id))
        for con in c:con.commit()
        by_tenant={i:{id for tenant,id,_,_ in docs if tenant==i} for i in range(3)}
        rows=[];retrieved={}
        for q in good:
            start=time.perf_counter();r=search(c[q["tenant"]],q["query"],5);ms=(time.perf_counter()-start)*1000
            assert all(x["doc_id"] in by_tenant[q["tenant"]] for x in r)
            ids=[x["doc_id"] for x in r];retrieved[q["id"]]=r
            rows.append(dict(id=q["id"],tenant=q["tenant"],gold_hit1=bool(ids and ids[0]==q["gold"]),gold_hit5=q["gold"] in ids,latency_ms=ms,foreign_passages=0))
        print("retrieval",len(rows),"hit1",sum(x["gold_hit1"] for x in rows),"hit5",sum(x["gold_hit5"] for x in rows),flush=True)
        with open(a.model,"rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
        assert digest==MODEL
        from llama_cpp import __version__
        g=LocalGenerator(a.model,a.threads);generation=[]
        # Separate answerable retrieval generation (24 selected before running) and
        # unanswerable oracle-context probe based on paragraph-level labels.
        for q in good[:24]+impossible:
            ps=[dict(doc_id=q["gold"],chunk_id="oracle",name=q["title"],text=q["context"])] if q["impossible"] else retrieved[q["id"]]
            start=time.perf_counter();out=g.answer(q["query"],ps);ms=(time.perf_counter()-start)*1000
            pred=out["answer"];em,f1=score("" if pred=="UNANSWERABLE" else pred,q["answers"] or [""])
            generation.append(dict(id=q["id"],tenant=q["tenant"],group="oracle_unanswerable" if q["impossible"] else "retrieved_answerable",exact_match=bool(em),token_f1=f1,abstained=pred=="UNANSWERABLE",citation_count=len(out["citations"]),latency_ms=ms,answer_sha256=hashlib.sha256(pred.encode()).hexdigest()))
            print("generation",len(generation),"/36",flush=True)
        for con in c:con.close()
    metrics={}
    for group in ["retrieved_answerable","oracle_unanswerable"]:
        rr=[r for r in generation if r["group"]==group]
        metrics[group]={"n":len(rr),"exact_match":statistics.mean(r["exact_match"] for r in rr),"mean_token_f1":statistics.mean(r["token_f1"] for r in rr),"abstention":statistics.mean(r["abstained"] for r in rr),"median_ms":statistics.median(r["latency_ms"] for r in rr)}
    report={"dataset":{"name":"Stanford SQuAD 2.0 dev-v2.0","source":URL,"sha256":SHA,"license":"CC BY-SA 4.0","documents":len(seen),"tenants":3,"tenant_assignment":"synthetic title hash modulo 3"},"retrieval":{"n":len(rows),"hit1":statistics.mean(r["gold_hit1"] for r in rows),"hit5":statistics.mean(r["gold_hit5"] for r in rows),"foreign_passages":0,"median_ms":statistics.median(r["latency_ms"] for r in rows)},"model":{"sha256":digest,"name":g.model.metadata.get("general.name"),"llama_cpp_python":__version__,"temperature":0,"seed":42},"generation":metrics,"retrieval_rows":rows,"generation_rows":generation,"limitations":"Synthetic tenant partition of public articles; no real customer data. Passage retrieval is measured across all 240 answerable cases; actual generation pilot 24 retrieved answerable and 12 oracle unanswerable cases (not full corpus unanswerable test). Literal source gate does not guarantee semantic accuracy."}
    Path(a.output).write_text(json.dumps(report,indent=2)+"\n");print(json.dumps({k:v for k,v in report.items() if not k.endswith("_rows")},indent=2),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source");p.add_argument("--model",required=True);p.add_argument("--threads",type=int,default=4);p.add_argument("--output",default="benchmarks/results.json");main(p.parse_args())
