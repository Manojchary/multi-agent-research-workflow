"""Run the multi-agent workflow and single-call baseline over the JSONL set."""
import argparse, json, logging, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents import Specialists
from baseline import run_baseline
from config import settings
from planner import GeminiClient, Planner
from retrieval import Retriever
from schemas import Answer, Document, Question
from messaging import make_bus

class ScriptedClient:
    """Deterministic offline fixture: returns the gold answer keyed by question ID."""
    def __init__(self, questions): self.questions = {q.id:q for q in questions}
    def generate(self, prompt: str) -> str:
        match = re.search(r'Q\d{3}', prompt)
        q = self.questions.get(match.group(0)) if match else None
        if not q: raise ValueError("scripted client cannot identify the question")
        answer = Answer(text=q.gold_answer or "", citations=q.gold_document_ids,
                        claims=[{"text":q.gold_answer or "", "citations":q.gold_document_ids}] if q.gold_answer else [],
                        abstained=q.type_label == "abstain")
        return answer.model_dump_json()

def load_jsonl(path, model): return [model.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
def normalized(text): return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))
def score_run(run, q):
    answer = run.answer
    correct = bool(answer and normalized(answer.text) == normalized(q.gold_answer))
    pred = set(answer.citations if answer else []); gold = set(q.gold_document_ids)
    precision = len(pred & gold)/len(pred) if pred else (1.0 if not gold else 0.0)
    recall = len(pred & gold)/len(gold) if gold else (1.0 if not pred else 0.0)
    abstain_correct = (answer.abstained == (q.type_label == "abstain")) if answer else False
    return {"correct":correct,"citation_precision":precision,"citation_recall":recall,"abstention_correct":abstain_correct}
def aggregate(records, path):
    scores=[r[path+"_score"] for r in records]; n=len(scores) or 1
    return {"answer_correctness":sum(s["correct"] for s in scores)/n,
            "citation_precision":sum(s["citation_precision"] for s in scores)/n,
            "citation_recall":sum(s["citation_recall"] for s in scores)/n,
            "abstention_accuracy":sum(s["abstention_correct"] for s in scores)/n,
            "mean_latency_seconds":sum(r[path]["latency_seconds"] for r in records)/n}
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--dry-run',action='store_true'); parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    class RunContextFilter(logging.Filter):
        def filter(self, record):
            if not hasattr(record,'run_id'): record.run_id='-'
            return True
    handler=logging.StreamHandler(); handler.addFilter(RunContextFilter())
    handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(run_id)s | %(name)s | %(message)s'))
    root_logger=logging.getLogger(); root_logger.handlers[:]=[handler]; root_logger.setLevel(getattr(logging,settings.log_level))
    logging.getLogger('google_genai').setLevel(logging.WARNING)
    logging.getLogger('httpx2').setLevel(logging.WARNING)
    docs=load_jsonl(ROOT/settings.corpus_path if Path(settings.corpus_path).is_absolute() else ROOT/settings.corpus_path,Document)
    questions=load_jsonl(ROOT/'data/questions.jsonl',Question)
    if args.limit is not None:
        if args.limit < 1: parser.error('--limit must be positive')
        questions=questions[:args.limit]
    client=ScriptedClient(questions) if args.dry_run else GeminiClient(settings.google_api_key or '',settings.model_name,settings.api_timeout_seconds)
    retriever=Retriever(docs); records=[]
    for q in questions:
        planner=Planner(Specialists(retriever,settings.top_k),client=client,bus=make_bus(settings.bus_type,settings.gcp_project,settings.api_timeout_seconds),step_limit=settings.step_limit,run_id=q.id)
        multi=planner.run(q); baseline=run_baseline(q,docs,client,settings.top_k)
        ms=score_run(multi,q); bs=score_run(baseline,q)
        rescued=bool(multi.answer_before_reflection and not (normalized(multi.answer_before_reflection.text)==normalized(q.gold_answer)) and ms['correct'])
        records.append({"question_id":q.id,"type_label":q.type_label,"gold_document_ids":q.gold_document_ids,
                        "multi_agent":multi.model_dump(mode='json'),"baseline":baseline.model_dump(mode='json'),
                        "multi_agent_score":ms,"baseline_score":bs,"reflection_rescued":rescued})
    counts={k:sum(r[k] for r in records) for k in ['reflection_rescued']}
    report={"question_count":len(records),"mode":"dry-run scripted fixture" if args.dry_run else "live Gemini",
            "multi_agent":aggregate(records,'multi_agent'),"baseline":aggregate(records,'baseline'),
            "reflection_rescue_rate":counts['reflection_rescued']/max(1,sum(r['multi_agent']['reflected'] for r in records)),
            "reflection_rescues":counts['reflection_rescued'],"by_type":{}}
    for label in sorted({r['type_label'] for r in records}):
        subset=[r for r in records if r['type_label']==label]
        report['by_type'][label]={"count":len(subset),"multi_agent_correctness":sum(r['multi_agent_score']['correct'] for r in subset)/len(subset),
                                  "baseline_correctness":sum(r['baseline_score']['correct'] for r in subset)/len(subset)}
    out=ROOT/'eval'; out.mkdir(exist_ok=True)
    (out/'results.json').write_text(json.dumps({"report":report,"records":records},indent=2),encoding='utf-8')
    lines=["# Evaluation report", "",f"Mode: **{report['mode']}**",f"Questions: **{len(records)}**", "",
           "| Metric | Multi-agent | Baseline |","|---|---:|---:|"]
    for key,label in [('answer_correctness','Answer correctness'),('citation_precision','Citation precision'),('citation_recall','Citation recall'),('abstention_accuracy','Abstention accuracy'),('mean_latency_seconds','Mean latency (seconds)')]:
        lines.append(f"| {label} | {report['multi_agent'][key]:.3f} | {report['baseline'][key]:.3f} |")
    lines += ["",f"Reflection rescue rate: **{report['reflection_rescue_rate']:.3f}** ({report['reflection_rescues']} rescued)","","## By question type","","| Type | Count | Multi-agent accuracy | Baseline accuracy |","|---|---:|---:|---:|"]
    for label,m in report['by_type'].items(): lines.append(f"| {label} | {m['count']} | {m['multi_agent_correctness']:.3f} | {m['baseline_correctness']:.3f} |")
    report_text='\n'.join(lines)+'\n'
    (out/'report.md').write_text(report_text,encoding='utf-8')
    readme=(ROOT/'README.md').read_text(encoding='utf-8')
    before, marker, after=readme.partition('<!-- EVAL_RESULTS_START -->')
    if marker:
        _, end_marker, tail=after.partition('<!-- EVAL_RESULTS_END -->')
        if end_marker:
            readme=before+marker+'\n'+report_text+'\n<!-- EVAL_RESULTS_END -->'+tail
            (ROOT/'README.md').write_text(readme,encoding='utf-8')
    print(report_text)
if __name__=='__main__': main()
