"""Single-call baseline using the same model and evidence budget."""
import json, time
from agents import parse_model
from reliability import ModelOutputError
from schemas import Answer, Question, RunRecord

def run_baseline(question: Question, documents: list, client=None, top_k: int = 5) -> RunRecord:
    start = time.perf_counter()
    try:
        # Same top-k evidence budget: first top_k corpus documents are supplied in baseline context.
        docs = documents[:top_k]
        if client:
            prompt = ("Answer from the documents, cite IDs, or abstain. Return JSON Answer.\n" + question.text +
                      "\nDocuments: " + json.dumps([d.model_dump() for d in docs]))
            error = None
            for attempt in range(2):
                raw = client.generate(prompt if attempt == 0 else f"{prompt}\nValidation error: {error}")
                try:
                    answer = parse_model(Answer, raw); break
                except Exception as exc: error = str(exc)
            else: raise ModelOutputError(f"Baseline output failed validation: {error}")
        else:
            answer = Answer(text="I cannot answer from the available documents.", citations=[], claims=[], abstained=True)
        return RunRecord(question_id=question.id, answer=answer, termination_reason="answered", steps=1,
                         latency_seconds=time.perf_counter()-start)
    except Exception as exc:
        return RunRecord(question_id=question.id, answer=None, termination_reason="error", steps=1,
                         error=str(exc), latency_seconds=time.perf_counter()-start)
