"""Bounded tool-calling coordinator with one reflection pass."""
import json, logging, time, uuid
from typing import Callable
from pydantic import ValidationError
from config import settings
from schemas import Answer, Claim, Question, RunRecord, SubtaskRequest, SubtaskResponse, ToolError
from agents import Specialists, parse_model
from messaging import MessageBus, InMemoryBus
from reliability import ModelOutputError
from reliability import call_with_timeout, retry_call
from config import settings

logger = logging.getLogger(__name__)

class GeminiClient:
    """Minimal google-genai adapter. All calls use the configured deadline."""
    def __init__(self, api_key: str, model_name: str, timeout_seconds: float = 10):
        from google import genai
        from google.genai import types
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)))
        self.model_name = model_name; self.timeout_seconds = timeout_seconds
    def generate(self, prompt: str) -> str:
        response = retry_call(lambda: call_with_timeout(
            lambda: self.client.models.generate_content(model=self.model_name, contents=prompt),
            self.timeout_seconds), retries=settings.retry_count)
        if not response.text: raise ValueError("model returned empty text")
        return response.text
    def generate_answer(self, prompt: str) -> str:
        """Use Gemini native function calling to return a schema-shaped Answer."""
        from google.genai import types
        string = lambda: types.Schema(type=types.Type.STRING)
        answer_schema = types.Schema(type=types.Type.OBJECT, properties={
            "text": string(),
            "citations": types.Schema(type=types.Type.ARRAY, items=string()),
            "claims": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.OBJECT,
                properties={"text": string(), "citations": types.Schema(type=types.Type.ARRAY, items=string())},
                required=["text", "citations"])),
            "abstained": types.Schema(type=types.Type.BOOLEAN),
        }, required=["text", "citations", "claims", "abstained"])
        declaration = types.FunctionDeclaration(name="submit_answer", description="Submit the final answer with document citations and claims.", parameters=answer_schema)
        config = types.GenerateContentConfig(tools=[types.Tool(function_declarations=[declaration])],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=["submit_answer"])))
        response = retry_call(lambda: call_with_timeout(
            lambda: self.client.models.generate_content(model=self.model_name, contents=prompt, config=config),
            self.timeout_seconds), retries=settings.retry_count)
        for candidate in response.candidates or []:
            for part in candidate.content.parts if candidate.content else []:
                call = part.function_call
                if call and call.name == "submit_answer": return json.dumps(dict(call.args))
        raise ModelOutputError("Gemini returned no submit_answer function call")

class Planner:
    def __init__(self, specialists: Specialists, client=None, bus: MessageBus | None = None,
                 step_limit: int | None = None, run_id: str | None = None):
        self.specialists, self.client, self.bus = specialists, client, bus or InMemoryBus()
        self.step_limit = step_limit or settings.step_limit; self.run_id = run_id or str(uuid.uuid4())
        self.steps = 0
    def _invoke(self, task: str, question: str, callback: Callable[[], dict]) -> dict:
        if self.steps >= self.step_limit: raise StepLimitReached
        self.steps += 1; message_id = f"{self.run_id}:{self.steps}:{task}"
        request = SubtaskRequest(message_id=message_id, run_id=self.run_id, task=task, question=question)
        result_box = []
        def consume(payload):
            if payload.get("message_id") != message_id: return
            try: result_box.append(SubtaskResponse(message_id=message_id, run_id=self.run_id, task=task, result=callback()).model_dump())
            except Exception as exc:
                result_box.append(SubtaskResponse(message_id=message_id, run_id=self.run_id, task=task,
                    error=ToolError(code=type(exc).__name__, message=str(exc))).model_dump())
        topic = f"{self.run_id}.{task}.request"
        self.bus.subscribe(topic, consume)
        self.bus.publish(topic, message_id, request.model_dump(mode="json"))
        if not result_box: return {"error": {"code": "no_response", "message": "No specialist response"}}
        response = SubtaskResponse.model_validate(result_box[0])
        return {"error": response.error.model_dump()} if response.error else response.result
    def _draft(self, question: Question, summary: dict, passages: list[dict], reflection_claims: list[str] | None = None) -> Answer:
        if self.client:
            prompt = ("Return JSON for Answer with text, citations, claims[{text,citations}], abstained. "
                      "Use only evidence, and abstain when evidence is insufficient.\nQuestion: " + question.text +
                      "\nEvidence: " + json.dumps(summary) + "\n" + ("Unsupported claims to correct: " + json.dumps(reflection_claims) if reflection_claims else ""))
            return self._validated_answer(prompt)
        ids = list(dict.fromkeys(p["document_id"] for p in passages))
        text = summary.get("text", "") if summary else ""
        abstained = not passages
        if abstained: text = "I cannot answer from the available documents."
        claim = Claim(text=text, citations=ids) if text else None
        return Answer(text=text, citations=ids, claims=[claim] if claim else [], abstained=abstained)
    def _validated_answer(self, prompt: str) -> Answer:
        error = None
        for attempt in range(2):
            generate = getattr(self.client, "generate_answer", self.client.generate)
            raw = generate(prompt if attempt == 0 else f"{prompt}\nValidation error: {error}")
            try: return parse_model(Answer, raw)
            except Exception as exc: error = str(exc)
        raise ModelOutputError(f"Answer validation failed after repair: {error}")
    def run(self, question: Question) -> RunRecord:
        start = time.perf_counter(); self.steps = 0; self.run_id = f"{self.run_id}:{question.id}"
        try:
            retr = self._invoke("retrieve", question.text, lambda: self.specialists.retrieve_tool(question.text))
            if "error" in retr: raise RuntimeError(retr["error"])
            passages = retr["passages"]
            if not passages:
                answer = Answer(text="I cannot answer from the available documents.", citations=[], claims=[], abstained=True)
                return RunRecord(question_id=question.id, answer=answer, termination_reason="answered", steps=self.steps,
                                 latency_seconds=time.perf_counter()-start)
            summary = self._invoke("summarize", question.text, lambda: self.specialists.summarize_tool(question.text, passages))
            if "error" in summary: raise RuntimeError(summary["error"])
            answer = self._draft(question, summary, passages)
            claims = [c.model_dump() for c in answer.claims] or [{"text": answer.text, "citations": answer.citations}]
            verdict_raw = self._invoke("verify", question.text, lambda: self.specialists.verify_tool(claims, passages))
            if "error" in verdict_raw: raise RuntimeError(verdict_raw["error"])
            verdict = self.specialists.verify_tool(claims, passages) if not verdict_raw else verdict_raw
            reflected, changed, before_reflection = False, False, None
            if not verdict["passed"]:
                reflected = True
                before_reflection = answer
                revised = self._draft(question, summary, passages, verdict["unsupported_claims"])
                changed = revised.model_dump() != answer.model_dump(); answer = revised
                if self.steps >= self.step_limit:
                    return RunRecord(question_id=question.id, answer=answer, termination_reason="step_limit", steps=self.steps,
                    reflected=True, reflection_changed_answer=changed, answer_before_reflection=before_reflection,
                    latency_seconds=time.perf_counter()-start)
                second = self._invoke("verify", question.text, lambda: self.specialists.verify_tool(
                    [c.model_dump() for c in answer.claims] or [{"text": answer.text, "citations": answer.citations}], passages))
                if "error" in second: raise RuntimeError(second["error"])
                verdict = second
            reason = "answered" if verdict["passed"] else "verification_failed"
            return RunRecord(question_id=question.id, answer=answer, termination_reason=reason, steps=self.steps,
                             reflected=reflected, reflection_changed_answer=changed, answer_before_reflection=before_reflection,
                             latency_seconds=time.perf_counter()-start)
        except StepLimitReached:
            return RunRecord(question_id=question.id, answer=None, termination_reason="step_limit", steps=self.steps,
                             latency_seconds=time.perf_counter()-start)
        except Exception as exc:
            logger.exception("workflow failed", extra={"run_id": self.run_id})
            return RunRecord(question_id=question.id, answer=None, termination_reason="error", steps=self.steps,
                             error=str(exc), latency_seconds=time.perf_counter()-start)

class StepLimitReached(Exception): pass
