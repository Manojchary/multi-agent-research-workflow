"""Typed specialist agents and optional Google ADK bindings."""
import json, logging
from typing import Callable
from pydantic import ValidationError
from schemas import (Answer, ClaimVerdict, Document, Passage, RetrievalResult, Summary,
                     Verdict, ToolError, RetrievalToolArgs, SummaryToolArgs, VerificationToolArgs)
from retrieval import Retriever
from reliability import validate_with_retry, ModelOutputError
from config import settings

logger = logging.getLogger(__name__)

def parse_model(model, text: str):
    try: return model.model_validate_json(text)
    except (ValidationError, ValueError, TypeError):
        value = json.loads(text)
        return model.model_validate(value)

class Specialists:
    def __init__(self, retriever: Retriever, top_k: int = 5, generator: Callable[[str], str] | None = None,
                 model_name: str = settings.model_name):
        self.retriever, self.top_k, self.generator, self.model_name = retriever, top_k, generator, model_name
        self.adk_agents = self._build_adk_agents()
    def _build_adk_agents(self):
        """Return ADK agents with typed callable tools when google-adk is installed."""
        try:
            from google.adk.agents import LlmAgent
            from google.adk.tools import FunctionTool
            return {
                "retrieval": LlmAgent(name="retrieval_agent", model=self.model_name, instruction="Retrieve relevant policy passages.", tools=[FunctionTool(func=self.retrieve_tool)]),
                "summarization": LlmAgent(name="summarization_agent", model=self.model_name, instruction="Summarize only provided passages with citations.", tools=[FunctionTool(func=self.summarize_tool)]),
                "verification": LlmAgent(name="verification_agent", model=self.model_name, instruction="Verify each claim against provided passages.", tools=[FunctionTool(func=self.verify_tool)]),
            }
        except ImportError:
            return {}
    def retrieve_tool(self, query: str, top_k: int | None = None) -> dict:
        args = RetrievalToolArgs(query=query, top_k=self.top_k if top_k is None else top_k)
        result = self.retriever.retrieve(args.query, args.top_k)
        return result.model_dump(mode="json")
    def summarize_tool(self, query: str, passages: list[dict]) -> dict:
        args = SummaryToolArgs(query=query, passages=passages)
        parsed = args.passages
        if self.generator:
            prompt = "Return JSON matching Summary. Summarize only evidence and cite document IDs.\n" + args.query + "\n" + json.dumps([p.model_dump() for p in parsed])
            summary = validate_with_retry(lambda s: parse_model(Summary, s), self.generator, prompt)
            allowed = {p.document_id for p in parsed}
            if not set(summary.citations) <= allowed: raise ModelOutputError("Summary cited a document not in its evidence")
        else:
            summary = Summary(text=" ".join(p.text for p in parsed), citations=list(dict.fromkeys(p.document_id for p in parsed)))
        return summary.model_dump(mode="json")
    def verify_tool(self, claims: list[dict], passages: list[dict]) -> dict:
        args = VerificationToolArgs(claims=claims, passages=passages)
        claims = [c.model_dump() for c in args.claims]
        parsed = args.passages
        corpus = " ".join(p.text.lower() for p in parsed)
        verdicts = []
        for raw in claims:
            claim = raw.get("text", "")
            present = [token for token in claim.lower().split() if len(token) > 3 and token not in {"with", "from", "that", "this", "they", "their", "will", "when"}]
            overlap = sum(token in corpus for token in present)
            status = "supported" if present and overlap / len(present) >= 0.5 else "unsupported"
            citations = raw.get("citations", [])
            verdicts.append(ClaimVerdict(claim=claim, status=status, citations=citations, rationale=f"{overlap}/{len(present)} content terms found"))
        result = Verdict(claims=verdicts, passed=all(v.status == "supported" for v in verdicts),
                        unsupported_claims=[v.claim for v in verdicts if v.status != "supported"])
        return result.model_dump(mode="json")

def tool_error(exc: Exception) -> dict:
    return ToolError(code=type(exc).__name__, message=str(exc), retryable=False).model_dump()
