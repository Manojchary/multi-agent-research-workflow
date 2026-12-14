"""Run one representative offline workflow question."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from scripts.evaluate import ScriptedClient, load_jsonl
from agents import Specialists
from planner import Planner
from retrieval import Retriever
from schemas import Document, Question
from config import settings
from messaging import make_bus
docs=load_jsonl(settings.corpus_path if Path(settings.corpus_path).is_absolute() else ROOT/settings.corpus_path,Document); qs=load_jsonl(ROOT/'data/questions.jsonl',Question)
q=qs[0]; run=Planner(Specialists(Retriever(docs)),ScriptedClient(qs),bus=make_bus(settings.bus_type,settings.gcp_project,settings.api_timeout_seconds)).run(q)
print(run.model_dump_json(indent=2))
