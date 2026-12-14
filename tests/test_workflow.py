import json, time
from types import SimpleNamespace
from pathlib import Path
import pytest
from pydantic import ValidationError
from schemas import (Answer, Claim, Document, Question, RetrievalResult, SubtaskRequest,
                     Summary, Verdict, RunRecord, RetrievalToolArgs)
from config import Settings
from reliability import (ExternalCallError, ModelOutputError, backoff_delay, call_with_timeout,
                         classify_error, retry_call, validate_with_retry)
from messaging import InMemoryBus
from retrieval import Retriever
from agents import Specialists
from baseline import run_baseline
from planner import Planner, GeminiClient

class HttpError(Exception):
    def __init__(self,status_code): self.status_code=status_code

def tiny(): return [Document(id='D1',title='Leave',text='Annual leave is twenty days and needs manager approval.'),
                    Document(id='D2',title='Expense',text='Meal expense limit is 60 dollars per day with receipt.'),
                    Document(id='D3',title='Device',text='Laptop encryption is required for every employee device.')]

@pytest.mark.parametrize('payload',[
 {"id":"Q1","text":"Compare leave policy"}, {"id":"Q2","text":"How much expense?","gold_document_ids":["D2"]}
])
def test_question_valid(payload): assert Question.model_validate(payload).id.startswith('Q')

@pytest.mark.parametrize('payload',[
 {}, {"id":"Q1"}, {"id":"Q1","text":"x"}, {"id":2,"text":"valid question"},
 {"id":"Q1","text":"valid question","type_label":"unknown"}
])
def test_question_invalid(payload):
    with pytest.raises(ValidationError): Question.model_validate(payload)

@pytest.mark.parametrize('query,top_k',[("valid query",1),("another query",20)])
def test_retrieval_tool_arguments_valid(query,top_k):
    assert RetrievalToolArgs(query=query,top_k=top_k).top_k==top_k

@pytest.mark.parametrize('query,top_k',[("",1),("query",0),("query",21),("query", "2")])
def test_retrieval_tool_arguments_invalid(query,top_k):
    with pytest.raises(ValidationError): RetrievalToolArgs(query=query,top_k=top_k)

@pytest.mark.parametrize('payload',[
 {"message_id":"m","run_id":"r","task":"retrieve","question":"valid question"},
 {"message_id":"m","run_id":"r","task":"verify","question":"valid question","payload":{"a":1}}
])
def test_request_valid(payload): assert SubtaskRequest.model_validate(payload).message_id=='m'

@pytest.mark.parametrize('payload',[
 {"run_id":"r","task":"retrieve","question":"valid question"},
 {"message_id":"m","run_id":"r","task":"wrong","question":"valid question"},
 {"message_id":"m","run_id":"r","task":"retrieve","question":2}
])
def test_request_invalid(payload):
    with pytest.raises(ValidationError): SubtaskRequest.model_validate(payload)

@pytest.mark.parametrize('payload',[
 {"text":"some summary","citations":["D1"]}, {"text":"another summary","citations":[]}
])
def test_summary_valid(payload): assert Summary.model_validate(payload).text

@pytest.mark.parametrize('payload',[
 {"text":"claim","citations":["D1"]}, {"text":"claim"}
])
def test_claim_valid(payload): assert Claim.model_validate(payload).text

@pytest.mark.parametrize('payload',[
 {"text":"","citations":[]}, {"text":"x","citations":[],"unknown":1}
])
def test_answer_invalid(payload):
    with pytest.raises(ValidationError): Answer.model_validate(payload)

@pytest.mark.parametrize('status,expected',[(400,(False,'http_400')),(401,(False,'http_401')),(403,(False,'http_403')),
 (429,(True,'http_429')),(500,(True,'http_500')),(503,(True,'http_503')),(599,(True,'http_599')),(404,(False,'external_error'))])
def test_error_classification(status,expected): assert classify_error(HttpError(status))==expected

def test_timeout_classification(): assert classify_error(TimeoutError('late'))==(True,'timeout')
@pytest.mark.parametrize('attempt,expected',[(0,.25),(1,.5),(2,1.0),(3,2.0)])
def test_backoff_schedule(attempt,expected): assert backoff_delay(attempt,jitter=1)==expected
def test_backoff_invalid_attempt():
    with pytest.raises(ValueError): backoff_delay(-1)
def test_backoff_jitter_clamped(): assert backoff_delay(0,jitter=3)==.5
def test_retry_429_succeeds():
    calls=[]
    def fn():
        calls.append(1)
        if len(calls)==1: raise HttpError(429)
        return 7
    assert retry_call(fn,1,sleep=lambda _:None,random_source=lambda:0)==7 and len(calls)==2
@pytest.mark.parametrize('status',[400,401,403,404])
def test_retry_nonretryable_once(status):
    calls=[]
    with pytest.raises(ExternalCallError): retry_call(lambda:(calls.append(1),(_ for _ in ()).throw(HttpError(status)))[1],3,sleep=lambda _:None)
    assert len(calls)==1
def test_retry_sleep_schedule():
    calls=[]; sleeps=[]
    def fn():
        calls.append(1)
        if len(calls)<3: raise HttpError(500)
        return 'ok'
    assert retry_call(fn,2,sleep=sleeps.append,random_source=lambda:0)== 'ok'
    assert sleeps==[.125,.25]
def test_retry_exhaustion_typed():
    with pytest.raises(ExternalCallError) as exc: retry_call(lambda:(_ for _ in ()).throw(HttpError(503)),1,sleep=lambda _:None)
    assert exc.value.code=='http_503'
def test_timeout_success(): assert call_with_timeout(lambda:3,.5)==3
def test_timeout_failure():
    with pytest.raises(TimeoutError): call_with_timeout(lambda:time.sleep(.1),.001)
@pytest.mark.parametrize('seconds',[0,-1])
def test_timeout_invalid(seconds):
    with pytest.raises(ValueError): call_with_timeout(lambda:1,seconds)
def test_validation_retries_once():
    prompts=[]; values=iter(['{"text":"","citations":[]}','{"text":"ok","citations":[]}'])
    result=validate_with_retry(lambda raw:Answer.model_validate_json(raw),lambda prompt:(prompts.append(prompt),next(values))[1],'prompt')
    assert result.text=='ok' and len(prompts)==2 and 'Validation error' in prompts[1]
def test_validation_second_failure_typed():
    with pytest.raises(ModelOutputError): validate_with_retry(lambda raw:Answer.model_validate_json(raw),lambda _: '{bad','prompt')
def test_settings_out_of_range():
    with pytest.raises(ValidationError): Settings(step_limit=0)
def test_settings_bus_enum(monkeypatch):
    monkeypatch.setenv('BUS_TYPE','bad')
    with pytest.raises(ValueError): Settings.from_env()

def test_bus_round_trip():
    bus=InMemoryBus(); received=[]; bus.subscribe('t',received.append); bus.publish('t','id',{'x':1}); assert received==[{'x':1}]
def test_bus_duplicate_id_ignored():
    bus=InMemoryBus(); received=[]; bus.subscribe('t',received.append)
    bus.publish('t','same',{'x':1}); bus.publish('t','same',{'x':2}); assert received==[{'x':1}]
def test_bus_invalid_publish():
    with pytest.raises(ValueError): InMemoryBus().publish('','id',{})
def test_bus_multiple_subscribers_single_delivery_each():
    bus=InMemoryBus(); a=[]; b=[]; bus.subscribe('t',a.append); bus.subscribe('t',b.append)
    bus.publish('t','id',{'x':1}); assert a==[{'x':1}] and b==[{'x':1}]
def test_retrieval_returns_passages():
    result=Retriever(tiny()).retrieve('annual leave manager',2)
    assert result.passages and result.passages[0].document_id=='D1'
def test_retrieval_empty_explicit():
    result=Retriever(tiny()).retrieve('volcano asteroid',2); assert result.empty and result.passages==[]
@pytest.mark.parametrize('query,top_k',[('',2),('policy',0)])
def test_retrieval_bad_args(query,top_k):
    with pytest.raises(ValueError): Retriever(tiny()).retrieve(query,top_k)
def test_retriever_rejects_empty_corpus():
    with pytest.raises(ValueError): Retriever([])
def test_retriever_jsonl(tmp_path):
    f=tmp_path/'docs.jsonl'; f.write_text(json.dumps(tiny()[0].model_dump())+'\n'); assert len(Retriever.from_jsonl(f).documents)==1
def test_summary_tool_citations():
    s=Specialists(Retriever(tiny())); result=s.summarize_tool('leave',[Retriever(tiny()).retrieve('leave').passages[0].model_dump()]); assert result['citations']==['D1']
def test_verifier_accepts_evidence():
    s=Specialists(Retriever(tiny())); p=[Retriever(tiny()).retrieve('annual leave').passages[0].model_dump()]
    assert s.verify_tool([{'text':'Annual leave is twenty days','citations':['D1']}],p)['passed']
def test_verifier_rejects_claim():
    s=Specialists(Retriever(tiny())); p=[Retriever(tiny()).retrieve('annual leave').passages[0].model_dump()]
    assert not s.verify_tool([{'text':'Mars teleportation quantum', 'citations':[]}],p)['passed']
def test_baseline_shape():
    q=Question(id='Q1',text='Compare policies',gold_answer='x')
    run=run_baseline(q,tiny()); assert isinstance(run,RunRecord) and run.termination_reason=='answered' and run.steps==1
def test_gemini_function_call_answer_shape():
    args={"text":"supported answer","citations":["D1"],"claims":[{"text":"supported answer","citations":["D1"]}],"abstained":False}
    response=SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(
        function_call=SimpleNamespace(name="submit_answer",args=args))]))])
    calls=[]
    client=GeminiClient.__new__(GeminiClient); client.model_name='test'; client.timeout_seconds=1
    client.client=SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs:(calls.append(kwargs),response)[1]))
    result=json.loads(client.generate_answer('prompt'))
    assert result==args and calls[0]['config'].tools[0].function_declarations[0].name=='submit_answer'
def test_gemini_function_call_missing_is_typed_failure():
    response=SimpleNamespace(candidates=[])
    client=GeminiClient.__new__(GeminiClient); client.model_name='test'; client.timeout_seconds=1
    client.client=SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs:response))
    with pytest.raises(ModelOutputError): client.generate_answer('prompt')
def test_planner_answered_and_abstains_empty_retrieval():
    q=Question(id='Q1',text='volcano asteroid unknown')
    run=Planner(Specialists(Retriever(tiny()))).run(q); assert run.answer and run.answer.abstained and run.termination_reason=='answered'
def test_planner_step_limit():
    q=Question(id='Q1',text='annual leave manager expense')
    run=Planner(Specialists(Retriever(tiny())),step_limit=1).run(q)
    assert run.termination_reason=='step_limit'
class AlternatingVerifier(Specialists):
    def __init__(self): super().__init__(Retriever(tiny())); self.calls=0
    def verify_tool(self,claims,passages):
        self.calls+=1
        if self.calls==1: return {'claims':[],'passed':False,'unsupported_claims':['fix this']}
        return {'claims':[],'passed':True,'unsupported_claims':[]}
class ReflectionClient:
    def __init__(self): self.calls=0
    def generate(self,prompt):
        self.calls+=1
        return Answer(text='annual leave is twenty days with approval',citations=['D1'],claims=[{'text':'annual leave is twenty days','citations':['D1']}]).model_dump_json()
def test_reflection_once_and_reverify():
    spec=AlternatingVerifier(); client=ReflectionClient(); q=Question(id='Q9',text='annual leave manager approval')
    run=Planner(spec,client=client,step_limit=6).run(q)
    assert run.reflected and run.termination_reason=='answered' and spec.calls==2 and client.calls==2
def test_reflection_step_limit_stops_before_reverify():
    spec=AlternatingVerifier(); q=Question(id='Q9',text='annual leave manager approval')
    run=Planner(spec,client=ReflectionClient(),step_limit=3).run(q)
    assert run.reflected and run.termination_reason=='step_limit' and spec.calls==1
@pytest.mark.parametrize('settings',[
 Settings(),Settings(top_k=1,step_limit=2),Settings(retry_count=0,bus_type='memory')
])
def test_settings_valid(settings): assert settings.top_k>=1
def test_all_gold_document_ids_exist():
    root=Path(__file__).resolve().parents[1]
    ids={Document.model_validate_json(x).id for x in (root/'data/corpus.jsonl').read_text().splitlines()}
    qs=[Question.model_validate_json(x) for x in (root/'data/questions.jsonl').read_text().splitlines()]
    assert len(qs)==150
    for q in qs: assert set(q.gold_document_ids)<=ids
@pytest.mark.parametrize('index',range(150))
def test_each_question_gold_ids_resolve(index):
    root=Path(__file__).resolve().parents[1]
    docs={Document.model_validate_json(x).id for x in (root/'data/corpus.jsonl').read_text().splitlines()}
    q=Question.model_validate_json((root/'data/questions.jsonl').read_text().splitlines()[index])
    assert set(q.gold_document_ids)<=docs
@pytest.mark.parametrize('index',range(40))
def test_every_corpus_row_valid(index):
    root=Path(__file__).resolve().parents[1]; lines=(root/'data/corpus.jsonl').read_text().splitlines()
    assert Document.model_validate_json(lines[index]).id
