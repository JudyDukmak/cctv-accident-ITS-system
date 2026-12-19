"""The incident assistant (Week 12 P10; v1 fixes in results/assistant/fixes_v1.md): a LangGraph graph over the
event-service tools.

  START -> prefetch -> model --(tool calls)--> tools --(rounds < MAX_ROUNDS)--> model ...
                         |                       \\--(rounds = MAX_ROUNDS)--> report
                         \\--(no tool call)----------------------------------> report --(problems, 1st time)--> report
                                                                                        \\--> END
  prefetch  deterministic, before the first model call: get_event for every evt_NNNNNN and get_zone_summary for every
            zone_A..zone_E named in the question (recorded as tool calls with prefetch=True; the model sees the
            results as an earlier tool-call turn). Not counted as a round.
  model     the chat model with the tools bound (one call = one round)
  tools     runs every tool call of the last model reply, appends the results
  report    asks the model (no tools) for the model-written sections as JSON (<think> text stripped), adds the
            code-filled sections from this run's tool results and validates (report.assemble / validate_report);
            a rejected report is sent back ONCE with every problem and RETRY_KEYS_NOTE; the second result is final.
            v1.3: a model-written key the retry leaves out or empty keeps the previous attempt's value if that value
            was filled and no problem named it (validate record: kept_from_previous_attempt)
            v1.4: before validation, the quote of a step that rule 8 would reject is replaced by the best sentence of
            the passages the step cites, if that sentence passes (report.repair_quotes; validate record: quote_repairs)
            v1.5: a retry reply that is only a step or a list of steps is merged as applicable_procedure
            (report.retry_steps; validate record: retry_steps_only); an observed fact without event_ids gets the
            one event of the run (report.fill_event_ids; validate record: code_filled_event_ids); and when the first
            attempt was rejected because search_procedures was never called (report.SEARCH_NOT_CALLED), the code calls
            search_procedures(question, k=CODE_SEARCH_K) before the retry (tool record with code_search=True, shown
            to the model as an earlier tool-call turn like the prefetch) and the retry message says so (CODE_SEARCH_NOTE)
            v1.6: a report attempt whose reply ended at the length limit (done_reason "length", or eval_count equal
            to NUM_PREDICT) is invalid: LENGTH_CUT_PROBLEM is put first in its problems (validate record: cut_at_length)
  END       run() returns the report only if it is valid; otherwise an explicit failure
            {"failure": FAILURE_MESSAGE, "problems": [...]} and the rejected report under "rejected_report"
Every model call, tool call (with its result), timing and token count is recorded in the trace.
Build settings (results/assistant/LLM_BUILD_CHOICE.txt): temperature 0, seed 0, thinking off, num_ctx 8192 (the
4096 of the development checks is too small once procedure passages are returned: 5 passages are ~2,000 tokens).
Reasoning text that leaks into a reply is removed from the history passed back to the model (tool calls are kept);
the trace keeps the raw reply.
v1.6 (results/assistant/assistant_v1_6_changes.md): the system prompt is assistant_system_v1_6.txt (v1_5 plus a last
line "/no_think", the Qwen3 soft switch; think=false is still sent); every model call sends num_predict = NUM_PREDICT.
Every model and report trace record also has:
  context_check  {prompt_tokens, num_predict, num_ctx, prompt_plus_num_predict, within_num_ctx}: the call's prompt
                 tokens (Ollama's prompt_eval_count of that call, known when the call returns) + NUM_PREDICT against
                 num_ctx
  cut_at_length  done_reason == "length" or eval_count == NUM_PREDICT
  reply_parts    characters and tokens of the text up to and including '</think>' and of the text after it
                 (report.split_think; tokens counted with the Qwen3-4B tokenizer.json at the revision pinned in
                 configs/procedure_models.json, local Hugging Face cache only: token_counter)
v1.7 (results/assistant/dev_run_v1_7_report.md): the model is qwen3:4b-instruct-2507-q4_K_M (set in
scripts/run_assistant_dev.py) and the system prompt is assistant_system_v1_7.txt (= assistant_system_v1_5.txt, no
"/no_think" line). make_llm still sends reasoning=False only if /api/show lists the "thinking" capability. Everything
else is unchanged from v1.6.
v1.8 (results/assistant/dev_run_v1_8_report.md): the system prompt is assistant_system_v1_8.txt (= v1_7 byte for
byte). FLAGS switches the v1.8 changes (report.py: F1, F2, F3, F5 = validator rule 9; here: F4); build_graph(flags=...)
overrides them and every validate record lists the flags used. F4 (intent-triggered code search): when the first report
attempt was rejected, has a procedure step citing a chunk_id, and search_procedures was not called in the run (by the
model, the prefetch or the code), the code calls search_procedures(question, k=CODE_SEARCH_K) before the retry (tool
record code_search=True, code_search_reason "invalid_chunk_without_search"; not a model call for the model score) and
the retry message adds F4_NOTE. The v1.5 code search (SEARCH_NOT_CALLED) is recorded with code_search_reason
"search_not_called" and takes precedence; there is at most one code search per run. Validate records also have
chunk_reattribution (F2) and short_whole_unit_quotes (F1). The model, num_ctx, num_predict and think setting come from
the runner (scripts/run_assistant_dev.py MODELS); build_graph(num_predict=...) sets the num_predict used by
context_check and cut_at_length. Every model and report record also has prompt_plus_eval (prompt_eval_count +
eval_count) and over_num_ctx (prompt_plus_eval > num_ctx).
v1.9 (results/assistant/dev_run_v1_9_report.md): G1-G5, each behind its own flag in FLAGS (all off by default: with
every G flag off the graph is the v1.8 graph; the runner turns them on for its v1.9 INSTRUCT entry).
  G1 code quote selection (report.select_quotes; validate record: quote_selection).
  G2 planning step: a "plan" node between prefetch and the first model round makes one extra model call (no tools)
     with the question and the prefetched results, asking for JSON {"needs_procedure": bool, "query": str} with
     PLAN_SCHEMA as the Ollama format. The query is cleaned (event ids removed, at most PLAN_MAX_WORDS words). If
     needs_procedure is true and the query is not empty, the code calls search_procedures(query, k=CODE_SEARCH_K) and
     adds the result as a tool-call turn (tool record plan_search=True). When F4 triggers later, its search uses the
     plan query instead of the question when there is one. Trace record kind "plan" (content, parsed plan, call facts).
  G3 more report attempts: at most G3_MAX_REPORT_ATTEMPTS (3) instead of 2; attempt 1 as before (temperature 0, seed
     0); attempts 2 and 3 send the retry message with options temperature 0.7, top_p 0.8, top_k 20 and seeds 1 and 2
     (G3_SAMPLING, G3_SEEDS; num_ctx and num_predict unchanged). The first valid report is returned (the graph stops at
     a valid attempt); report records carry the options sent ("sampling").
  G4 prompt example: the runner uses prompts/assistant_system_v1_9.txt (= v1_8 + one worked example) when G4 is on.
  G5 JSON schema output: report calls send REPORT_SCHEMA (ModelReport's JSON schema, all four model sections required) as the Ollama format; report
     records carry format_schema=True.
v1.10 (results/assistant/dev_run_v1_10_report.md): H1-H3, each behind its own flag in FLAGS (all off by default: with
every H flag off the graph is the v1.9 graph; the runner turns them on for its v1.10 INSTRUCT variants).
  H1 presence penalty: every report call (attempts 1-3) sends options with presence_penalty H1_PRESENCE_PENALTY (1.5,
     the Qwen3 model card value for quantized models); repeat_penalty is not sent (the server value stays 1). Because
     options replace the model's whole options dict, attempt 1 sends num_ctx, num_predict, temperature 0, seed 0 and
     the penalty; G3 sampled attempts send their options plus the penalty. Report records carry the options
     ("sampling").
  H2 prompt limits: the runner uses prompts/assistant_system_v1_10.txt (= v1_9 + two lines) when H2 is on.
  H3 loop diagnostics (measurement only): every model, plan and report record with done_reason "length" gets
     "loop" = report.loop_diagnosis(content).
v1.11 (results/assistant/dev_run_v1_11_report.md): build_graph(call_options=...). None (the default) keeps every call
exactly as before (no options argument). A dict is sent as the Ollama options of every plan, model and report call,
report attempt 2 included (langchain-ollama replaces the model's whole options dict with it, so it must hold num_ctx
and num_predict too); those records carry "options_sent". Not combined with G3 or H1 (they set report options).
Arms v1 (retrieval ablation, results/assistant/arms_rule_v1.txt): build_graph(retrieval=...). True (the default) is
the graph above. False is Arm 1: the search_procedures tool is not bound or run, the report calls get
REPORT_INSTRUCTION_NO_RETRIEVAL (REPORT_INSTRUCTION with only its retrieval sentences replaced by NO_RETRIEVAL_SENTENCE
and the step template of report.SCHEMA_HINT_NO_RETRIEVAL), the validator is report.assemble(retrieval=False) (rules
5, 7 and 8 off; steps may have empty chunk_ids and quote), no code search is made, and validate records carry
"retrieval": false. Refused with F4 or G2. The prefetch of named event and zone ids is unchanged.
Arms v1 Arm 3 (results/assistant/arms_rule_v1_arm3.txt): build_graph(search_mode=...). "hybrid" (the default) is the
graph above, every call unchanged. "fts": the search_procedures tool (model calls, the F4 code search and any other code
search, which all run the same tool) sends mode=fts (tools.make_tools(search_mode="fts")): the full-text search alone;
prompt, report instruction and validator unchanged; search_procedures tool records carry "search_mode": "fts".
Refused with retrieval=False.
v1.12 (results/assistant/model_choice_rule_v1_12.txt, thinking_history_check_v1_12.md): build_graph(history_strip=...).
False (the default) keeps every history copy as before (_history_copy: strip_think of the reply). True (T2): a reply
WITHOUT </think> (its whole text is thinking: a tool call made from inside the thinking, or a reply cut at num_predict)
is kept in the history with an empty content (tool calls kept); every model and report record then carries
"history_tokens_removed" (tokens removed this way from the earlier assistant messages that call was sent) and a record
whose own reply was emptied carries "history_strip_tokens". T2's options (num_ctx 32768, ...) come from call_options.
"""
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from .report import (EVENT_ID_RE, F1, F2, F3, F4, F5, FAILURE_MESSAGE, G1, G2, G3, G4, G5, H1, H2, H3,
                     LENGTH_CUT_PROBLEM, MODEL_KEYS, SCHEMA_HINT, SCHEMA_HINT_NO_RETRIEVAL, SEARCH_NOT_CALLED,
                     ModelReport, RunEvidence, _items, _strs, assemble, loop_diagnosis, named_ids, split_think,
                     strip_think)
from .tools import EventServiceClient, make_tools, search_k

REPO = Path(__file__).resolve().parents[2]
# v1.5: the rules in the system prompt are no longer numbered (v0 is kept for the earlier runs)
# v1.6: v1_5 plus a last line "/no_think" (v0 and v1_5 are kept unchanged)
# v1.7: v1_7 = v1_5 exactly, no "/no_think" line (v0, v1_5 and v1_6 are kept unchanged)
# v1.8: v1_8 = v1_7 byte for byte (F5 needed no prompt sentence; the older prompts are kept unchanged)
PROMPT_FILE = REPO / "prompts" / "assistant_system_v1_8.txt"
PROMPT_FILE_V19 = REPO / "prompts" / "assistant_system_v1_9.txt"  # v1.9 G4: v1_8 + one worked example
PROMPT_FILE_V110 = REPO / "prompts" / "assistant_system_v1_10.txt"  # v1.10 H2: v1_9 + two lines
# v1.8: one switch per change (recorded in every validate record and in summary.json); v1.9: G1-G5, off by default;
# v1.10: H1-H3, off by default
FLAGS = {F1: True, F2: True, F3: True, F4: True, F5: True, G1: False, G2: False, G3: False, G4: False, G5: False,
         H1: False, H2: False, H3: False}
H1_PRESENCE_PENALTY = 1.5  # v1.10 H1: Qwen3 model card, quantized models (range 0-2)
MODELS_CONFIG = REPO / "configs" / "procedure_models.json"
NUM_CTX, NUM_PREDICT = 8192, 2048  # v1.6: NUM_PREDICT caps every reply (Ollama option num_predict)
MAX_ROUNDS, MAX_REPORT_ATTEMPTS = 6, 2
CODE_SEARCH_K = 3
CODE_SEARCH_NOTE = ("search_procedures was not called before your report, so the system has now called it with the "
                    "question; its results are above. Write procedure steps only from those passages, or say in "
                    "not_available that no applicable procedure was found.")
F4_NOTE = ("search_procedures was not called before your report, so the chunk_ids your procedure steps cite are "
           "invalid. The system has now called search_procedures with the question; its results are above. Write "
           "procedure steps only from those passages and cite their chunk_ids, or say in not_available that no "
           "applicable procedure was found.")
RETRY_KEYS_NOTE = "Return the full report with all keys: observed_facts, applicable_procedure, interpretation, not_available."
# v1.9 G3: more report attempts, sampled retries (Qwen3-4B-Instruct-2507 model card values)
G3_MAX_REPORT_ATTEMPTS = 3
G3_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
G3_SEEDS = {2: 1, 3: 2}
# v1.9 G5: the report's JSON schema as the Ollama format
# v1.9 smoke fix: pydantic lists no field with a default as required, so the plain ModelReport schema let the
# constrained decoder stop after observed_facts; the four model sections (MODEL_KEYS) are required here.
REPORT_SCHEMA = {**ModelReport.model_json_schema(), "required": list(MODEL_KEYS)}
# v1.9 G2: planning step
PLAN_MAX_WORDS = 12
PLAN_SCHEMA = {"type": "object",
               "properties": {"needs_procedure": {"type": "boolean"}, "query": {"type": "string"}},
               "required": ["needs_procedure", "query"]}
PLAN_INSTRUCTION = ("You plan the answer of a traffic incident assistant. Decide whether answering the question needs "
                    "passages from the traffic incident management procedure library (what operators or responders "
                    "should do, or what the procedures say). Return only JSON: {\"needs_procedure\": true or false, "
                    "\"query\": \"<a short search query for the procedure library, at most 12 words, without event "
                    "ids>\"}. Use an empty query when no procedure is needed.")
REPORT_INSTRUCTION = ("Now write the final answer as ONE JSON object with exactly these keys, and nothing else "
                      "(no text before or after it):\n" + SCHEMA_HINT + "\nThe values in angle brackets are "
                      "placeholders, not IDs: use only event_ids and chunk_ids that the tools returned above. "
                      "A list stays empty ([]) when the tools returned nothing for it. "
                      "Use only facts from the tool results above. Every fact lists the event_ids it comes from; every "
                      "procedure sentence lists the chunk_ids it comes from. Write procedure steps only from passages "
                      "returned by search_procedures in this run. If none were returned, leave applicable_procedure "
                      "empty. Every procedure step has a quote: a sentence or span of at least 8 words copied word for "
                      "word from a passage it cites, that supports the step. If no such sentence exists in the "
                      "passage, leave the step out. If you state a collision type whose collision_type_status is not \"observed\", write it "
                      "as '<type> (not confirmed: <reason>)'. Put anything asked for "
                      "that is absent or unknown in the tool results (for example a value marked not_predicted or "
                      "not_confirmed) in not_available, with the reason. The event statuses, confidences, collision "
                      "types, rollover values and zone counts are added to the report automatically from the tool "
                      "results; do not write them as separate keys. Do not restate values that are added automatically "
                      "(status, confidence, times, location, zone counts); refer to them only if needed. The system "
                      "stores no clock time or date; only time from the start of the video clip.")
# Arms v1 (Arm 1, retrieval=False; results/assistant/arms_rule_v1.txt and run_log_arms_rule_v1.txt, I2): the report
# instruction with only its retrieval instructions replaced by the rule's sentence (the same sentence as in
# prompts/assistant_system_v1_8_arm1.txt); every other sentence is REPORT_INSTRUCTION's.
NO_RETRIEVAL_SENTENCE = ("No procedure library is available. You may write procedure steps from general knowledge; "
                         "leave chunk_ids and quote empty.")


def _no_retrieval_instruction(text: str) -> str:
    reps = [(SCHEMA_HINT, SCHEMA_HINT_NO_RETRIEVAL),
            ("use only event_ids and chunk_ids that the tools returned above.",
             "use only event_ids that the tools returned above."),
            ("Every fact lists the event_ids it comes from; every procedure sentence lists the chunk_ids it comes "
             "from.", "Every fact lists the event_ids it comes from."),
            ("Write procedure steps only from passages returned by search_procedures in this run. If none were "
             "returned, leave applicable_procedure empty. Every procedure step has a quote: a sentence or span of at "
             "least 8 words copied word for word from a passage it cites, that supports the step. If no such sentence "
             "exists in the passage, leave the step out.", NO_RETRIEVAL_SENTENCE)]
    for old, new in reps:
        if text.count(old) != 1:
            raise ValueError(f"REPORT_INSTRUCTION changed; cannot replace {old[:40]!r}")
        text = text.replace(old, new)
    return text


REPORT_INSTRUCTION_NO_RETRIEVAL = _no_retrieval_instruction(REPORT_INSTRUCTION)


class State(TypedDict, total=False):
    question: str
    question_id: Optional[str]  # v1.4: copied into the quote repair records
    messages: list
    rounds: int
    report_attempts: int
    trace: list
    report: Optional[dict]
    problems: list
    final_valid: bool
    ignored_keys: list
    plan_query: Optional[str]  # v1.9 G2: the cleaned plan query (None without a plan or with an empty query)


def _usage(resp) -> dict:
    m = getattr(resp, "response_metadata", None) or {}
    return {"eval_count": m.get("eval_count"), "prompt_eval_count": m.get("prompt_eval_count"),
            "done_reason": m.get("done_reason")}


_TOKENIZER = None


def token_counter(text: str) -> int:
    """v1.6: Qwen3-4B tokens of text (tokenizer.json at the pinned revision, from the local Hugging Face cache only;
    no special tokens added). Loaded once, on first use."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        cfg = json.loads(MODELS_CONFIG.read_text(encoding="utf-8"))["tokenizer_for_chunking"]
        _TOKENIZER = Tokenizer.from_file(hf_hub_download(cfg["model_id"], "tokenizer.json", revision=cfg["revision"],
                                                         local_files_only=True))
    return len(_TOKENIZER.encode(text, add_special_tokens=False).ids) if text else 0


def call_facts(resp, count_tokens: Callable[[str], int], num_ctx: int = NUM_CTX,
               num_predict: int = NUM_PREDICT) -> dict:
    """v1.6: what the trace records for one model or report call (besides content and latency).
    v1.8: num_predict is the one sent for the model; prompt_plus_eval and over_num_ctx (prompt + eval > num_ctx)."""
    u = _usage(resp)
    content = resp.content or ""
    before, after = split_think(content)
    p, e = u["prompt_eval_count"], u["eval_count"]
    return {**u, "context_check": {"prompt_tokens": p, "num_predict": num_predict, "num_ctx": num_ctx,
                                   "prompt_plus_num_predict": None if p is None else p + num_predict,
                                   "within_num_ctx": None if p is None else p + num_predict <= num_ctx},
            "prompt_plus_eval": None if p is None or e is None else p + e,
            "over_num_ctx": None if p is None or e is None else p + e > num_ctx,
            "cut_at_length": u["done_reason"] == "length" or u["eval_count"] == num_predict,
            "reply_parts": {"before_think_chars": len(before), "before_think_tokens": count_tokens(before),
                            "after_think_chars": len(after), "after_think_tokens": count_tokens(after),
                            "has_think_close": "</think>" in content}}


def _history_copy(resp: AIMessage) -> AIMessage:
    """The reply as kept in the history: leaked reasoning removed, tool calls kept."""
    return AIMessage(content=strip_think(resp.content or ""), tool_calls=resp.tool_calls or [], id=resp.id)


def build_graph(llm, client: EventServiceClient, design: str = "B2", count_tokens: Optional[Callable[[str], int]] = None,
                num_ctx: int = NUM_CTX, num_predict: int = NUM_PREDICT, flags: Optional[dict] = None,
                call_options: Optional[dict] = None, retrieval: bool = True,
                search_mode: str = "hybrid", history_strip: bool = False):
    """llm: a chat model with .bind_tools(tools) and .invoke(messages) (ChatOllama, or a fake one in tests).
    count_tokens: token counter for the reply_parts records (default token_counter, Qwen3-4B).
    v1.8: num_predict (the value sent to the model; used by context_check and cut_at_length); flags: FLAGS updated
    with the given values.
    v1.11: call_options: None = every call as before; a dict = the Ollama options of every plan, model and report
    call (recorded as "options_sent").
    Arms v1: retrieval=False (Arm 1) = no search_procedures tool, REPORT_INSTRUCTION_NO_RETRIEVAL, the no-retrieval
    validator (report.assemble(retrieval=False)) and no code search; refused with F4 or G2 (they search).
    Arms v1 Arm 3: search_mode="fts" = every search_procedures request (model and code) is the full-text search alone.
    v1.12: history_strip=True = replies without </think> are kept in the history with an empty content (T2)."""
    count = count_tokens or token_counter
    flags = {**FLAGS, **(flags or {})}
    if call_options is not None and (flags.get(G3) or flags.get(H1)):
        raise ValueError("call_options cannot be combined with G3 or H1 (they set the report options)")
    if not retrieval and (flags.get(F4) or flags.get(G2)):
        raise ValueError("retrieval=False cannot be combined with F4 or G2 (they call search_procedures)")
    if search_mode != "hybrid" and not retrieval:
        raise ValueError("search_mode is only used with retrieval (Arm 3); Arm 1 has no search")
    report_instruction = REPORT_INSTRUCTION if retrieval else REPORT_INSTRUCTION_NO_RETRIEVAL  # arms v1
    opt_kw = {"options": dict(call_options)} if call_options is not None else {}  # v1.11

    def sent(rec: dict) -> dict:
        """v1.11: the options sent with this call (only when call_options is given)."""
        if call_options is not None:
            rec["options_sent"] = dict(call_options)
        return rec
    tools = [t for t in make_tools(client, design, search_mode=search_mode)  # arms v1 Arm 3: the search mode
             if retrieval or t.name != "search_procedures"]  # arms v1
    tmap = {t.name: t for t in tools}
    llm_tools = llm.bind_tools(tools)

    def keep(resp, rec: dict) -> AIMessage:
        """The history copy of a reply (_history_copy); v1.12 history_strip: a reply without </think> keeps an empty
        content and its record gets history_strip_tokens (the tokens removed)."""
        copy = _history_copy(resp)
        if history_strip and copy.content and "</think>" not in (resp.content or ""):
            rec["history_strip_tokens"] = count(copy.content)
            return AIMessage(content="", tool_calls=copy.tool_calls, id=copy.id)
        if history_strip:
            rec["history_strip_tokens"] = 0
        return copy

    def removed_so_far(s: State) -> dict:
        """v1.12 history_strip: tokens removed from the earlier assistant messages of this call (none otherwise)."""
        if not history_strip:
            return {}
        return {"history_tokens_removed": sum(t.get("history_strip_tokens", 0) for t in s["trace"])}

    def with_loop(rec: dict) -> dict:
        """v1.10 H3 (measurement only): a reply with done_reason "length" gets its loop record."""
        if flags.get(H3) and rec.get("done_reason") == "length":
            rec["loop"] = loop_diagnosis(rec.get("content") or "")
        return rec

    def run_tool(s: State, name: str, args: dict, prefetch: bool = False, code_search: Optional[str] = None,
                 plan_search: bool = False):
        t0 = time.perf_counter()
        fn = tmap.get(name)
        try:
            out = fn.invoke(args) if fn else {"error": f"unknown tool {name}"}
        except Exception as e:  # noqa: BLE001
            out = {"error": f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"}
        rec = {"kind": "tool", "round": s["rounds"], "name": name, "args": args,
               "latency_s": time.perf_counter() - t0, "result": out}
        if name == "search_procedures":  # v1.3: the k the model asked for and the k the search used
            rec["k_requested"] = (args or {}).get("k")
            if search_mode != "hybrid":  # arms v1 Arm 3 (default records unchanged)
                rec["search_mode"] = search_mode
            try:
                rec["k_used"] = search_k(rec["k_requested"])
            except (TypeError, ValueError):
                rec["k_used"] = None  # the tool call itself failed on this k (see result)
        if prefetch:
            rec["prefetch"] = True
        if code_search:  # v1.5: called by the code after a missing search_procedures call, not by the model
            rec["code_search"] = True
            rec["code_search_reason"] = code_search  # v1.8: "search_not_called" or "invalid_chunk_without_search"
        if plan_search:  # v1.9 G2: called by the code with the query of the planning step
            rec["plan_search"] = True
        s["trace"].append(rec)
        return out

    def prefetch_node(s: State) -> State:
        events, zones = named_ids(s.get("question", ""))
        calls = ([("get_event", {"event_id": e}) for e in events]
                 + [("get_zone_summary", {"zone": z}) for z in zones])
        if not calls:
            return {"trace": s["trace"]}
        tcs = [{"name": n, "args": a, "id": f"prefetch_{i}"} for i, (n, a) in enumerate(calls)]
        msgs = list(s["messages"]) + [AIMessage(content="", tool_calls=tcs)]
        for c in tcs:
            out = run_tool(s, c["name"], c["args"], prefetch=True)
            msgs.append(ToolMessage(json.dumps(out, default=str), tool_call_id=c["id"], name=c["name"]))
        return {"messages": msgs, "trace": s["trace"]}

    def plan_node(s: State) -> State:
        """v1.9 G2: one model call (no tools) with the question and the prefetched results; JSON plan (PLAN_SCHEMA as
        the format); a search_procedures call by the code with the plan query when the plan needs a procedure."""
        question = s.get("question", "")
        fetched = [{"tool": t["name"], "args": t["args"], "result": t["result"]} for t in s["trace"]
                   if t["kind"] == "tool" and t.get("prefetch")]
        msgs = [SystemMessage(PLAN_INSTRUCTION),
                HumanMessage(f"Question: {question}\n\nTool results already fetched for the IDs named in the question: "
                             + (json.dumps(fetched, default=str) if fetched else "none"))]
        t0 = time.perf_counter()
        resp = llm.invoke(msgs, format=PLAN_SCHEMA, **opt_kw)
        dt = time.perf_counter() - t0
        plan = {"needs_procedure": None, "query_raw": None, "query": None, "error": None}
        try:
            raw = json.loads(strip_think(resp.content or ""))
            if not isinstance(raw, dict):
                raise ValueError("the plan is not a JSON object")
            plan["needs_procedure"] = raw.get("needs_procedure") is True
            plan["query_raw"] = raw.get("query") if isinstance(raw.get("query"), str) else None
            words = EVENT_ID_RE.sub(" ", plan["query_raw"] or "").split()
            plan["query"] = " ".join(words[:PLAN_MAX_WORDS]) or None
        except ValueError as e:  # json.JSONDecodeError is a ValueError
            plan["error"] = f"{type(e).__name__}: {e}"
        s["trace"].append(sent(with_loop({"kind": "plan", "latency_s": dt, "content": resp.content, "plan": plan,
                                          **call_facts(resp, count, num_ctx, num_predict)})))
        msgs_out = list(s["messages"])
        if plan["needs_procedure"] and plan["query"]:
            call = {"name": "search_procedures", "args": {"query": plan["query"], "k": CODE_SEARCH_K},
                    "id": "plan_search_0"}
            out = run_tool(s, call["name"], call["args"], plan_search=True)
            msgs_out += [AIMessage(content="", tool_calls=[call]),
                         ToolMessage(json.dumps(out, default=str), tool_call_id=call["id"], name=call["name"])]
        return {"messages": msgs_out, "trace": s["trace"], "plan_query": plan["query"]}

    def model_node(s: State) -> State:
        t0 = time.perf_counter()
        removed = removed_so_far(s)  # v1.12 (empty unless history_strip)
        resp = llm_tools.invoke(s["messages"], **opt_kw) if opt_kw else llm_tools.invoke(s["messages"])
        dt = time.perf_counter() - t0
        calls = [{"name": c["name"], "args": c["args"], "id": c.get("id")} for c in (resp.tool_calls or [])]
        rec = sent(with_loop({"kind": "model", "round": s["rounds"] + 1, "latency_s": dt,
                              "content": resp.content, "tool_calls": calls,
                              **call_facts(resp, count, num_ctx, num_predict), **removed}))
        copy = keep(resp, rec)
        s["trace"].append(rec)
        return {"messages": s["messages"] + [copy], "rounds": s["rounds"] + 1, "trace": s["trace"]}

    def tools_node(s: State) -> State:
        last = s["messages"][-1]
        msgs = list(s["messages"])
        for c in last.tool_calls:
            out = run_tool(s, c["name"], c["args"])
            msgs.append(ToolMessage(json.dumps(out, default=str), tool_call_id=c.get("id") or c["name"], name=c["name"]))
        return {"messages": msgs, "trace": s["trace"]}

    def report_node(s: State) -> State:
        msgs = list(s["messages"])
        if s.get("problems"):
            shown = list(s["problems"])
            reason = None
            if SEARCH_NOT_CALLED in shown:  # v1.5: the code searches with the question before the retry
                reason = "search_not_called"
            elif (flags.get(F4) and not RunEvidence(s["trace"]).search_called
                  and any(_strs(p.get("chunk_ids")) for p in _items(s.get("report") or {}, "applicable_procedure"))):
                reason = "invalid_chunk_without_search"  # v1.8 F4: steps cite chunk_ids but nothing was searched
            if reason and retrieval:  # arms v1: never a code search without retrieval
                query = s.get("question", "")
                if reason == "invalid_chunk_without_search" and flags.get(G2) and s.get("plan_query"):
                    query = s["plan_query"]  # v1.9 G2: F4 searches with the plan query when there is one
                call = {"name": "search_procedures", "args": {"query": query, "k": CODE_SEARCH_K},
                        "id": "code_search_0"}
                out = run_tool(s, call["name"], call["args"], code_search=reason)
                msgs += [AIMessage(content="", tool_calls=[call]),
                         ToolMessage(json.dumps(out, default=str), tool_call_id=call["id"], name=call["name"])]
                if reason == "search_not_called":
                    shown = [p for p in shown if p != SEARCH_NOT_CALLED] + [CODE_SEARCH_NOTE]
                else:
                    shown = shown + [F4_NOTE]
            msgs.append(HumanMessage("Your JSON report was rejected for these reasons:\n- " + "\n- ".join(shown)
                                     + "\nReturn a corrected JSON report, and nothing else. " + RETRY_KEYS_NOTE))
        else:
            msgs.append(HumanMessage(report_instruction))
        n = s.get("report_attempts", 0) + 1
        kw = {}
        if flags.get(G5):  # v1.9 G5: the report schema as the Ollama format
            kw["format"] = REPORT_SCHEMA
        if flags.get(G3) and n in G3_SEEDS:  # v1.9 G3: sampled retries (attempts 2 and 3)
            kw["options"] = {"num_ctx": num_ctx, "num_predict": num_predict, **G3_SAMPLING, "seed": G3_SEEDS[n]}
        if flags.get(H1):  # v1.10 H1: presence penalty on every report call (options replace the whole dict)
            base = kw.get("options") or {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0, "seed": 0}
            kw["options"] = {**base, "presence_penalty": H1_PRESENCE_PENALTY}
        kw.update(opt_kw)  # v1.11: call_options on every report attempt (never together with G3 or H1)
        removed = removed_so_far(s)  # v1.12 (empty unless history_strip)
        t0 = time.perf_counter()
        resp = llm.invoke(msgs, **kw) if kw else llm.invoke(msgs)  # all G flags off: the v1.8 call
        dt = time.perf_counter() - t0
        facts = call_facts(resp, count, num_ctx, num_predict)
        rec = {"kind": "report", "attempt": n, "latency_s": dt, "content": resp.content, **facts, **removed}
        if kw:
            rec["sampling"] = kw.get("options") or {"temperature": 0, "seed": 0}
            rec["format_schema"] = "format" in kw
        rec = sent(with_loop(rec))
        copy = keep(resp, rec)  # v1.12: the history copy (and history_strip_tokens when history_strip)
        s["trace"].append(rec)
        t0 = time.perf_counter()
        previous = (s.get("report"), s.get("problems") or []) if n > 1 else None
        rep, problems, ignored, kept, repairs, changes = assemble(resp.content or "", s.get("question", ""),
                                                                  RunEvidence(s["trace"]), previous=previous,
                                                                  question_id=s.get("question_id"), flags=flags,
                                                                  retrieval=retrieval)
        if facts["cut_at_length"]:  # v1.6: a reply cut at num_predict is never accepted
            problems = [LENGTH_CUT_PROBLEM] + [p for p in problems if p != LENGTH_CUT_PROBLEM]
        s["trace"].append({**({} if retrieval else {"retrieval": False}),  # arms v1: only on Arm 1 records
                           "kind": "validate", "attempt": n, "latency_s": time.perf_counter() - t0,
                           "problems": problems, "ignored_model_keys": ignored, "kept_from_previous_attempt": kept,
                           "quote_repairs": repairs, "retry_steps_only": changes["retry_steps_only"],
                           "code_filled_event_ids": changes["code_filled_event_ids"],
                           "chunk_reattribution": changes["chunk_reattribution"],
                           "short_whole_unit_quotes": changes["short_whole_unit_quotes"],
                           "quote_selection": changes["quote_selection"],
                           "flags": dict(flags), "cut_at_length": facts["cut_at_length"]})
        return {"messages": msgs + [copy], "report_attempts": n, "trace": s["trace"],
                "report": rep, "problems": problems, "final_valid": rep is not None and not problems,
                "ignored_keys": ignored}

    def after_model(s: State) -> str:
        return "tools" if s["messages"][-1].tool_calls else "report"

    def after_tools(s: State) -> str:
        return "model" if s["rounds"] < MAX_ROUNDS else "report"

    max_attempts = G3_MAX_REPORT_ATTEMPTS if flags.get(G3) else MAX_REPORT_ATTEMPTS  # v1.9 G3

    def after_report(s: State) -> str:
        return "report" if s.get("problems") and s["report_attempts"] < max_attempts else END

    g = StateGraph(State)
    g.add_node("prefetch", prefetch_node)
    g.add_node("model", model_node)
    g.add_node("tools", tools_node)
    g.add_node("report", report_node)
    g.add_edge(START, "prefetch")
    if flags.get(G2):  # v1.9 G2: prefetch -> plan -> model
        g.add_node("plan", plan_node)
        g.add_edge("prefetch", "plan")
        g.add_edge("plan", "model")
    else:
        g.add_edge("prefetch", "model")
    g.add_conditional_edges("model", after_model, {"tools": "tools", "report": "report"})
    g.add_conditional_edges("tools", after_tools, {"model": "model", "report": "report"})
    g.add_conditional_edges("report", after_report, {"report": "report", END: END})
    return g.compile()


def run(graph, question: str, system_prompt: Optional[str] = None, question_id: Optional[str] = None) -> dict[str, Any]:
    system_prompt = system_prompt or PROMPT_FILE.read_text(encoding="utf-8")
    t0 = time.perf_counter()
    out = graph.invoke({"question": question, "question_id": question_id, "messages": [SystemMessage(system_prompt), HumanMessage(question)],
                        "rounds": 0, "report_attempts": 0, "trace": [], "report": None, "problems": [],
                        "final_valid": False},
                       {"recursion_limit": 40})
    tr = out["trace"]
    valid = bool(out.get("final_valid", False))
    problems = out.get("problems", [])
    report = out.get("report") if valid else None
    return {"question": question, "valid": valid, "report": report,
            "answer": report if valid else {"failure": FAILURE_MESSAGE, "problems": problems},
            "rejected_report": None if valid else out.get("report"), "problems": problems,
            "report_attempts": out.get("report_attempts", 0),
            "attempt_succeeded": out.get("report_attempts", 0) if valid else None,  # v1.9: the valid attempt
            "rounds": out.get("rounds", 0), "latency_s": time.perf_counter() - t0,
            # v1.9: the G2 plan call is counted with the model and report calls (no plan record when G2 is off)
            "output_tokens": sum((x.get("eval_count") or 0) for x in tr if x["kind"] in ("model", "report", "plan")),
            "max_prompt_tokens": max([(x.get("prompt_eval_count") or 0) for x in tr
                                      if x["kind"] in ("model", "report", "plan")] or [0]),
            "trace": tr}


def make_llm(model: str, num_ctx: int = NUM_CTX, api_ollama: str = "http://localhost:11434",
             num_predict: int = NUM_PREDICT, think: Optional[bool] = False):
    """ChatOllama with the build settings. Thinking is switched off (reasoning=False) for models that support
    thinking; for a model without the thinking capability the parameter is left unset (it has nothing to switch).
    v1.6: num_predict = NUM_PREDICT caps every reply.
    v1.8: num_predict and think per model (runner MODELS); think=False is sent only with the thinking capability,
    think=None never sends it."""
    import httpx
    from langchain_ollama import ChatOllama
    caps = httpx.post(f"{api_ollama}/api/show", json={"model": model}, timeout=30).json().get("capabilities", [])
    kw = {"reasoning": think} if think is not None and "thinking" in caps else {}
    return ChatOllama(model=model, temperature=0, seed=0, num_ctx=num_ctx, num_predict=num_predict, keep_alive="15m",
                      base_url=api_ollama, **kw)
