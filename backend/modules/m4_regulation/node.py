"""模組 ④ 法規檢查：graph 的一站。

逐項（情境 1、2＝③ 的每項技術；情境 3＝① 收集的預計技術）由法規 agent 查法規 wiki，
只有讀過的原文段落轉成 Source（不讓 LLM 自己寫出處）。交出前由 ⑥ 的 check_regulation_sources() 檢查：
不通過的項目附上原因退回 agent 重新確認 1 次，仍不通過標「沒有來源支持」。

需要業者回答才能判斷時（各項的 questions），分成三站、最多釐清 M4_CLARIFY_ROUNDS 輪：
  node（第一次判斷，合併問題）→ ask_node（逐題 interrupt 問業者）→ recheck_node（帶著回答重新判斷；
  還有沒問過的問題且沒到輪數上限，就合併好交回 ask_node 問下一輪）
ask_node 恢復時會從頭重跑到 interrupt，所以它不呼叫 LLM；問題在 node／recheck_node 就合併好存進工單。
"""
import asyncio
import dataclasses
import logging
import re
from datetime import date

from langgraph.types import interrupt
from pydantic_ai.messages import ModelMessagesTypeAdapter

from core import industry_codes, process_codes, progress, waste_codes
from core.contracts import RegulationCheckResult, RegulationFinding, Source
from modules.m4_regulation.agents import question_agent, regulation_agent
from modules.m4_regulation.config import M4_UNKNOWN_WORDS, settings
from modules.m4_regulation.schemas import M4Deps, RegulationQuery
from modules.m4_regulation.wiki import Wiki, get_wiki
from modules.m6_grounding.regulation import check_regulation_sources
from orchestrator.state import PipelineState


def queries(state: PipelineState) -> list[RegulationQuery]:
    props = {w.waste_code: w.properties for w in state["required_info"].wastes}

    def query(code: str, tech: str, use: str) -> RegulationQuery:
        return RegulationQuery(
            waste_code=code, waste_name=waste_codes.name_for(code) or "", properties=props.get(code),
            industry_name=industry_codes.name_for(state["industry_code"]) or state["industry_code"],
            process_name=process_codes.name_for(state["process_code"]) or state["process_code"],
            tech_name=tech, product_use=use, user_role=state.get("user_role", "factory"))

    if state.get("scenario") == 3:
        return [query(code, p.planned_tech, p.product_use) for code, p in (state.get("reuse_plans") or {}).items()]
    tf = state.get("tech_feasibility")
    return [query(r.waste_code, c.tech_name, c.application) for r in (tf.results if tf else []) for c in r.candidates]


# 提示詞中的角色說明；各角色優先查的事寫在 sop/regulation.md「依角色調整查閱重點」
ROLE_TEXT = {"factory": "工廠（廢棄物產源）", "reuse_org": "再利用機構"}


def _prompt(q: RegulationQuery, reason: str | None) -> str:
    text = "\n".join([
        f"使用者角色：{ROLE_TEXT[q.user_role]}",
        "",
        "[檢查項目]",
        f"- 廢棄物：{q.waste_code} {q.waste_name}",
        f"- 已知性質：{q.properties or '（無資料）'}",
        f"- 行業別：{q.industry_name}",
        f"- 製程：{q.process_name}",
        f"- 再利用技術：{q.tech_name}",
        f"- 再利用產品用途：{q.product_use}",
        f"- 今天日期：{date.today().isoformat()}（判斷條文是否已施行用）",
        "",
        "[任務]\n依操作手冊查閱法規 wiki，整理這項再利用方式的法規重點，並在 cited_refs 列出讀過的原文連結。",
    ])
    if q.clarify:
        text += f"\n\n[業者對釐清問題的回答]\n{q.clarify}\n- 依這些回答重新判斷；回答「不知道」的問題，維持依已知資訊判斷並留在 questions。"
    if reason:
        text += f"\n\n[退回：模組 ⑥ 來源確認不通過]\n- 原因：{reason}\n- 這次一定要用 read_raw 讀原文核對，cited_refs 只列讀過的原文連結。"
    return text


async def _assess(q: RegulationQuery, wiki: Wiki, reason: str | None = None
                  ) -> tuple[RegulationFinding, str | None, dict]:
    """一次檢查。回傳（結果, 錯誤訊息, 過程紀錄）；agent 失敗時標「依據不足」，⑥ 會判不通過。
    過程紀錄＝這次的退回理由、與 agent 的完整對話（提示詞、工具呼叫與回傳、輸出）、讀過的原文，寫進 trace.json。"""
    base = {"waste_code": q.waste_code, "tech_name": q.tech_name, "product_use": q.product_use}
    deps = M4Deps(wiki=wiki)
    record: dict = {"reason": reason, "messages": [], "read": [], "error": None}
    try:
        result = await asyncio.wait_for(
            regulation_agent.run(_prompt(q, reason), deps=deps,
                                 model_settings={"timeout": settings.M4_ATTEMPT_TIMEOUT_SEC}),
            timeout=settings.M4_ITEM_TIMEOUT_SEC)
    except Exception as exc:
        logging.exception("m4 agent failed (code=%s, tech=%s)", q.waste_code, q.tech_name)
        record.update(read=list(deps.read), error=f"{type(exc).__name__}: {exc}")
        unknown = {k: "未查到" for k in ("authority", "applicable_item", "procedure", "effective")}
        return (RegulationFinding(**base, verdict="依據不足", reasons=[f"法規檢查失敗（{type(exc).__name__}）"], **unknown),
                f"模組 4：{q.waste_code} 的「{q.tech_name}」法規檢查失敗（{type(exc).__name__}）", record)
    record.update(messages=ModelMessagesTypeAdapter.dump_python(result.all_messages(), mode="json"),
                  read=list(deps.read))
    refs: list[str] = []
    for cited in result.output.cited_refs:
        found = wiki.raw(cited)
        if found and found[0] in deps.read:
            if found[0] not in refs:
                refs.append(found[0])
        else:
            logging.warning("m4 dropped citation not read in this run: %s", cited)
    sources = [Source(source_type="regulation", reference=r, excerpt=deps.read[r][:200]) for r in refs]
    out = result.output.model_dump(exclude={"cited_refs"})
    return RegulationFinding(**base, **out, sources=sources), None, record


async def _check(q: RegulationQuery, wiki: Wiki, known: set[str], gate: asyncio.Semaphore, label: str = ""):
    async with gate:
        progress.report(f"查閱法規：{label}（{q.tech_name}）")
        trace = {"waste_code": q.waste_code, "tech_name": q.tech_name, "product_use": q.product_use, "attempts": []}
        finding, error, record = await _assess(q, wiki)
        trace["attempts"].append(record)
        errors = [error] if error else []
        reason = error or check_regulation_sources(finding, known)
        if reason is None:
            return finding.model_copy(update={"grounding": "通過"}), errors, trace
        finding, error, record = await _assess(q, wiki, reason)
        trace["attempts"].append(record)
        errors += [error] if error else []
        reason = error or check_regulation_sources(finding, known)
        status = "退回後通過" if reason is None else "沒有來源支持"
        return finding.model_copy(update={"grounding": status, "grounding_reason": reason}), errors, trace


async def _check_all(state: PipelineState, qs: list[RegulationQuery], trace_key: str = "m4") -> tuple[dict, list[str]]:
    """逐項檢查（平行，最多 M4_CONCURRENCY 項同時）。回傳（regulation 與 trace 的更新, 這次的錯誤）；
    錯誤由呼叫的站決定要不要放進工單（有重新判斷時，第一次判斷的錯誤不再顯示）。"""
    wiki = get_wiki()
    known, gate = wiki.known_refs(), asyncio.Semaphore(settings.M4_CONCURRENCY)
    done = await asyncio.gather(*(_check(q, wiki, known, gate, f"第 {k}／{len(qs)} 項") for k, q in enumerate(qs, 1)))
    update: dict = {"regulation": RegulationCheckResult(findings=[f for f, _, _ in done]),
                    "trace": {**(state.get("trace") or {}), trace_key: [t for _, _, t in done]}}
    return update, [e for _, es, _ in done for e in es]


def _with_errors(state: PipelineState, update: dict, errors: list[str]) -> dict:
    return {**update, "errors": [*(state.get("errors") or []), *errors]} if errors else update


async def _merge_questions(questions: list[str], asked: list[str] = ()) -> list[str]:
    """完全相同的先去重複（也去掉前幾輪問過的）；還有 2 題以上，或有問過的題目時，交給 question_agent 合併語意重複的。
    有問過的題目時只剩 1 題也要交：答「不知道」的題目重新判斷後常換句話留下，逐字比對抓不到。失敗就取前幾題。"""
    unique = [q for q in dict.fromkeys(q.strip() for q in questions if q.strip()) if q not in set(asked)]
    if not unique or (len(unique) == 1 and not asked):
        return unique
    prompt = (f"[各項提出的問題]\n" + "\n".join(f"- {q}" for q in unique)
              + f"\n\n[上限]\n最多 {settings.M4_MAX_QUESTIONS} 題")
    if asked:
        prompt += "\n\n[前幾輪已問過，意思相同的不要再問]\n" + "\n".join(f"- {q}" for q in asked)
    try:
        result = await asyncio.wait_for(question_agent.run(prompt), settings.M4_QUESTION_TIMEOUT_SEC)
        # 合併 agent 原樣抄回問過的題目時也濾掉；第 1 輪沒有問過的題目，回空清單不合理，照用原本的問題
        merged = [q.strip() for q in result.output.questions if q.strip() and q.strip() not in set(asked)]
        if not merged and not asked:
            merged = unique
    except Exception:
        logging.warning("m4 question merge failed; using the first questions", exc_info=True)
        merged = unique
    return merged[:settings.M4_MAX_QUESTIONS]


async def node(state: PipelineState) -> dict:
    """第一次判斷。有待確認的問題就存進 m4_clarify（交給 ask_node），這時 ④ 還沒完成、不回傳 regulation。"""
    with progress.bind("m4"):
        update, errors = await _check_all(state, queries(state))
        questions = await _merge_questions([q for f in update["regulation"].findings for q in f.questions])
    if not questions:
        return _with_errors(state, update, errors)
    first = update.pop("regulation")
    # 這次判斷的錯誤先存著：這一輪全部回答不知道（保留這次判斷）才放進工單
    return {**update, "m4_clarify": {"round": 1, "questions": questions, "answers": [], "history": [], "asked": [],
                                     "first": first, "keep": first, "errors": errors}}


def needs_answer(state: PipelineState) -> bool:
    clarify = state.get("m4_clarify")
    return bool(clarify) and len(clarify["answers"]) < len(clarify["questions"])


def ask_node(state: PipelineState) -> dict:
    """問一題（一次 interrupt）。恢復時從這裡重跑，interrupt 之前不呼叫 LLM。"""
    clarify = state["m4_clarify"]
    k, n = len(clarify["answers"]) + 1, len(clarify["questions"])
    head = "法規風險確認需要釐清（" if clarify.get("round", 1) == 1 else f"法規風險確認還需要釐清（第 {clarify['round']} 輪，"
    answer = interrupt({"phase": "clarify", "stage": "clarifying",
                        "reply": f"{head}第 {k}／{n} 題）：{clarify['questions'][k - 1]}"})
    text = (answer or {}).get("text", "") if isinstance(answer, dict) else str(answer or "")
    return {"m4_clarify": {**clarify, "answers": [*clarify["answers"], text.strip()]}}


def is_unknown(text: str) -> bool:
    """去掉空白與標點後完全等於 M4_UNKNOWN_WORDS 之一（或沒回答）才算不知道；「應該不是，但不確定」不算。"""
    core = re.sub(r"[\s\W_]+", "", text or "")
    return core == "" or core in M4_UNKNOWN_WORDS


async def recheck_node(state: PipelineState) -> dict:
    """帶著所有輪的回答重新判斷所有項目。這一輪全部不知道就保留上一次的結果並結束；
    還沒到 M4_CLARIFY_ROUNDS 輪、又有沒問過的問題，就交回 ask_node 問下一輪（這時 ④ 還沒完成，不回傳 regulation）。"""
    clarify = state["m4_clarify"]
    k = clarify.get("round", 1)
    history = [*clarify.get("history", []), {"round": k, "questions": clarify["questions"], "answers": clarify["answers"]}]
    if all(is_unknown(a) for a in clarify["answers"]):
        # 改成多輪之前存的工單沒有 keep，那時只有一輪，保留的就是第一次判斷
        return _with_errors(state, {"regulation": clarify.get("keep", clarify["first"]), "m4_clarify": {**clarify, "history": history}},
                            clarify.get("errors") or [])
    qa = "\n".join(f"- 問：{q}\n  答：{a}" for h in history for q, a in zip(h["questions"], h["answers"]))
    asked = [*clarify.get("asked", []), *clarify["questions"]]
    with progress.bind("m4"):
        progress.report("依業者的回答重新判斷" if k == 1 else f"依業者的回答重新判斷（第 {k} 輪）")
        # 每輪重新判斷的紀錄另存（m4_recheck、m4_recheck2…），第一次判斷的紀錄留在 m4，可比較釐清前後
        key = "m4_recheck" if k == 1 else f"m4_recheck{k}"
        update, errors = await _check_all(state, [dataclasses.replace(q, clarify=qa) for q in queries(state)], key)
        questions = [] if k >= settings.M4_CLARIFY_ROUNDS else await _merge_questions(
            [q for f in update["regulation"].findings for q in f.questions], asked)
    done = {**clarify, "history": history, "asked": asked}
    if not questions:
        return _with_errors(state, {**update, "m4_clarify": done}, errors)
    keep = update.pop("regulation")
    return {**update, "m4_clarify": {**done, "round": k + 1, "questions": questions, "answers": [], "keep": keep,
                                     "errors": errors}}
