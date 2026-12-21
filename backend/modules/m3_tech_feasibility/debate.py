"""模組 ③ 的辯論子流程；LangGraph 固定流程。

4C（docs/建置紀錄/模組3建置.md F4；CLAUDE.md「多 agent 設計：4C」）：
- Command：只有 manager 決定，且只能從組員提案中挑選（agents._only_from_proposals）；流程由這張圖決定
- Control：只有網路搜尋一個工具；waste 2、tech 2、consultant 2、manager 0 次（M3_SEARCH_QUOTAS，每題共 6 次）；
  ⑥ 退回後的辯論另給新額度 tech 2、consultant 2、waste 0、manager 0（M3_RETURN_SEARCH_QUOTAS）
- Communication：只傳必要的資訊（prompts.build_*_prompt）；完整發言寫進 CodeTrace.transcript；
  ⑥ 退回後的辯論：提案者與 manager 每一輪另加退回段落，waste_agent 不加（只核對事實）
- Coordination：整理事實（第 1 輪）→ 各自提案（第 2 輪，平行）→ 互相質疑（第 3～4 輪，平行）→ manager 挑選（第 5 輪）；
  ⑥ 退回時（finish_debate）沿用第一次的事實，從各自提案起再跑一次，只補沒通過的項目（最多被退回的項數）

比喻：像一場有主持人的會議——先由一人報告現況，兩位專家各自寫提案（看不到對方），
接著輪流互相挑毛病、修改提案兩回合，最後主持人只能從桌上的提案中圈選，不能自己加。
"""
import asyncio
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from core import progress
from core.contracts import Source, TechCandidate
from modules.m3_tech_feasibility.agents import (
    consultant_agent, manager_agent, output_for, run_role, tech_agent, waste_agent,
)
from modules.m3_tech_feasibility.candidates import inference_source, to_candidates
from modules.m3_tech_feasibility.config import settings
from modules.m3_tech_feasibility.prompts import (
    ROLE_PREFIX, build_critique_prompt, build_facts_prompt, build_manager_prompt, build_propose_prompt,
    build_return_block,
)
from modules.m3_tech_feasibility.returns import ReturnRequest, ground_with_return
from modules.m3_tech_feasibility.schemas import (
    CodeTrace, Critique, FactCheck, FactSheet, M3Deps, ManagerDecision, ProposalList, ProposedTech,
    ProposerRound, Removal, RevisedTech, RunStats, WasteInput, dedup_evidence,
)
from modules.m6_grounding.check import GroundingOptions
from tools.web_search import SearchBudget, SearchFn

DEBATE_ROLES = ("waste", "tech", "consultant")


class DebateState(TypedDict, total=False):
    sheet: FactSheet
    board: dict[str, ProposedTech]                 # 提案編號 -> 提案（T… 屬 tech_agent、C… 屬 consultant）
    critiques: list[tuple[str, Critique]]          # 上一輪的質疑 (角色, 質疑)
    round: int                                     # 已完成幾輪質疑
    decision: ManagerDecision
    manager_model: str


def number(proposals: dict[str, list[ProposedTech]]) -> dict[str, ProposedTech]:
    """依角色編號：tech_agent 的提案 T1、T2…，consultant 的 C1、C2…（每人最多 M3_MAX_CANDIDATES 項）。"""
    board: dict[str, ProposedTech] = {}
    for role, prefix in ROLE_PREFIX.items():
        for i, p in enumerate(proposals.get(role, [])[: settings.M3_MAX_CANDIDATES], 1):
            board[f"{prefix}{i}"] = p
    return board


def carry_sources(role: str, revised: list[RevisedTech], board: dict[str, ProposedTech]) -> list[ProposedTech]:
    """質疑輪重寫的提案：based_on 指向自己上一輪的提案時，把原提案的證據合併進來（新的在前、依網址、引句與說法去重）。
    模型重寫完整清單時常常沒把選填的 evidence 抄回去，由程式保證不遺失；指向別人的提案或不存在的編號就不合併。
    最後交給 ④ 時，仍只採用這一題搜尋紀錄中通過過濾的網址（candidates.to_candidate）。"""
    out = []
    for p in revised:
        evidence = list(p.evidence)
        if p.based_on and p.based_on.startswith(ROLE_PREFIX[role]) and p.based_on in board:
            evidence += board[p.based_on].evidence
        out.append(ProposedTech(**p.model_dump(exclude={"based_on", "evidence"}), evidence=dedup_evidence(evidence)))
    return out


NO_REASON = "未說明理由"


def find_removals(role: str, revised: list[RevisedTech], removed: list[Removal],
                  board: dict[str, ProposedTech]) -> list[dict]:
    """這一輪被刪除的提案：自己上一輪的提案中，沒有被任何 based_on 沿用的。
    有寫在 removed 就記那個理由，沒寫就記「未說明理由」（不退件）；based_on 或 removed 指向別人的編號一律不算。"""
    prefix = ROLE_PREFIX[role]
    kept = {p.based_on for p in revised if p.based_on}
    reasons = {r.id: r.reason for r in removed if r.id.startswith(prefix)}
    return [{"id": pid, "application": p.application, "reason": reasons.get(pid) or NO_REASON}
            for pid, p in board.items() if pid.startswith(prefix) and pid not in kept]


def _graph(w: WasteInput, stats: RunStats, trace: CodeTrace, search: SearchFn, *, sheet: FactSheet | None = None,
           extra: str | None = None, budget: SearchBudget | None = None, limit: int | None = None):
    """sheet 有值（⑥ 退回後的辯論）時沿用這份事實、從提案開始，不再整理事實；extra 是每一輪另加的段落（退回段落）；
    budget 有值時用它（退回的新額度，waste 0 次：只在質疑輪核對事實），否則依 M3_SEARCH_QUOTAS 建立；
    limit 是 manager 最多挑幾項（退回時＝被退回的項數），None 時用每代碼上限。"""
    if budget is None:
        budget = SearchBudget({r: settings.M3_SEARCH_QUOTAS[r] for r in DEBATE_ROLES})

    def deps(role: str, allowed: set[str] | None = None) -> M3Deps:
        return M3Deps(role=role, budget=budget, log=trace.log, search=search, allowed_ids=allowed or set())

    # 輪次（發言與失敗紀錄共用）：1 事實、2 提案、3 起質疑、最後 manager
    async def facts(state: DebateState) -> dict:
        progress.report("整理廢棄物資料")
        r = await run_role(waste_agent, build_facts_prompt(w), deps("waste"), stats, role="waste",
                           output_type=output_for("waste", FactSheet), **trace.failure_log(1))
        trace.say(1, "waste", r.output)
        return {"sheet": r.output}

    async def propose(state: DebateState) -> dict:
        progress.report("技術與顧問角色提案")
        prompt = build_propose_prompt(w, state["sheet"], extra)
        tech, cons = await asyncio.gather(
            run_role(tech_agent, prompt, deps("tech"), stats, role="tech", output_type=output_for("tech", ProposalList),
                     **trace.failure_log(2)),
            run_role(consultant_agent, prompt, deps("consultant"), stats, role="consultant",
                     output_type=output_for("consultant", ProposalList), **trace.failure_log(2)),
        )
        trace.say(2, "tech", tech.output)
        trace.say(2, "consultant", cons.output)
        return {"board": number({"tech": tech.output.proposals, "consultant": cons.output.proposals}),
                "critiques": [], "round": 0}

    async def critique(state: DebateState) -> dict:
        n = state["round"] + 1
        progress.report(f"第 {n} 輪質疑")
        args = (w, state["sheet"], state["board"], state["critiques"], n)
        # 退回段落只給提案者：waste_agent 只核對事實，退回段落中「另外提出新技術」的任務和它無關（Communication）
        tech, cons, waste = await asyncio.gather(
            run_role(tech_agent, build_critique_prompt("tech", *args, extra), deps("tech"), stats, role="tech",
                     output_type=output_for("tech", ProposerRound), **trace.failure_log(n + 2)),
            run_role(consultant_agent, build_critique_prompt("consultant", *args, extra), deps("consultant"), stats,
                     role="consultant", output_type=output_for("consultant", ProposerRound), **trace.failure_log(n + 2)),
            run_role(waste_agent, build_critique_prompt("waste", *args), deps("waste"), stats, role="waste",
                     output_type=output_for("waste", FactCheck), **trace.failure_log(n + 2)),
        )
        outputs = (("tech", tech.output), ("consultant", cons.output), ("waste", waste.output))
        for role, out in outputs:
            trace.say(n + 2, role, out)
        board = state["board"]
        for role, out in outputs[:2]:                      # 刪除理由只寫進紀錄，不傳給 manager
            trace.removals += [{"round": n + 2, "role": role, **r}
                               for r in find_removals(role, out.proposals, out.removed, board)]
        return {
            "board": number({"tech": carry_sources("tech", tech.output.proposals, board),
                             "consultant": carry_sources("consultant", cons.output.proposals, board)}),
            "critiques": [(role, c) for role, out in outputs for c in out.critiques],
            "round": n,
        }

    def more_rounds(state: DebateState) -> str:
        return "critique" if state["round"] < settings.M3_DEBATE_ROUNDS else "decide"

    async def decide(state: DebateState) -> dict:
        progress.report("主持人挑選技術")
        prompt = build_manager_prompt(w, state["sheet"], state["board"], state["critiques"], state["round"], extra,
                                      limit)
        r = await run_role(manager_agent, prompt, deps("manager", set(state["board"])), stats, role="manager",
                           **trace.failure_log(settings.M3_DEBATE_ROUNDS + 3))
        trace.say(settings.M3_DEBATE_ROUNDS + 3, "manager", r.output)
        return {"decision": r.output, "manager_model": r.response.model_name}

    g = StateGraph(DebateState)
    for name, fn in (("facts", facts), ("propose", propose), ("critique", critique), ("decide", decide)):
        g.add_node(name, fn)
    if sheet is None:
        g.add_edge(START, "facts")
        g.add_edge("facts", "propose")
    else:
        g.add_edge(START, "propose")
    g.add_edge("propose", "critique")
    g.add_conditional_edges("critique", more_rounds, ["critique", "decide"])
    g.add_edge("decide", END)
    return g.compile()


def _selected(final: DebateState) -> list[ProposedTech]:
    return [final["board"][pid] for pid in final["decision"].selected]


async def run_debate(w: WasteInput, stats: RunStats, trace: CodeTrace, search: SearchFn,
                     grounding: GroundingOptions | None = None) -> list[TechCandidate]:
    """跑一個代碼的辯論；回傳 manager 挑選的技術（來源由程式依搜尋紀錄補上）。"""
    final = await _graph(w, stats, trace, search).ainvoke({"round": 0})
    fallback = inference_source(
        f"模組 3 辯論（manager 模型 {final['manager_model']}）")
    return await finish_debate(w, _selected(final), final["sheet"], fallback, stats, trace, search, grounding)


async def finish_debate(w: WasteInput, props: list[ProposedTech], sheet: FactSheet, fallback: Source,
                        stats: RunStats, trace: CodeTrace, search: SearchFn,
                        grounding: GroundingOptions | None) -> list[TechCandidate]:
    """辯論之後：⑥ 檢查，沒有來源支持的退回一次——沿用第一次的事實（不再整理事實），完整重跑提案 → 質疑 → manager，
    每一輪都附退回段落、搜尋用退回的新額度；manager 挑的全部交回，由 ground_with_return 先擋掉禁用或重複的用途、
    再取前 slots 項（這裡先截的話，禁用的用途會佔掉位置，後面合格的提案就補不上）。
    和辯論分開，方便單獨測試 ⑥ 與退回。"""
    async def propose(req: ReturnRequest, budget: SearchBudget) -> list[ProposedTech]:
        final = await _graph(w, stats, trace, search, sheet=sheet, extra=build_return_block(req),
                             budget=budget, limit=req.slots).ainvoke({"sheet": sheet, "round": 0})
        return _selected(final)

    out = await ground_with_return(w, props, len(props), stats, trace, grounding, propose)
    return to_candidates(out.results, trace.log, fallback)
