"""網路搜尋工具（模組 ③ 用；docs/建置紀錄/模組3建置.md F6）。

比喻：圖書館員幫 agent 找資料，但只從「政府」「期刊」「學術平台」「臺灣法人／基金會」四個書架拿書；禁書區（再利用許可資料網站，
也就是 eval 標準答案的來源）一律不碰。
- 服務：Tavily 搜尋 API，以 httpx 呼叫；金鑰 TAVILY_API_KEY 放 .env
- 網址由程式過濾（is_allowed），不合格的結果在交給 agent 之前就去除
- 次數依角色分配（SearchBudget）；每次查詢的關鍵字、採用與丟掉的網址都寫進 SearchLog
"""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlparse

import httpx

from core import user_keys

TAVILY_URL = "https://api.tavily.com/search"

# 政府網域：主機名稱等於或以「.網域」結尾（使用者 2026-10-14 確認）
GOV_DOMAINS = ("gov.tw", "gov", "gov.uk", "europa.eu", "gov.au", "go.jp", "go.kr", "gc.ca", "gov.sg")
# 期刊網域（要加其他期刊網站時先問使用者）；第二行起：使用者 2026-10-24 依過去 6 次開發集被丟掉的網站加入
JOURNAL_DOMAINS = ("doi.org", "sciencedirect.com", "springer.com", "wiley.com", "mdpi.com", "airitilibrary.com",
                   "tandfonline.com", "frontiersin.org", "nature.com", "acs.org", "rsc.org", "ieee.org", "iop.org",
                   "sagepub.com", "cambridge.org", "iwaponline.com", "ascelibrary.org", "ascelibrary.com", "astm.org",
                   "scielo.org", "scielo.org.za", "scielo.br")
# 學術轉載／索引平台（作者上傳的論文或索引頁；使用者 2026-10-24 加入）
REPOSITORY_DOMAINS = ("academia.edu", "researchgate.net", "semanticscholar.org", "ouci.dntb.gov.ua")
# 臺灣法人／基金會／協會（使用者 2026-10-24 加入）
ORG_DOMAINS = ("materialsnet.com.tw", "itriwater.org.tw", "itri.org.tw", "edf.org.tw", "tasder.org.tw", "ftis.org.tw",
               "tgpf.org.tw")
ALLOWED_DOMAINS = GOV_DOMAINS + JOURNAL_DOMAINS + REPOSITORY_DOMAINS + ORG_DOMAINS
# 搜尋時就請 Tavily 只找白名單網域（2026-10-24 實測支援 gov.tw 這類後綴：兩個查詢各 8 筆全部在白名單）；
# 回來的結果程式仍會再過濾一次
TAVILY_INCLUDE_DOMAINS = True
# 禁止查詢（避免偷看答案）；優先於上面的白名單。rms.moenv.gov.tw 是再利用許可資料網站（使用者 2026-10-14 提供）
BLOCKED_DOMAINS = ("rms.moenv.gov.tw", "riw.moenv.gov.tw", "riw.epa.gov.tw")

# 每筆結果給 agent 看的摘要字元數：Tavily 的 content 上限約 1,500 字元，600 時 82% 被切掉
# （2026-10-23 實測 12 個查詢；使用者決定改為 1,500，等於不切）
SNIPPET_CHARS = 1500


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    content: str


@dataclass(frozen=True)
class Snippet:
    """agent 看到的一筆結果（摘要已截成 SNIPPET_CHARS）；⑥ 比對引句用。"""
    url: str
    title: str
    text: str


@dataclass
class SearchRecord:
    role: str
    query: str
    kept: list[str] = field(default_factory=list)       # 通過過濾、交給 agent 的網址
    dropped: list[str] = field(default_factory=list)    # 被過濾掉的網址
    error: str | None = None
    hits: list[Snippet] = field(default_factory=list)   # 交給 agent 的每筆結果（同一網址在不同查詢的摘要可能不同）
    failed_attempt: bool = False                        # 這筆搜尋屬於失敗的那次執行（重試時是新對話，看不到）
    phase: Literal["main", "return"] = "main"                                 # main＝第一次提案與 ⑥；return＝⑥ 退回 ③ 之後（m3_tech_feasibility/returns.py）


@dataclass
class SearchLog:
    """一題的搜尋紀錄（所有角色共用）。"""
    records: list[SearchRecord] = field(default_factory=list)

    def kept_urls(self) -> set[str]:
        """這一題通過過濾的網址（不含失敗那次執行的搜尋）。"""
        return {u for r in self.records if not r.failed_attempt for u in r.kept}

    def snippets_for(self, url: str) -> list[str]:
        """這個網址在這一題各次搜尋中給 agent 看的摘要（不含失敗那次執行的搜尋）。"""
        return [h.text for r in self.records if not r.failed_attempt for h in r.hits if h.url == url]

    def count(self, role: str | None = None) -> int:
        return sum(1 for r in self.records if role is None or r.role == role)


class SearchBudget:
    """每個角色的搜尋次數；沒有分配的角色不能查。"""

    def __init__(self, quotas: dict[str, int]):
        self._quotas = dict(quotas)
        self._left = dict(quotas)
        self._used: dict[str, int] = {}

    def take(self, role: str) -> bool:
        if self._left.get(role, 0) <= 0:
            return False
        self._left[role] -= 1
        self._used[role] = self._used.get(role, 0) + 1
        return True

    def quota(self, role: str) -> int:
        """這份額度一開始分給該角色幾次（不受已用或歸還影響）；系統提示詞依這個數字告訴 agent 能查幾次。"""
        return self._quotas.get(role, 0)

    def used(self, role: str) -> int:
        """目前用掉幾次（扣掉已歸還的）；失敗的執行依這個數字歸還，搜尋途中被中斷、沒留下紀錄的也算得到。"""
        return self._used.get(role, 0)

    def refund(self, role: str, n: int) -> None:
        """歸還 n 次（外層重試時，前一次執行用掉的次數）。"""
        if n > 0 and role in self._left:
            self._left[role] += n
            self._used[role] = self._used.get(role, 0) - n


def _matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def is_allowed(url: str) -> bool:
    """只收白名單網站（政府、期刊、學術轉載／索引平台、臺灣法人）；禁止網域優先擋下。"""
    if not url.startswith(("http://", "https://")):
        return False
    host = (urlparse(url).hostname or "").lower()
    if any(_matches(host, d) for d in BLOCKED_DOMAINS):
        return False
    return any(_matches(host, d) for d in ALLOWED_DOMAINS)


async def tavily_search(query: str, *, client: httpx.AsyncClient | None = None,
                        api_key: str | None = None, max_results: int = 8) -> list[SearchHit]:
    """呼叫 Tavily 搜尋。exclude_domains 先請 Tavily 排除禁止網域，回來的結果程式仍會再過濾一次。"""
    key = api_key or user_keys.tavily_key()   # 使用者帶來的金鑰；本機開發時用 .env（core/user_keys.py）
    if not key:
        raise RuntimeError("請在 .env 設定 TAVILY_API_KEY")
    payload = {"query": query, "max_results": max_results, "search_depth": "basic",
               "exclude_domains": list(BLOCKED_DOMAINS)}
    if TAVILY_INCLUDE_DOMAINS:
        payload["include_domains"] = list(ALLOWED_DOMAINS)
    async with (client or httpx.AsyncClient(timeout=20)) as c:
        resp = await c.post(TAVILY_URL, json=payload, headers={"Authorization": f"Bearer {key}"})
        resp.raise_for_status()
    return [SearchHit(r.get("title", ""), r.get("url", ""), r.get("content", "")) for r in resp.json().get("results", [])]


SearchFn = Callable[[str], Awaitable[list[SearchHit]]]


async def search_for_agent(role: str, query: str, budget: SearchBudget, log: SearchLog,
                           *, search: SearchFn = tavily_search) -> str:
    """給 agent 的搜尋：檢查次數 → 搜尋 → 過濾網址 → 寫紀錄 → 回傳可用結果的文字（失敗也算用掉一次）。"""
    if not budget.take(role):
        return "搜尋次數已用完。請依現有資料繼續；無法取得的資料，在理由中寫明「某項資料無法取得」。"
    try:
        hits = await search(query)
    except Exception as exc:
        log.records.append(SearchRecord(role, query, error=type(exc).__name__))
        return "這次搜尋失敗。請依現有資料繼續；無法取得的資料，在理由中寫明「某項資料無法取得」。"
    kept = [Snippet(h.url, h.title, h.content[:SNIPPET_CHARS]) for h in hits if is_allowed(h.url)]
    log.records.append(SearchRecord(role, query, [s.url for s in kept], [h.url for h in hits if not is_allowed(h.url)],
                                    hits=kept))
    if not kept:
        return "沒有找到政府、期刊、學術平台、臺灣法人／基金會網站的結果。"
    return "\n\n".join(f"[{i}] {s.title}\n網址：{s.url}\n摘要：{s.text}" for i, s in enumerate(kept, 1))
