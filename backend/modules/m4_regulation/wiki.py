"""法規 wiki（data/law_wiki，規則見其 CLAUDE.md）的查閱：像人查法規書——目錄 → 頁面 → 連結 → 原文。

頁面是 LLM 整理的摘要，只用來找路；可以引用的只有 raw/ 原文的段落（「第3條」「編號十、…」，見 _sections），
引用格式＝原文連結 `<法規>_原文#<段落標題>`，⑥ 用 known_refs() 核對引用的段落確實存在。
"""
import re
from functools import lru_cache
from pathlib import Path

from modules.m4_regulation.config import settings

_NOT_PAGES = {"raw", "_build"}
_NOT_PAGE_FILES = {"CLAUDE", "log", "_tags"}   # 給維護者的說明與建置紀錄，不是法規內容


_HEAD = re.compile(r"^(#{2,4}) (.+)$", re.M)
_CHAPTER = re.compile(r"^第\S{1,4}[章節]")
_ARTICLE = re.compile(r"^第[\d-]+條")


def _sections(text: str) -> dict[str, str]:
    """可引用的段落：任何層級的「第N條」，以及其他第 2 層標題（附表的「編號…」整項，含底下的小標題）。
    章、節標題與附表項目內的小標題（### 再利用用途…）不算，內容併在上層段落裡。"""
    heads = list(_HEAD.finditer(text))
    out = {}
    for i, m in enumerate(heads):
        level, title = len(m[1]), m[2].strip()
        if _CHAPTER.match(title) or (level > 2 and not _ARTICLE.match(title)):
            continue
        end = next((h.start() for h in heads[i + 1:] if len(h[1]) <= level), len(text))
        out[title] = text[m.end():end].strip()
    return out


def _target(link: str) -> str:
    """[[頁名#錨點|顯示文字]] → 頁名#錨點。"""
    return link.strip().removeprefix("[[").removesuffix("]]").split("|")[0].strip()


class Wiki:
    def __init__(self, root: Path):
        self.root = root
        files = list(root.rglob("*.md")) if root.exists() else []
        self._pages = {p.stem: p for p in files
                       if not _NOT_PAGES & set(p.relative_to(root).parts[:-1]) and p.stem not in _NOT_PAGE_FILES}
        self._raw = {p.stem: p for p in files if p.parent == root / "raw"}
        self._sections: dict[str, dict[str, str]] = {}

    def index(self) -> str:
        p = self.root / "index.md"
        return p.read_text(encoding="utf-8") if p.exists() else "找不到法規 wiki"

    def page(self, name: str) -> str | None:
        p = self._pages.get(_target(name).split("#")[0])
        return p.read_text(encoding="utf-8") if p else None

    def grep(self, keyword: str) -> list[str]:
        hits = []
        for stem, p in sorted(self._pages.items()):
            line = next((ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if keyword in ln), None)
            if line:
                hits.append(f"{stem}：{line[:150]}")
            if len(hits) >= settings.M4_GREP_HITS:
                break
        return hits

    def _sections_of(self, stem: str) -> dict[str, str]:
        if stem not in self._sections:
            self._sections[stem] = _sections(self._raw[stem].read_text(encoding="utf-8"))
        return self._sections[stem]

    def raw(self, ref: str) -> tuple[str, str] | None:
        """原文連結 → (標準化連結, 段落全文)。檔名缺「_原文」時補上；「#編號一」可對到「編號一、煤灰」。"""
        doc, _, anchor = _target(ref).partition("#")
        doc = doc if doc in self._raw else f"{doc}_原文"
        if doc not in self._raw or not anchor:
            return None
        sections = self._sections_of(doc)
        head = anchor if anchor in sections else next((h for h in sections if h.startswith(f"{anchor}、")), None)
        return (f"{doc}#{head}", sections[head]) if head else None

    def known_refs(self) -> set[str]:
        return {f"{stem}#{h}" for stem in self._raw for h in self._sections_of(stem)}


@lru_cache(maxsize=1)
def get_wiki() -> Wiki:
    return Wiki(Path(settings.LAW_WIKI_DIR))
