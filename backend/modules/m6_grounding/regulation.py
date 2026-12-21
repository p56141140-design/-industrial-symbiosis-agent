"""⑥ 檢查 ④ 的法規來源：只看「有沒有引用法規資料庫裡存在的條文」，不判斷條文是否支持說法
（法規資料庫由使用者整理，條文本身就是依據）。不通過的原因交給 ④ 重新確認時參考。"""
from core.contracts import RegulationFinding


def check_regulation_sources(finding: RegulationFinding, known_ids: set[str]) -> str | None:
    """回傳不通過的原因；通過回傳 None。再利用案例（case_db）不算法規來源。"""
    refs = [s.reference for s in finding.sources if s.source_type == "regulation"]
    if not refs:
        return "沒有引用任何法規條文"
    if not any(r in known_ids for r in refs):
        return f"引用的條文 {'、'.join(refs)} 不在法規資料庫"
    return None
