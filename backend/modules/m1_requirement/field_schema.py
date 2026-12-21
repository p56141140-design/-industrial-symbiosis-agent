"""模組 1 子項的唯一定義來源：要問什麼、問句、各情境問哪些。

廢棄物代碼、行業別、製程別在前端選，不在這裡問。
- `per_code`：True＝每個選定的代碼各問一次（廢棄物本身的特性）；False＝整個案子問一次
- `question`：`{waste}` 會換成「代碼（名稱）」
"""

SUB_ITEMS: dict[str, dict] = {
    "purpose": {"label": "目的", "per_code": False,
                "question": "這次想處理廢棄物，最主要是為了什麼？例如：降低處理費、讓廢棄物變成收入、減碳或 ESG、法規或客戶的要求。"},
    "composition": {"label": "成分與物理狀態", "per_code": True,
                    "question": "{waste}主要含有哪些成分？是固狀、泥狀還是液狀？不清楚也沒關係。"},
    "stability": {"label": "每月產生量", "per_code": True,
                  "question": "{waste}每個月大約產生多少？"},
    "hazard": {"label": "是否有害與有害成分", "per_code": True,
               "question": "{waste}是有害事業廢棄物嗎？如果是，含有哪些有害成分？"},
    "current_handling": {"label": "現況處理方式", "per_code": True,
                         "question": "{waste}現在怎麼處理？例如：委託清除處理、焚化、掩埋、已經賣給回收商。"},
    "planned_tech": {"label": "預計使用的技術", "per_code": True,
                     "question": "{waste}目前評估要用什麼技術來再利用？"},
    "product_use": {"label": "再利用產品的用途", "per_code": True,
                    "question": "{waste}再利用後的產品，預計用在什麼地方？"},
    "law_concern": {"label": "擔心的法規", "per_code": False,
                    "question": "對於廢棄物再利用，您最擔心哪方面的法規？例如：要申請許可、清理計畫書要變更、出事時的責任歸屬。不清楚也沒關係。"},
}

# 各情境要問的子項（提問順序見 interview.slots）：
# 1＝不知道怎麼辦（完整訪談）；2＝找再利用技術（只問必要項）；3＝確認技術的法規風險
_BASIC = ("composition", "stability", "hazard")
SCENARIO_SUB_ITEMS: dict[int, tuple[str, ...]] = {
    1: ("purpose", *_BASIC, "current_handling", "law_concern"),
    2: _BASIC,
    3: (*_BASIC, "planned_tech", "product_use"),
}
