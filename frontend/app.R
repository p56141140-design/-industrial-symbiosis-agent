# ==========================================================
# 前端（R Shiny）— 產業共生機會辨識：全部在對話框中進行
#   - 側欄選使用者角色（工廠／再利用機構）、一個廢棄物代碼、行業別、製程別，按「開始」
#   - 使用者的第一句話送出後才開工單；後端 route agent 依這句話判斷情境
#   - 所有溝通只透過後端 orchestrator/api.py：
#       POST /api/pipeline/run              開工單（SSE）
#       POST /api/pipeline/runs/{id}/input  回覆暫停中的流程（SSE）：{"text": ...}
#       GET  /api/reference/{waste,industry,process}_codes  側欄的選單
#     SSE：status（某站開始／進行到某個階段）、progress（某站跑完，附第幾站／共幾站與該站成果）、
#          final（{run_id, status, prompt, result, error}）、done
#   - 進度與每站成果在收到時立刻顯示在對話框
#   - 前端不呼叫 LLM：回覆由後端產生，前端原樣顯示
#   - 使用者自帶金鑰：用 OpenRouter 帳號登入（www/oauth.js，OAuth PKCE）取得使用者自己的金鑰、貼上 Tavily 金鑰；
#     兩把金鑰只存在這個連線的 R 記憶體（不送回瀏覽器、不存檔），每次呼叫後端時放在標頭
#     X-OpenRouter-Key、X-Tavily-Key（後端只用在這次請求，見 backend/core/user_keys.py）
# ==========================================================
library(shiny)
library(bslib)
library(jsonlite)
library(httr2)
library(shinychat)

if (file.exists(".Renviron")) readRenviron(".Renviron")
BACKEND_URL <- Sys.getenv("BACKEND_URL", "http://localhost:8000")
# true（雲端主機）：沒登入 OpenRouter、沒填 Tavily 金鑰就不能開始；false（本機開發）：沒帶時後端用 .env 的金鑰
REQUIRE_USER_KEYS <- tolower(Sys.getenv("REQUIRE_USER_KEYS", "true")) == "true"
OPENROUTER_KEYS_URL <- "https://openrouter.ai/api/v1/auth/keys"
KEY_HEADERS <- c("X-OpenRouter-Key", "X-Tavily-Key")

SCENARIO_TEXT <- c("1" = "完整流程（不知道怎麼處理）", "2" = "找再利用技術", "3" = "確認技術的法規風險")

or_default <- function(x, default = "") if (is.null(x) || length(x) == 0 || (length(x) == 1 && is.na(x))) default else x

# ==========================================
# 後端呼叫
# ==========================================
# 開啟後端的 SSE 串流（開工單或回覆暫停中的流程）
# 加上使用者金鑰的標頭；.redact 讓 httr2 印出請求時遮住金鑰
with_keys <- function(req, headers) {
  if (length(headers) == 0) return(req)
  do.call(req_headers, c(list(req), as.list(headers), list(.redact = KEY_HEADERS)))
}

open_stream <- function(path, body, headers = character(0)) {
  request(paste0(BACKEND_URL, path)) |> with_keys(headers) |> req_body_json(body, auto_unbox = TRUE) |> req_timeout(3600) |>
    req_error(body = function(resp) tryCatch(resp_body_json(resp)$detail, error = function(e) NULL)) |>
    req_perform_connection(blocking = FALSE)   # 阻塞模式的 httr2 1.3.0 會等整段串流收完才交出事件
}

# 讀下一個 SSE 事件（不等待）：回傳 list(type, payload)；還沒有新事件回傳 list(type = "wait")；
# 串流結束（done、斷線或讀取錯誤）回傳 NULL
read_event <- function(con) {
  event <- tryCatch(resp_stream_sse(con), error = function(e) FALSE)
  if (isFALSE(event)) return(NULL)
  if (is.null(event)) return(if (resp_stream_is_complete(con)) NULL else list(type = "wait"))
  if (identical(event$type, "done")) return(NULL)
  payload <- tryCatch(fromJSON(event$data, simplifyVector = FALSE), error = function(e) NULL)
  if (is.null(payload)) list(type = "wait") else list(type = event$type, payload = payload)
}

get_codes <- function(kind) {
  rows <- request(paste0(BACKEND_URL, "/api/reference/", kind, "_codes")) |> req_timeout(30) |>
    req_perform() |> resp_body_json(simplifyVector = FALSE)
  setNames(vapply(rows, function(r) as.character(r$code), ""),
           vapply(rows, function(r) paste(r$code, or_default(r$name)), ""))
}

# ==========================================
# 結果整理成一則 markdown 訊息（每個代碼一段：③ 技術、④ 法規、⑥ 來源判斷）
# ==========================================
md_cell <- function(x) gsub("|", "／", gsub("\n", " ", or_default(x, "—")), fixed = TRUE)

# 每站的成果（progress 事件的 result）轉成對話框的 markdown；⑥ 的判斷已寫在每一項的 grounding
status_text <- function(x) {
  if (is.null(x$grounding)) return("未檢查")
  paste0(x$grounding, if (!is.null(x$grounding_reason)) paste0("（", x$grounding_reason, "）") else "")
}

m3_markdown <- function(tf) {
  out <- "**技術篩選結果**"
  for (r in or_default(tf$results, list())) {
    out <- c(out, "", paste0("廢棄物 ", r$waste_code), "", "| 技術 | 產品用途 | 理由 | ⑥ 來源判斷 |", "|---|---|---|---|")
    for (c in r$candidates) {
      out <- c(out, sprintf("| %s | %s | %s | %s |", md_cell(c$tech_name), md_cell(c$application),
                            md_cell(c$reason), md_cell(status_text(c))))
    }
    if (length(r$candidates) == 0) out <- c(out, "| （沒有找到可行的技術） | | | |")
  }
  paste(out, collapse = "\n")
}

# ④ 每項依輔導人員回覆業者的順序：結論 → 原因 → 補充說明
# 不列引用條文（業者看到法條就不看；法條已寫在每句的括號裡，來源仍留在資料裡給 ⑥ 檢查）
# 不列需要確認的問題：④ 完成時才顯示這段，該問的已經問過（或已達輪數上限），列出來會讓業者以為還要回答
bullets <- function(x) if (length(x) == 0) character(0) else paste0("- ", gsub("\n", " ", unlist(x)))

m4_markdown <- function(reg) {
  out <- "**法規風險確認結果**"
  for (f in or_default(reg$findings, list())) {
    out <- c(out, "", paste0("#### ", f$tech_name, "（", f$product_use, "）"), "",
             paste0("**結論：", f$verdict, "**"), "", "**原因**", bullets(f$reasons))
    out <- c(out, "", "**補充說明**",
             paste0("- 主管機關：", or_default(f$authority, "未查到")),
             paste0("- 適用的再利用項目：", or_default(f$applicable_item, "未查到")),
             paste0("- 申請流程：", or_default(f$procedure, "未查到")),
             paste0("- 施行日：", or_default(f$effective, "未查到")),
             paste0("- ⑥ 來源判斷：", status_text(f)))
  }
  paste(out, collapse = "\n")
}

m6_markdown <- function(g) {
  out <- paste0("**⑥ 來源確認：", or_default(g$outcome, "未執行"), "**　", or_default(g$summary))
  if (length(g$issues) > 0) out <- c(out, "", paste0("- ", unlist(g$issues)))
  paste(out, collapse = "\n")
}

STATION_MARKDOWN <- list(m3 = m3_markdown, m4 = m4_markdown, m6 = m6_markdown)

# ==========================================
# UI
# ==========================================
ui <- page_sidebar(
  title = "產業共生機會辨識",
  theme = bs_theme(version = 5, bootswatch = "flatly"),
  sidebar = sidebar(
    width = 340,
    tags$head(tags$script(src = "oauth.js")),
    uiOutput("or_status"),   # 「用 OpenRouter 登入」或「已登入」
    passwordInput("tavily_key", "Tavily 金鑰（網路搜尋用）", placeholder = "tvly-…"),
    helpText("費用由您自己的 OpenRouter、Tavily 帳號支付。金鑰只保留在這次連線，關閉頁面即不再使用；",
             "OpenRouter 的金鑰預設一天後失效，也可以在 OpenRouter 的 Keys 頁面收回。"),
    textInput("user_id", "使用者 ID", placeholder = "例如：工廠編號或員工帳號"),
    radioButtons("user_role", "使用者角色", choices = c("工廠" = "factory", "再利用機構" = "reuse_org"), inline = TRUE),
    selectizeInput("waste_codes", "廢棄物代碼", choices = NULL),
    selectizeInput("industry_code", "行業別", choices = NULL),
    selectizeInput("process_code", "製程別", choices = NULL),
    actionButton("start_btn", "開始", class = "btn-success", width = "100%"),
    uiOutput("report_dl")   # 流程完成後出現「下載總結報告（PDF）」
  ),
  card(
    card_header(textOutput("progress_line", inline = TRUE)),
    chat_ui("chat", messages = list(), placeholder = "請先在左側選好廢棄物與製程，按「開始」")
  )
)

# 後端回錯誤時取它的 detail（例如 409、503 的說明）；連不上等其他錯誤用例外訊息
backend_detail <- function(e) {
  detail <- tryCatch(resp_body_json(e$resp)$detail, error = function(x) NULL)
  if (is.character(detail) && length(detail) == 1) detail else conditionMessage(e)
}

# ==========================================
# Server
# ==========================================
server <- function(input, output, session) {
  # idle（還沒按開始）→ ready（等第一句話）→ waiting_user（後端暫停等回答）→ completed／failed
  run_status <- reactiveVal("idle")
  run_id <- reactiveVal(NULL)
  progress_text <- reactiveVal("尚未開始")
  output$progress_line <- renderText(progress_text())
  # 總結報告：none（流程未完成）→ ready（已顯示，可下載 PDF）；取不到時 failed，側欄出現「重新取得」按鈕
  # （一個頁面只跑一張工單，重新整理會失去 run_id，所以不能叫使用者重新整理）
  report_state <- reactiveVal("none")

  # 使用者的 OpenRouter 金鑰：只在這個連線的記憶體
  or_key <- reactiveVal(NULL)
  key_headers <- function() {
    h <- c("X-OpenRouter-Key" = or_default(or_key()), "X-Tavily-Key" = trimws(or_default(input$tavily_key)))
    h[nzchar(h)]
  }
  output$or_status <- renderUI(
    if (is.null(or_key())) actionButton("or_login", "用 OpenRouter 登入", class = "btn-outline-primary w-100 mb-2")
    else div(class = "mb-2", "✅ 已登入 OpenRouter　", actionLink("or_logout", "登出")))
  observeEvent(input$or_logout, or_key(NULL))
  # oauth.js 從 OpenRouter 回來後交來 code 與 code_verifier；在 R 端換成金鑰，金鑰不回到瀏覽器
  observeEvent(input$or_oauth, {
    msg <- input$or_oauth
    if (!is.null(msg$error)) return(showNotification(msg$error, type = "error", duration = 8))
    key <- tryCatch(
      (request(OPENROUTER_KEYS_URL) |> req_timeout(30) |>
         req_body_json(list(code = msg$code, code_verifier = msg$verifier, code_challenge_method = "S256")) |>
         req_perform() |> resp_body_json())$key,
      error = function(e) {
        showNotification(paste("OpenRouter 登入失敗，請重新登入：", conditionMessage(e)), type = "error", duration = 8)
        NULL
      })
    if (is.character(key) && nzchar(key)) {
      or_key(key)
      showNotification("已登入 OpenRouter", type = "message", duration = 3)
    }
  })

  # 總結報告由後端組合（orchestrator/report.py）；前端只顯示 markdown、提供 PDF 下載
  output$report_dl <- renderUI(switch(report_state(),
    ready = downloadButton("report_pdf", "下載總結報告（PDF）", class = "btn-primary w-100 mt-2"),
    failed = actionButton("report_retry", "重新取得總結報告", class = "btn-warning w-100 mt-2"),
    NULL))
  output$report_pdf <- downloadHandler(
    filename = function() paste0("再利用評估總結報告-", Sys.Date(), ".pdf"),
    content = function(file) {
      tryCatch(
        request(paste0(BACKEND_URL, "/api/pipeline/runs/", run_id(), "/report.pdf")) |> with_keys(key_headers()) |> req_timeout(120) |>
          req_perform(path = file),
        error = function(e) {
          # 下載失敗時瀏覽器只會顯示下載失敗，另外在畫面上說明原因（例如後端找不到中文字型回 503）
          showNotification(paste("無法下載 PDF：", backend_detail(e)), type = "error", duration = 8)
          stop(e)
        })
    }
  )
  show_report <- function() {
    md <- tryCatch(
      (request(paste0(BACKEND_URL, "/api/pipeline/runs/", run_id(), "/report")) |> with_keys(key_headers()) |> req_timeout(60) |>
         req_perform() |> resp_body_json())$markdown,
      error = function(e) {
        message("report fetch failed: ", backend_detail(e))
        NULL
      })
    if (is.null(md)) {
      report_state("failed")
      return(say("⚠️ 無法取得總結報告，請按左側的「重新取得總結報告」再試一次。"))
    }
    say(md)
    report_state("ready")
  }
  observeEvent(input$report_retry, show_report())

  say <- function(text, role = "assistant") chat_append_message("chat", list(role = role, content = text), chunk = FALSE)

  # 側欄選單：清單很長，用 server 端搜尋
  for (kind in c("waste", "industry", "process")) local({
    k <- kind
    choices <- tryCatch(get_codes(k), error = function(e) {
      showNotification(paste("無法讀取代碼清單：", conditionMessage(e)), type = "error", duration = 8)
      character(0)
    })
    id <- if (k == "waste") "waste_codes" else paste0(k, "_code")
    updateSelectizeInput(session, id, choices = choices, selected = "", server = TRUE)
  })

  # 再利用機構填的是廢棄物產源的行業別、製程別（附表依廢棄物來源判斷）
  observeEvent(input$user_role, {
    source <- if (identical(input$user_role, "reuse_org")) "廢棄物產源的" else ""
    updateSelectizeInput(session, "industry_code", label = paste0(source, "行業別"))
    updateSelectizeInput(session, "process_code", label = paste0(source, "製程別"))
  }, ignoreInit = TRUE)

  observeEvent(input$start_btn, {
    missing <- c(if (!nzchar(trimws(or_default(input$user_id)))) "使用者 ID",
                 if (!nzchar(or_default(input$waste_codes))) "廢棄物代碼",
                 if (!nzchar(or_default(input$industry_code))) "行業別",
                 if (!nzchar(or_default(input$process_code))) "製程別",
                 if (REQUIRE_USER_KEYS && is.null(or_key())) "用 OpenRouter 登入",
                 if (REQUIRE_USER_KEYS && !nzchar(trimws(or_default(input$tavily_key)))) "Tavily 金鑰")
    if (length(missing) > 0) {
      showNotification(paste0("請先完成：", paste(missing, collapse = "、")), type = "warning", duration = 4)
      return()
    }
    if (!identical(run_status(), "idle")) {
      showNotification("流程已開始；要重新開始請重新整理頁面。", type = "warning", duration = 3)
      return()
    }
    run_status("ready")
    progress_text("等待您的第一句話")
    update_chat_user_input("chat", placeholder = "請輸入回應")
    say("請用一句話說明您想做什麼，例如：「我想找這個廢棄物可以再利用的技術」或「我們評估用某技術，不確定法規風險」。")
  })

  # 呼叫後端：收到進度就立刻顯示——某站開始顯示「▶ 目前進行…」、每個階段一行、
  # 某站完成時先顯示該站成果，再顯示「▶ 完成 第幾站」；最後依 final 回覆。
  # 一次只讀一個事件、讀完就結束這一輪（沒有新事件就 0.2 秒後再讀）：Shiny 要等一輪結束才把訊息送到瀏覽器，
  # 整段在同一輪讀完的話，進度會等後端全部跑完才一次出現
  stream <- reactiveValues(con = NULL, final = NULL, progress = NULL)
  reading <- reactiveVal(FALSE)

  on_event <- function(type, p) {
    bar <- stream$progress
    if (identical(type, "status")) {
      say(if (identical(p$kind, "start")) paste0("▶ ", p$text) else paste0("　· ", p$text))
      progress_text(p$text)
      bar$set(detail = p$text)
      return(invisible(NULL))
    }
    if (identical(p$station, "route")) {
      say("▶ 已判斷情境")
      return(invisible(NULL))
    }
    render <- STATION_MARKDOWN[[p$station]]
    if (!is.null(render) && !is.null(p$result)) say(render(p$result))
    line <- sprintf("▶ 完成 %s %s（第 %s／%s 站）", p$step, p$label, p$step, p$total)
    say(line)
    progress_text(line)
    bar$set(value = if (p$total > 0) p$step / p$total else 0, detail = line)
  }

  call_backend <- function(path, body) {
    con <- tryCatch(open_stream(path, body, key_headers()), error = function(e) {
      say(paste("系統處理發生錯誤：", backend_detail(e)))
      NULL
    })
    if (is.null(con)) {
      if (is.null(run_id())) run_status("ready")
      return(invisible(NULL))
    }
    stream$con <- con
    stream$final <- NULL
    stream$progress <- Progress$new(session)
    stream$progress$set(message = "處理中…", value = 0)
    run_status("running")
    reading(TRUE)
  }

  observe({
    req(reading())
    ev <- isolate(read_event(stream$con))
    if (is.null(ev)) {
      reading(FALSE)
      isolate(finish_stream())
      return()
    }
    if (identical(ev$type, "wait")) {
      invalidateLater(200)
      return()
    }
    if (identical(ev$type, "final")) isolate(stream$final <- ev$payload) else isolate(on_event(ev$type, ev$payload))
    invalidateLater(0)
  })

  finish_stream <- function() {
    try(close(stream$con), silent = TRUE)
    stream$progress$close()
    final <- stream$final
    if (is.null(final)) {
      say("系統處理發生錯誤：後端串流未回傳最終結果")
      run_status(if (is.null(run_id())) "ready" else "waiting_user")
      return(invisible(NULL))
    }
    first <- is.null(run_id())
    run_id(final$run_id)
    run_status(or_default(final$status, "failed"))
    res <- final$result
    if (first && !is.null(res$scenario)) {
      say(sprintf("判斷情境：%s（%s）", SCENARIO_TEXT[[as.character(res$scenario)]], or_default(res$route_reason)))
    }
    if (identical(final$status, "failed")) {
      say(paste("系統處理發生錯誤：", or_default(final$error, "未知錯誤")))
    } else if (identical(final$status, "completed")) {
      progress_text("流程完成")
      if (length(res$errors) > 0) say(paste0("⚠️ ", paste(unlist(res$errors), collapse = "；")))
      show_report()
    } else {
      progress_text(if (identical(final$prompt$phase, "clarify")) "法規風險確認：請回答釐清問題"
                    else if (identical(final$prompt$stage, "confirming")) "需求訪談：請確認整理內容" else "需求訪談進行中")
      say(final$prompt$reply)
    }
  }

  observeEvent(input$chat_user_input, {
    text <- input$chat_user_input
    status <- run_status()
    if (identical(status, "ready")) {
      call_backend("/api/pipeline/run", list(
        user_id = trimws(input$user_id), question = text, selected_codes = list(input$waste_codes),
        industry_code = input$industry_code, process_code = input$process_code, user_role = input$user_role
      ))
    } else if (identical(status, "waiting_user")) {
      call_backend(paste0("/api/pipeline/runs/", run_id(), "/input"), list(text = text))
    } else if (identical(status, "running")) {
      say("系統正在處理上一個步驟，請稍候。")
    } else if (identical(status, "idle")) {
      say("請先在左側選好廢棄物代碼、行業別與製程別，再按「開始」。")
    } else {
      say("這次流程已結束；要重新開始請重新整理頁面。")
    }
  })
}

shinyApp(ui, server)
