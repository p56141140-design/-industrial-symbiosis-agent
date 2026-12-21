// 用 OpenRouter 帳號登入（OAuth PKCE）：使用者在 OpenRouter 網站按同意後帶著一次性的 code 回到本頁，
// R 端（app.R）再用 code＋code_verifier 換成使用者自己的金鑰。
// 比喻：code_verifier 是只有我們知道的「暗號」，送去 OpenRouter 的只是暗號的指紋（code_challenge）；
// 換金鑰時要拿出暗號本身，別人就算攔到 code 也換不到金鑰。
// 瀏覽器只暫存 code_verifier 與 state（防偽造的隨機值），金鑰本身不經過、也不存在瀏覽器（OpenRouter 的建議）。
(function () {
  const STORE = "or_pkce";

  function b64url(bytes) {
    let s = "";
    bytes.forEach(b => { s += String.fromCharCode(b); });
    return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }

  function randomString(n) {
    return b64url(crypto.getRandomValues(new Uint8Array(n)));
  }

  // 回呼網址＝目前頁面（不含 query）：部署在哪個網址都不用另外設定
  function callbackUrl() {
    return window.location.origin + window.location.pathname;
  }

  async function login() {
    const verifier = randomString(48);
    const state = randomString(16);
    sessionStorage.setItem(STORE, JSON.stringify({ verifier: verifier, state: state }));
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
    const params = new URLSearchParams({
      callback_url: callbackUrl(),
      code_challenge: b64url(new Uint8Array(digest)),
      code_challenge_method: "S256",
      key_label: "產業共生機會辨識",
      expiration: "1-day",   // 金鑰外流時一天後就失效；使用者在授權頁可以改
      state: state
    });
    window.location.href = "https://openrouter.ai/auth?" + params.toString();
  }

  // 側欄的登入按鈕是 renderUI 產生的，用委派的方式綁定
  $(document).on("click", "#or_login", function (e) {
    e.preventDefault();
    login().catch(err => Shiny.setInputValue("or_oauth", { error: String(err) }, { priority: "event" }));
  });

  // 從 OpenRouter 回來：網址帶 code（或 error）。比對 state 後把 code 交給 R，並清掉網址上的 code
  $(document).on("shiny:connected", function () {
    const q = new URLSearchParams(window.location.search);
    if (!q.has("code") && !q.has("error")) return;
    const saved = JSON.parse(sessionStorage.getItem(STORE) || "null");
    sessionStorage.removeItem(STORE);
    window.history.replaceState(null, "", callbackUrl());
    let msg;
    if (q.has("error")) msg = { error: "OpenRouter 未授權（" + q.get("error") + "）" };
    else if (!saved || saved.state !== q.get("state")) msg = { error: "登入驗證失敗（state 不符），請重新登入" };
    else msg = { code: q.get("code"), verifier: saved.verifier };
    Shiny.setInputValue("or_oauth", msg, { priority: "event" });
  });
})();
