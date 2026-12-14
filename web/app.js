const $ = (id) => document.getElementById(id),
  dlg = $("dialog");
const h = (x) =>
  String(x ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
let data,
  page = 0,
  filter = "",
  en = localStorage.lang === "en",
  draft,
  timer;
const t = (ja, eng) => (en ? eng : ja);
const titles = [
  "Overview",
  "Documents",
  "Policies",
  "Test Suites",
  "Review Queue",
  "Benchmarks",
];
const paths = [
  "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  "M5 2h9l5 5v15H5zM14 2v6h5M8 12h8M8 16h6",
  "M4 5h16M4 12h16M4 19h16M8 3v4M16 10v4M9 17v4",
  "M8 3h8M10 3v7l-6 10q0 1 2 1h12q2 0 2-1l-6-10V3M8 14h8",
  "M3 14l4-10h10l4 10v6H3zM3 14h5l2 3h4l2-3h5",
  "M4 20V10M11 20V4M18 20V8M2 20h20",
];
const icon = (i) =>
  `<svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"><path d="${paths[i]}"/></svg>`;
const states = [
  "RESOLVED",
  "MISSING",
  "CONFLICT",
  "AMBIGUOUS",
  "OUT_OF_SCOPE",
  "UNPARSED",
];
const label = (s) =>
  t(
    ["判断可能", "未定義", "矛盾", "要確認", "対象外", "解析保留"][
      states.indexOf(s)
    ],
    s,
  );
const badge = (s) => `<span class="badge ${s}">${label(s)}</span>`;
const btn = (op, text, id = "", cls = "") =>
  `<button class="${cls}" data-op="${op}" data-id="${h(id)}">${text}</button>`;
const table = (cols, rows) =>
  `<div class="panel">${rows.length ? `<table><thead><tr>${cols.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((x) => `<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table>` : `<div class="pad muted">${t("該当する項目はありません", "No matching items")}</div>`}</div>`;
const pre = (x) =>
  `<pre>${h(typeof x === "string" ? x : JSON.stringify(x, null, 2))}</pre>`;
function toast(msg) {
  clearTimeout(timer);
  $("toast").textContent = msg;
  timer = setTimeout(() => ($("toast").textContent = ""), 3500);
}
async function api(op, params = {}) {
  const res = await fetch("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: data?.name, v: data?.v, op, ...params }),
  });
  const x = await res.json();
  if (!res.ok) throw Error(x.error);
  return x;
}
function modal(title, body) {
  dlg.innerHTML = `<div class="row"><h2>${title}</h2>${btn("close", "×", "", "push")}</div><hr>${body}<div role="alert" id="err" class="error"></div>`;
  dlg.showModal();
  dlg.scrollTop = 0;
}
const facts = (r) =>
  Object.entries(r.facts)
    .map(([k, v]) => h(k) + " = " + h(v))
    .join(" · ") || "—";
const gap = (s) => s === "UNPARSED" || states.slice(1, 4).includes(s);
const issues = () =>
  data.rows.filter(
    (r) =>
      gap(r.status) ||
      gap(r.model?.status) ||
      r.regression ||
      (r.model && r.model.status !== r.status),
  );
const openRows = () =>
  issues()
    .filter((r) => !data.dismissed.includes(r.id))
    .sort(
      (a, b) =>
        Number(b.regression) - Number(a.regression) ||
        states.indexOf(a.status) - states.indexOf(b.status),
    );
const rulesFor = (r) =>
  data.rules.filter(
    (x) =>
      r.evidence.includes(x.id) ||
      r.model?.related_policies.includes(x.id) ||
      (!r.evidence.length && x.action === r.action),
  );
const src = (x) =>
  `<code>${h(x.source.document)}:${x.source.line} · ${x.id}</code><div>${h(x.source.text)}</div>`;
function question(r) {
  if (r.model?.clarification_question) return h(r.model.clarification_question);
  if (r.regression)
    return t(
      "以前の判断からの変更を承認しますか？",
      "Is the changed decision intended?",
    );
  if (r.status === "MISSING" && Object.keys(r.facts).length === 1) {
    const [key, value] = Object.entries(r.facts)[0];
    if (value === false)
      return t(
        "「" +
          h(key) +
          "」を満たさない場合、" +
          h(r.action) +
          "の代替手続きを認めますか？",
        "What fallback applies to " +
          h(r.action) +
          " when " +
          h(key) +
          " is false?",
      );
  }
  if (r.method === "source" || r.status === "AMBIGUOUS")
    return t(
      "適用条件と具体的な対応をどう定めますか？",
      "What precise condition and outcome apply?",
    );
  if (r.status === "CONFLICT")
    return t(
      "同じ優先度のどの規則を優先しますか？",
      "Which matching policy takes precedence?",
    );
  return h(r.action) + t("の判断はどうしますか？", " — what decision applies?");
}
function queue(list) {
  return table(
    [
      t("状態", "Status"),
      t("業務・条件", "Scenario"),
      t("確認事項", "Question"),
      t("操作", "Action"),
    ],
    list.map((r) => [
      badge(r.status) + (r.model ? " / " + badge(r.model.status) : ""),
      `<b>${h(r.action || t("原文", "Source"))}</b><br><small>${r.method === "source" ? h(rulesFor(r)[0]?.source.text) : facts(r)}</small>`,
      question(r),
      btn("detail", t("確認 →", "Review →"), r.id),
    ]),
  );
}
function history() {
  return table(
    ["Version", t("変更", "Change"), "UTC", ""],
    data.history.map(([v, n, at]) => [
      "v" + v,
      h(n),
      at,
      btn("history", t("比較", "Compare"), v, "link"),
    ]),
  );
}
function overview() {
  let rows = data.rows,
    ok = rows.filter((r) => r.status === "RESOLVED").length;
  return `<div class="stats panel">${[
    [t("業務ルール", "Policies"), data.rules.length],
    [t("テストケース", "Cases"), rows.length],
    [t("判断可能", "Resolved"), ok],
    [t("未解決", "Unresolved"), issues().length],
  ]
    .map(([l, n]) => `<div><small>${l}</small><strong>${n}</strong></div>`)
    .join("")}</div>
<div class="panel pad"><div class="row"><h2>${t("最新のテスト結果", "Latest test results")}</h2><small class="push">${ok} / ${rows.length} ${t("ケースで判断可能", "cases resolved")}</small></div>
<div class="bar">${states
    .map((s) =>
      rows
        .filter((r) => r.status === s)
        .map(() => `<i class="${s}"></i>`)
        .join(""),
    )
    .join("")}</div>
<div class="row legend">${states
    .filter((s) => s !== "UNPARSED" || rows.some((x) => x.status === s))
    .map((s) =>
      btn(
        "filter",
        badge(s) + "　" + rows.filter((r) => r.status === s).length,
        s,
      ),
    )
    .join("")}</div></div>
<div class="row"><h2>${t("人の判断が必要なケース", "Needs human review")}</h2>${btn("nav", t("すべて見る →", "View all →"), 4, "link push")}</div>${queue(openRows().slice(0, 4))}
<h2>${t("最近の変更", "Recent activity")}</h2>${history()}`;
}
function policies(rs) {
  return table(
    [t("原文", "Source"), t("判断", "Decision"), "Priority", "IR"],
    rs.map((r) => [
      src(r),
      h(r.decision || "pending"),
      "P" + r.priority,
      `<details><summary>JSON</summary>${pre(r)}</details>`,
    ]),
  );
}
function documents() {
  return `<div class="row">${btn("new", t("＋ 新規文書", "＋ New document"))}${Object.keys(
    data.samples,
  )
    .map((n) => btn("sample", "↳ " + h(n), n))
    .join("")}</div>
<label>Markdown / TXT　<input type="file" accept=".md,.txt" id="file"></label>
<label>${t("文書名", "Document name")}　<input id="name" value="${h(data.name)}"></label><textarea aria-label="Document" id="body" rows="13">${h(data.body)}</textarea>
<small>${t("1 行に 1 規則。未解釈の行はレビュー対象です。", "One rule per line. Unparsed lines require review.")}</small>
<details><summary>${t("入力例と記法", "Syntax")}</summary>${pre("購入後30日以内の未開封商品に限り返品を認める\\n返品: 経過日数<=30 & 開封済=false => allow\\nrefund@web: amount>100 | urgent=true => escalate P2\\n申請: 署名? except 停止=true => approve\\nallow / deny / escalate / approve / review")}</details>
<p>${data.provider.enabled ? btn("extract", t("未解析行をモデルに送信して下書き", "Send unparsed lines for draft")) : ""} ${btn("preview", t("抽出結果を確認 →", "Preview rules →"), "", "primary")}</p><h2>${t("登録済み", "Documents")}</h2>${table(
    ["Document", "Version"],
    data.docs.map(([n, v]) => [btn("read", h(n), n, "link"), "v" + v]),
  )}`;
}
function suites() {
  return `<div class="row">${["", ...states, "regression"].map((s) => btn("filter", s === "regression" ? t("回帰", "Regression") : s ? label(s) : t("すべて", "All"), s, filter === s ? "primary" : "")).join("")}${btn("mutation", t("変異テスト", "Mutation test"), "", "push")}</div>${data.mutation ? pre(data.mutation) : ""}
${table(
  [
    "Case",
    t("入力", "Inputs"),
    t("生成方法", "Method"),
    t("判定", "Status"),
    t("前回 → 今回", "Before → Now"),
  ],
  data.rows
    .filter(
      (r) =>
        !filter ||
        (filter === "regression" ? r.regression : r.status === filter),
    )
    .map((r) => [
      btn("detail", r.id, r.id, "link mono"),
      h(r.action) + "<br>" + facts(r),
      r.method,
      badge(r.status) + (r.model ? "<br>AI " + badge(r.model.status) : ""),
      h(r.before || "—") +
        " → " +
        h(r.decision || r.status) +
        (r.regression ? " ⚠" : ""),
    ]),
)}`;
}
function reviews() {
  let groups = new Map();
  for (let r of openRows()) {
    let k = JSON.stringify([
      r.action,
      r.status,
      r.evidence,
      r.model?.category,
      r.regression,
    ]);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(r);
  }
  return (
    (data.dismissed.length
      ? `<details><summary>${t("却下済み", "Dismissed")} · ${data.dismissed.length}</summary>${queue(issues().filter((r) => data.dismissed.includes(r.id)))}</details>`
      : "") +
      [...groups.values()]
        .map(
          (g) =>
            `<h2>${h(g[0].action)}　<small>${g.length} cases</small></h2>` +
            queue(g),
        )
        .join("") ||
    `<p>${t("未処理のレビューはありません。", "No pending reviews.")}</p>`
  );
}
function bench() {
  return `<h2>Unsaid Bench</h2><p>${t("Local control は日英の単語・文字を使う比較用分類器です。LLM は接続後に別途測定します。AutoScientist の対戦勝率とは別の指標です。", "Local control is a lexical classifier. Held-out evaluation, separate from AutoScientist win rate.")}</p>${table(
    ["Model", "Prompt", "Accuracy", "Macro F1", "Gap recall", "Latency"],
    data.reports.map((r) => [
      h(r.provider.kind + " / " + r.provider.model),
      r.optimized === null ? "—" : r.optimized ? "optimized" : "plain",
      ...[r.metrics.accuracy, r.metrics.macro_f1, r.metrics.gap_recall].map(
        (x) => x?.toFixed(3),
      ),
      Math.round(r.metrics.latency_ms) + " ms",
    ]),
  )}${data.reports.length ? pre(data.reports) : t("未測定", "Not measured")}<hr><h2>Dataset</h2>${pre(data.manifest || "python dataset.py")}`;
}

function render() {
  document.documentElement.lang = en ? "en" : "ja";
  document.documentElement.classList.toggle(
    "dark",
    localStorage.theme === "dark" ||
      (!localStorage.theme &&
        matchMedia("(prefers-color-scheme:dark)").matches),
  );
  $("root").innerHTML =
    `<aside><div class="brand"><span class="logo">[·]</span>Unsaid</div>${titles.map((x, i) => btn("nav", icon(i) + x + (i === 4 ? `<span class="count">${openRows().length}</span>` : ""), i, i === page ? "active" : "")).join("")}<div class="bottom pad"><small>Unit tests for<br>human knowledge.</small></div></aside>
<main><header><span class="muted">Workspace　/</span><select id="doc" aria-label="Document">${data.docs.map(([n]) => `<option ${n === data.name ? "selected" : ""}>${h(n)}</option>`).join("")}</select><code>v${data.v}</code>${btn("lang", en ? "日本語" : "EN", "", "push")}${btn("theme", "◐ " + t("配色", "Theme"))}</header>
<div class="wrap">${data.rows.length >= 240 ? `<p class="error">${t("240 件の上限に達しました。未検証の条件があり得ます。", "Case limit reached. Some inputs may be untested.")}</p>` : ""}<div class="row"><h1>${titles[page]}</h1><div class="push"></div>${page === 2 ? btn("nav", t("原文を編集", "Edit source"), 1) : ""}${[0, 3].includes(page) ? btn("run", "▷　" + t("テストを実行", "Run tests"), "", "primary") : ""}</div>
<p class="muted">${[t("人間の知識に、テストコードを", "Unit tests for human knowledge."), t("規則を取り込み、承認前に抽出結果を確認します。", "Import and inspect before approval."), t("原文と判定条件を照合できます。", "Inspect original text and conditions."), t("ケース ID から判定根拠を確認できます。", "Open a case for evidence."), t("修正を承認すると、同じ条件でテストを再実行します。", "Approve changes to rerun the suite."), ""][page]}</p>
${[overview, documents, () => policies(data.rules), suites, reviews, bench][page]()}
<small>${data.provider.enabled ? h(data.provider.kind + " · " + data.provider.model) : t("ローカル判定のみ · モデル未接続", "Local engine · Model disconnected")}</small></div></main>`;
}
function detail(r) {
  let rs = rulesFor(r),
    line = r.method === "source" ? rs[0] : null;
  let condition =
    Object.entries(r.facts)
      .map(([k, v]) => k + "=" + v)
      .join(" & ") || "*";
  let proposal =
    r.action +
    (r.scope === "default" ? "" : "@" + r.scope) +
    ": " +
    condition +
    " => escalate P" +
    (1 + Math.max(0, ...rs.map((x) => x.priority)));
  let editable =
    r.action &&
    !r.regression &&
    gap(r.status) &&
    !Object.values(r.facts).includes("OTHER");
  let body = editable ? data.body.trimEnd() + "\n" + proposal : data.body;
  modal(
    r.id,
    `${badge(r.status)}　${h(r.action)}　${facts(r)}<p>${h(r.decision || t(["", "適用できる規則または入力が不足しています。", "同順位の規則が異なる判断を示しています。", "条件または判断を確定できません。", "適用範囲に一致しません。", "未対応の書式です。原文を残して条件を追記できます。"][states.indexOf(r.status)], r.status))}</p>
${rs.map(src).join("<hr>")}<details><summary>Trace / Expected / Previous</summary>${pre(r)}</details>
<p><label>${t("期待する判断", "Expected decision")}　<select id="expected">${["", "allow", "deny", "escalate", "approve"].map((v) => `<option value="${v}" ${v === r.expected ? "selected" : ""}>${v || "—"}</option>`).join("")}</select> ${btn("expect", t("設定", "Set"), r.id)}</label></p>
${r.model ? "<hr>Model · " + h(r.model.provider.kind) + " " + badge(r.model.status) + pre(r.model) : ""}
${data.provider.enabled ? `<hr><p>${t("推論先へ全規則の原文・ID と選択ケースの入力を送信します。", "Sends all rule text, IDs and selected inputs to the endpoint.")}</p>${btn("infer", "Analyze", r.id)} ${r.action ? btn("edge", "Generate edge case", r.id) : ""}` : ""}
${
  issues().includes(r)
    ? `<hr><h2>${question(r)}</h2><p>${editable ? t("修正案として末尾に上長確認を追加しました。編集してから承認できます。", "Draft adds escalation. Edit before approving.") : t("該当する原文を修正してください。", "Edit the relevant source line.") + h(line ? " L" + line.source.line : "")}</p><textarea aria-label="Proposal" rows="10" id="body">${h(body)}</textarea>
<div class="row">${btn("dismiss", t("提案を却下", "Dismiss"), r.id)}${btn("preview", t("変更を確認 →", "Preview changes →"), "", "primary push")}</div>`
    : ""
}`,
  );
}
async function action(op, id) {
  if (op === "close") return dlg.close();
  if (op === "theme") {
    localStorage.theme = document.documentElement.classList.toggle("dark")
      ? "dark"
      : "light";
    return;
  }
  if (op === "lang") {
    en = !en;
    localStorage.lang = en ? "en" : "ja";
  }
  if (op === "nav") {
    page = +id;
    filter = "";
  }
  if (op === "filter") {
    page = 3;
    filter = id;
  }
  if (op === "new" || op === "sample") {
    $("name").value = id || "manual.md";
    $("body").value = data.samples[id] || "";
    return;
  }
  if (op === "detail") return detail(data.rows.find((r) => r.id === id));
  if (op === "history") {
    let prev = await api("read", { v: +id });
    return modal(
      "v" + id + " → v" + data.v,
      pre(prev.body) +
        pre(data.body) +
        table(
          ["Case", "v" + id, "v" + data.v],
          prev.rows.map((r) => {
            let now = data.rows.find((x) => x.id === r.id);
            return [
              r.id,
              r.decision || r.status,
              now?.decision || now?.status || "—",
            ];
          }),
        ),
    );
  }
  if (op === "extract") {
    let x = await api("extract", { body: $("body").value });
    $("body").value = x.draft;
    toast(
      t(
        "下書きです。原文と || 以降の条件を照合してください",
        "Draft only. Review each mapping after ||",
      ),
    );
    return;
  }
  if (op === "expect") {
    data = await api("expect", { id, decision: $("expected").value || null });
    dlg.close();
    render();
    return;
  }
  if (op === "preview") {
    let name = $("name")?.value || data.name;
    let existing = data.docs.find(([n]) => n === name);
    if (existing && name !== data.name)
      throw Error(
        t("同名の文書を開いて編集してください", "Open that document first"),
      );
    draft = { name, v: existing ? data.v : 0, body: $("body").value };
    let p = await api("preview", draft);
    return modal(
      h(name) + " · " + t("承認前の確認", "Confirm changes"),
      (existing
        ? `<details><summary>v${data.v}</summary>${pre(data.body)}</details>`
        : "") +
        policies(p.rules) +
        `<div class="row">${btn("back", t("編集に戻る", "Edit"))}${btn("save", t("承認して再テスト", "Approve & retest"), "", "primary push")}</div>`,
    );
  }
  if (op === "back") {
    dlg.close();
    page = 1;
    render();
    $("name").value = draft.name;
    $("body").value = draft.body;
    return;
  }
  if (
    [
      "init",
      "read",
      "run",
      "save",
      "mutation",
      "dismiss",
      "infer",
      "edge",
    ].includes(op)
  ) {
    let prev = data;
    data = await api(
      op,
      op === "read" ? { name: id, v: 0 } : op === "save" ? draft : { id },
    );
    dlg.close();
    if (op === "save") {
      page = 0;
      toast(
        t("再テスト完了", "Retested") +
          " · " +
          (prev.name === data.name
            ? prev.rows.filter((x) => gap(x.status)).length + " → "
            : "") +
          data.rows.filter((x) => gap(x.status)).length +
          " gaps",
      );
    } else if (op === "run") toast(t("実行完了", "Tests complete"));
    if (op === "infer" || op === "edge") {
      page = 3;
      filter = "";
    }
  }
  render();
  if (op === "infer") detail(data.rows.find((r) => r.id === id));
}
function failure(e) {
  if (dlg.open) $("err").textContent = e.message;
  else toast(e.message);
}
document.addEventListener("click", async (e) => {
  let b = e.target.closest("button");
  if (!b) return;
  let text = b.innerHTML;
  b.disabled = true;
  if (["edge", "infer", "run", "save", "mutation"].includes(b.dataset.op))
    b.textContent = "…";
  try {
    await action(b.dataset.op, b.dataset.id);
  } catch (err) {
    failure(err);
  } finally {
    b.disabled = false;
    b.innerHTML = text;
  }
});
document.addEventListener("change", async (e) => {
  let x = e.target;
  try {
    if (x.id === "doc") await action("read", x.value);
    if (x.id === "file" && x.files.length) {
      let f = x.files[0];
      if (f.size > 65536 || !/\.(md|txt)$/.test(f.name))
        throw Error("Markdown / TXT · 64 KB max");
      $("name").value = f.name;
      $("body").value = new TextDecoder("utf-8", { fatal: true }).decode(
        await f.arrayBuffer(),
      );
    }
  } catch (err) {
    failure(err);
  }
});
action("init").catch((e) => {
  $("root").textContent = e.message;
});
