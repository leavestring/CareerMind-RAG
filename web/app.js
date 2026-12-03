const byId = (id) => document.getElementById(id);
const settings = byId("settings");
const provider = byId("provider");
const baseUrl = byId("base-url");
const model = byId("model");
const apiKey = byId("api-key");
const question = byId("question");
const messages = byId("messages");
const evidence = byId("evidence");
const conversation = byId("conversation");
const modes = {generated: "模型生成", extractive: "原文摘录", templated: "模板出题",
  mixed: "模型与模板出题", insufficient: "证据不足", greeting: "问候", general: "通用回答",
  job_matches: "岗位快照", job_availability: "岗位可投状态"};
let config = {provider: "api"};
let pending = false;

function showIndex(index) {
  byId("index-status").textContent = `${index.sources} 份来源 · ${index.points} 条索引片段`;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function syncSettings() {
  const api = provider.value === "api";
  byId("api-fields").hidden = !api;
  baseUrl.disabled = model.disabled = apiKey.disabled = !api;
  baseUrl.required = model.required = api;
}

function openSettings() {
  provider.value = config.provider;
  baseUrl.value = config.base_url ?? "";
  model.value = config.model ?? "";
  apiKey.value = config.api_key ?? "";
  byId("settings-error").hidden = true;
  syncSettings();
  settings.showModal();
}

provider.addEventListener("change", syncSettings);
byId("open-settings").addEventListener("click", openSettings);
byId("close-settings").addEventListener("click", () => settings.close());
settings.addEventListener("close", () => { apiKey.value = ""; });
byId("settings-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const next = {provider: provider.value};
  if (next.provider === "api") {
    const address = new URL(baseUrl.value.trim());
    const local = ["localhost", "127.0.0.1", "[::1]"].includes(address.hostname);
    const validProtocol = address.protocol === "https:" || (address.protocol === "http:" && local);
    const error = byId("settings-error");
    let message = "";
    if (!validProtocol || address.username || address.password || address.search || address.hash) {
      message = "请使用 HTTPS 或本机 HTTP 的 API 基础地址。";
    } else if (address.pathname.replace(/\/+$/, "").endsWith("/chat/completions")) {
      message = "请填写基础地址，去掉末尾的 /chat/completions。";
    } else if (!model.value.trim()) {
      message = "请填写模型名称。";
    }
    if (message) {
      error.textContent = message;
      error.hidden = false;
      return;
    }
    Object.assign(next, {base_url: address.href, model: model.value.trim(), api_key: apiKey.value.trim()});
  }
  config = next;
  byId("current-model").textContent = next.model ?? "本地 Qwen 2.5";
  settings.close();
});

function sourceLocation(source) {
  const location = source.page != null ? `第 ${source.page} 页`
    : source.cell != null ? `单元格 ${source.cell}` : "";
  const date = source.collected_on ? `采集于 ${source.collected_on}` : "";
  const summary = source.source_kind?.endsWith("summary") ? "来源整理摘要" : "";
  const checked = source.last_verified_at ? `核验于 ${source.last_verified_at}` : "";
  return [source.category, location, date, checked, summary, source.match_status].filter(Boolean).join(" · ");
}

function showEvidence(result, focusId) {
  evidence.replaceChildren();
  if (!result) {
    evidence.append(element("p", "empty", "提问后，这里会显示召回的原文及引用位置。"));
    return;
  }
  if (result.answer_mode === "greeting") {
    evidence.append(element("p", "empty", "这条问候无需检索知识库。"));
    return;
  }
  const cited = new Set(result.sources.map((source) => source.id));
  evidence.append(element("p", "evidence-summary", result.answer_mode === "job_availability"
    ? `岗位来源 ${result.evidence_count} 条` : `召回 ${result.evidence_count} 段 · 引用 ${cited.size} 段`));
  if (result.answer_mode === "general") {
    evidence.append(element("p", "empty", "召回的资料未能支持回答，本轮由模型直接作答。"));
  }
  for (const source of result.evidence) {
    const card = element("details", "source-card");
    const summary = element("summary", "");
    summary.append(element("span", "source-id", source.id), element("span", "source-title", source.title));
    const meta = element("div", "source-meta", sourceLocation(source));
    if (cited.has(source.id)) meta.append(element("span", "cited", "已引用"));
    const excerpt = element("blockquote", "", source.text);
    card.append(summary, meta, excerpt);
    if (/^https?:\/\//i.test(source.url ?? "")) {
      const link = element("a", "source-link", "打开原文 ↗");
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      card.append(link);
    }
    evidence.append(card);
    if (source.id === focusId) {
      card.open = true;
      summary.focus({preventScroll: true});
      card.scrollIntoView({block: "nearest"});
    }
  }
}

function renderAnswer(container, result) {
  container.replaceChildren(element("div", "answer-meta", `CareerMind · ${modes[result.answer_mode]}`));
  if (result.answer_mode === "general") {
    container.append(element("div", "answer-meta", "本回答未引用知识库资料。"));
  }
  if (result.insufficient_evidence) {
    container.append(element("p", "", "当前知识库召回的资料不足以回答这个问题。"));
  }
  for (const paragraph of [...result.answer, ...(result.availability_notices ?? [])]) {
    const body = element("p", "", paragraph.text);
    for (const sourceId of paragraph.sources) {
      const button = element("button", "citation", sourceId);
      button.type = "button";
      button.setAttribute("aria-label", `查看引用 ${sourceId}`);
      button.addEventListener("click", () => showEvidence(result, sourceId));
      body.append(button);
    }
    container.append(body);
  }
  if (result.missing_topics?.length) {
    container.append(element("p", "answer-meta", `缺少证据的主题：${result.missing_topics.join("、")}`));
  }
  if (result.missing_job_families?.length) {
    container.append(element("p", "answer-meta", `没有找到满足筛选条件的岗位方向：${result.missing_job_families.join("、")}`));
  }
  if (result.answer_mode !== "greeting") {
    const view = element("button", "quiet view-evidence", result.answer_mode === "job_availability"
      ? "查看岗位来源" : "查看本轮检索");
    view.type = "button";
    view.addEventListener("click", () => showEvidence(result, result.evidence[0]?.id));
    container.append(view);
  }
}

async function submitQuestion(event) {
  event.preventDefault();
  const text = question.value.trim();
  if (!text || pending) return;
  pending = true;
  byId("send").disabled = byId("new-chat").disabled = true;
  byId("welcome").hidden = true;
  question.value = "";
  const reply = element("article", "answer", "正在检索知识库并准备回答…");
  messages.append(element("div", "user-message", text), reply);
  evidence.replaceChildren(element("p", "empty", "正在检索本轮证据…"));
  conversation.scrollTop = conversation.scrollHeight;
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: text, config}),
    });
    const result = await response.json();
    if (!response.ok) {
      if (config.provider === "api" && !config.base_url && result.error === "请填写 API 地址和模型名称。") {
        question.value = text;
        openSettings();
      }
      throw new Error(result.error ?? "问答失败，请重试。");
    }
    renderAnswer(reply, result);
    showEvidence(result);
  } catch (error) {
    reply.replaceChildren(element("p", "error", error.message));
    showEvidence(null);
    if (!question.value) question.value = text;
  } finally {
    pending = false;
    byId("send").disabled = byId("new-chat").disabled = false;
  }
}

byId("composer").addEventListener("submit", submitQuestion);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("composer").requestSubmit();
  }
});
for (const button of document.querySelectorAll(".suggestions button")) {
  button.addEventListener("click", () => {
    question.value = button.lastChild.textContent.trim();
    question.focus();
  });
}
byId("new-chat").addEventListener("click", () => {
  messages.replaceChildren();
  question.value = "";
  byId("welcome").hidden = false;
  showEvidence(null);
  question.focus();
});

const importDialog = byId("import-dialog");
const importInput = byId("import-files");
const importStatus = byId("import-status");
const importError = byId("import-error");
const importFailures = byId("import-failures");
const importSubmit = byId("submit-import");
const importClose = byId("close-import");

function readUpload(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({name: file.name, content: reader.result.split(",", 2)[1]});
    reader.onerror = () => reject(new Error(`无法读取 ${file.name}。`));
    reader.readAsDataURL(file);
  });
}

byId("open-import").addEventListener("click", () => importDialog.showModal());
importClose.addEventListener("click", () => importDialog.close());
importDialog.addEventListener("cancel", (event) => {
  if (importSubmit.disabled) event.preventDefault();
});
byId("import-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (importSubmit.disabled) return;
  const files = Array.from(importInput.files);
  importStatus.hidden = importError.hidden = importFailures.hidden = true;
  importFailures.replaceChildren();
  if (!files.length || files.length > 12 || files.reduce((total, file) => total + file.size, 0) > 24 * 1024 * 1024) {
    importError.textContent = "请选择 1 至 12 个文件，合计不超过 24 MB。";
    importError.hidden = false;
    return;
  }
  importSubmit.disabled = importClose.disabled = importInput.disabled = true;
  importStatus.textContent = "正在导入文档并重建知识库索引…";
  importStatus.hidden = false;
  try {
    const uploads = await Promise.all(files.map(readUpload));
    const response = await fetch("/api/import", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({files: uploads}),
    });
    const result = await response.json();
    if (!response.ok) {
      if (result.failures?.length) {
        importFailures.replaceChildren(...result.failures.map(({file, error}) =>
          element("li", "", `${file}：${error}`)));
        importFailures.hidden = false;
      }
      throw new Error(result.error ?? "导入失败，请重试。");
    }
    importInput.value = "";
    showIndex(result);
    importStatus.textContent = `已导入 ${result.imported.length} 个文件，可以在聊天中检索新资料。`;
  } catch (error) {
    importStatus.hidden = true;
    importError.textContent = error.message;
    importError.hidden = false;
  } finally {
    importSubmit.disabled = importClose.disabled = importInput.disabled = false;
  }
});

try {
  const response = await fetch("/api/index");
  const index = await response.json();
  if (response.ok) showIndex(index);
  else byId("index-status").textContent = index.error;
} catch {
  byId("index-status").textContent = "无法读取知识库状态。";
}
