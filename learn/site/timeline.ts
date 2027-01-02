import raw from "../data/timeline.json";

export type LineId = "tech" | "model" | "event" | "oss";
export type Era = "recent" | "classic";
export type Lang = "zh" | "en";

export type EntryCopy = {
  title: string;
  take: string;
  points: string[];
  context: string;
};

export type TimelineEntry = {
  id: string;
  era: Era;
  line: LineId;
  date: string;
  source: string;
  url: string;
  subtag?: string;
  metrics?: string[];
  quote?: { text: string; by: string };
  interactive?: "mini-gpt" | "cnn";
  relatedIds?: string[];
  custom?: boolean;
  zh: EntryCopy;
  en?: EntryCopy;
};

export const LINES: Record<
  LineId,
  {
    id: LineId;
    label: string;
    labelEn: string;
    short: string;
    color: string;
  }
> = {
  tech: {
    id: "tech",
    label: "技术变更",
    labelEn: "Tech Shift",
    short: "技术",
    color: "var(--mint)",
  },
  model: {
    id: "model",
    label: "模型迭代",
    labelEn: "Model",
    short: "模型",
    color: "var(--lilac)",
  },
  event: {
    id: "event",
    label: "行业大事件",
    labelEn: "Big Event",
    short: "大事件",
    color: "var(--yellow)",
  },
  oss: {
    id: "oss",
    label: "开源项目",
    labelEn: "GitHub",
    short: "开源",
    color: "var(--peach)",
  },
};

export const LINE_ORDER: LineId[] = ["tech", "model", "event"];

export const baseEntries: TimelineEntry[] = raw.entries as TimelineEntry[];

const CUSTOM_KEY = "daily-llm:v2-custom-entries";
const HANDLE_KEY = "daily-llm:x-handle";
export const DEFAULT_X_HANDLE = "@DailyLLM_ai";

export function loadCustomEntries(): TimelineEntry[] {
  try {
    const val = localStorage.getItem(CUSTOM_KEY);
    if (!val) return [];
    const parsed = JSON.parse(val);
    return Array.isArray(parsed) ? (parsed as TimelineEntry[]) : [];
  } catch {
    return [];
  }
}

export function saveCustomEntries(list: TimelineEntry[]) {
  try {
    localStorage.setItem(CUSTOM_KEY, JSON.stringify(list));
  } catch {}
}

export function loadXHandle(): string {
  try {
    const val = localStorage.getItem(HANDLE_KEY);
    return val && val.trim() ? val.trim() : DEFAULT_X_HANDLE;
  } catch {
    return DEFAULT_X_HANDLE;
  }
}

export function saveXHandle(handle: string) {
  try {
    localStorage.setItem(HANDLE_KEY, handle.trim() || DEFAULT_X_HANDLE);
  } catch {}
}

export function getCopy(entry: TimelineEntry, lang: Lang): EntryCopy & { hasEn: boolean } {
  const hasEn = Boolean(entry.en?.title);
  const active = lang === "en" && entry.en ? entry.en : entry.zh;
  return { ...active, hasEn };
}

export function shortDate(date: string): string {
  return date.length >= 10 ? date.slice(5).replace("-", ".") : date;
}

export function buildTweetCopy(entry: TimelineEntry, lang: Lang): string {
  const c = getCopy(entry, lang);
  const lineName = lang === "en" ? LINES[entry.line].labelEn : LINES[entry.line].label;
  const bullets = c.points.slice(0, 3).map((p) => `• ${p}`).join("\n");
  const out: string[] = [];
  if (c.take) {
    out.push(c.take);
    out.push("");
  }
  out.push(
    lang === "en"
      ? `[${lineName}] ${c.title} (${entry.date})`
      : `【${lineName}】${c.title}（${entry.date}）`,
  );
  if (bullets) out.push(bullets);
  if (entry.url) {
    out.push("");
    out.push(lang === "en" ? `Source: ${entry.url}` : `来源：${entry.url}`);
  }
  return out.join("\n");
}

export function buildWeChatCopy(entry: TimelineEntry, lang: Lang): string {
  const c = getCopy(entry, lang);
  const lineName = lang === "en" ? LINES[entry.line].labelEn : LINES[entry.line].label;
  const out: string[] = [];
  out.push(
    lang === "en"
      ? `[${lineName}] ${c.title} (${entry.date})`
      : `【${lineName}】${c.title}（${entry.date}）`,
  );
  if (entry.metrics && entry.metrics.length > 0) {
    out.push(
      lang === "en"
        ? `Key Metrics: ${entry.metrics.join(" · ")}`
        : `核心指标：${entry.metrics.join(" · ")}`,
    );
  }
  if (c.take) {
    out.push("");
    out.push(lang === "en" ? `Core Takeaway: ${c.take}` : `核心判断：${c.take}`);
  }
  if (c.points.length > 0) {
    out.push("");
    out.push(lang === "en" ? "Key Facts:" : "关键事实：");
    c.points.forEach((pt, i) => out.push(`${i + 1}. ${pt}`));
  }
  if (c.context) {
    out.push("");
    out.push(lang === "en" ? `Why It Matters: ${c.context}` : `背景与影响：${c.context}`);
  }
  if (entry.url) {
    out.push("");
    out.push(
      lang === "en"
        ? `Source: ${entry.source} (${entry.url})`
        : `信息来源：${entry.source}（${entry.url}）`,
    );
  }
  return out.join("\n");
}
