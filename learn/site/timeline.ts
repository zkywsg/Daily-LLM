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

export function trimWeChatLine(text: string, maxChars: number): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= maxChars) return clean;
  const minCut = Math.floor(maxChars * 0.5);
  const windowStr = clean.slice(0, maxChars);
  for (const seps of [
    ["。", "！", "？", "；", ". "],
    ["，", ", "],
  ]) {
    let cut = -1;
    const isClause = seps[0] === "，";
    for (const ch of seps) {
      const idx = windowStr.lastIndexOf(ch);
      if (idx >= minCut && idx > cut) {
        cut = isClause ? idx : idx + (ch === ". " ? 1 : ch.length);
      }
    }
    if (cut > 0) {
      const part = clean
        .slice(0, cut)
        .replace(/[，、：；\s—–-]+$/, "")
        .trim();
      return /[。！？.]$/.test(part) ? part : part + "。";
    }
  }
  return clean.slice(0, Math.max(1, maxChars - 1)).trimEnd() + "…";
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export type WeChatParts = {
  lineName: string;
  title: string;
  lead: string;
  bullets: string[];
  footer: string;
};

export function getWeChatParts(entry: TimelineEntry, lang: Lang): WeChatParts {
  const c = getCopy(entry, lang);
  const lineName = lang === "en" ? LINES[entry.line].labelEn : LINES[entry.line].label;
  const lead = trimWeChatLine(c.take || c.context, lang === "en" ? 240 : 120);
  const bullets = c.points
    .slice(0, 2)
    .map((pt) => trimWeChatLine(pt, lang === "en" ? 180 : 95))
    .filter(Boolean);
  const metaParts: string[] = [entry.date];
  if (entry.metrics && entry.metrics.length > 0) {
    metaParts.push(...entry.metrics.slice(0, 2));
  }
  if (entry.source) {
    metaParts.push(lang === "en" ? `Source: ${entry.source}` : `来源：${entry.source}`);
  }
  return {
    lineName,
    title: c.title,
    lead,
    bullets,
    footer: metaParts.join(" · "),
  };
}

export function buildWeChatCopy(entry: TimelineEntry, lang: Lang): string {
  const p = getWeChatParts(entry, lang);
  const out: string[] = [
    lang === "en" ? `▎[${p.lineName}] ${p.title}` : `▎【${p.lineName}】${p.title}`,
  ];
  if (p.lead) {
    out.push("");
    out.push(p.lead);
  }
  if (p.bullets.length > 0) {
    out.push("");
    p.bullets.forEach((b) => out.push(`· ${b}`));
  }
  if (p.footer) {
    out.push("");
    out.push(p.footer);
  }
  return out.join("\n");
}

export function buildWeChatHtml(
  entry: TimelineEntry,
  lang: Lang,
  palette?: { ink: string; quiet: string; cream: string; line: string; accent: string },
): string {
  const p = getWeChatParts(entry, lang);
  const ink = palette?.ink || "inherit";
  const quiet = palette?.quiet || "inherit";
  const line = palette?.line || "currentColor";
  const accent = palette?.accent || "transparent";

  const bulletsHtml = p.bullets.length
    ? p.bullets
        .map(
          (b) =>
            `<p style="margin:0 0 6px;padding-left:10px;font-size:15px;line-height:1.75;letter-spacing:0.4px;color:${ink};">· ${escapeHtml(b)}</p>`,
        )
        .join("")
    : "";

  const leadHtml = p.lead
    ? `<p style="margin:0 0 12px;font-size:15px;line-height:1.8;letter-spacing:0.4px;color:${ink};">${escapeHtml(p.lead)}</p>`
    : "";

  const footerHtml = p.footer
    ? `<p style="margin:12px 0 0;padding-top:8px;border-top:1px solid ${line};font-size:12px;line-height:1.6;color:${quiet};">${escapeHtml(p.footer)}</p>`
    : "";

  return [
    `<section style="margin:0 0 20px;font-size:15px;line-height:1.8;letter-spacing:0.4px;color:${ink};">`,
    `<p style="border-left:3px solid ${ink};padding-left:10px;margin:0 0 12px;font-size:16px;line-height:1.5;font-weight:700;color:${ink};">`,
    `<span style="display:inline-block;background:${accent};padding:1px 6px;border-radius:3px;font-size:12px;font-weight:700;margin-right:6px;vertical-align:1px;">${escapeHtml(p.lineName)}</span>`,
    `${escapeHtml(p.title)}</p>`,
    leadHtml,
    bulletsHtml,
    footerHtml,
    `</section>`,
  ].join("");
}
