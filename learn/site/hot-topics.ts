import rawData from "../data/hot-topics.json";
import type { Milestone } from "./events";

export type Lang = "zh" | "en";

export type StoryKind = "lawsuit" | "industry" | "security" | "market" | "release";

export type LocalizedCopy = {
  title?: string;
  tag: string;
  story: string;
  take: string;
  points: string[];
  context: string;
};

export type HotStory = {
  id: string;
  date: string;
  kind: StoryKind;
  source: string;
  url: string;
  relatedNode?: string;
  custom?: boolean;
  zh: LocalizedCopy & { title: string };
  en?: LocalizedCopy & { title: string };
};

export type HotReleaseRaw = {
  id: string;
  year: number;
  date: string;
  vendor: string;
  name: string;
  track: number;
  url: string;
  zh: LocalizedCopy;
  en?: LocalizedCopy;
};

export const stories: HotStory[] = rawData.stories as HotStory[];
export const rawReleases: HotReleaseRaw[] = rawData.releases as HotReleaseRaw[];

const CUSTOM_KEY = "daily-llm:custom-stories-v1";
const HANDLE_KEY = "daily-llm:x-handle";
export const DEFAULT_X_HANDLE = "@DailyLLM_ai";

export function loadCustomStories(): HotStory[] {
  try {
    const raw = localStorage.getItem(CUSTOM_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as HotStory[]) : [];
  } catch {
    return [];
  }
}

export function saveCustomStories(list: HotStory[]) {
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

export function isHotStory(entry: HotStory | Milestone): entry is HotStory {
  return "zh" in entry && typeof entry.zh?.title === "string";
}

export function getEntryCopy(entry: HotStory | Milestone, lang: Lang): {
  title: string;
  tag: string;
  story: string;
  take: string;
  points: string[];
  context: string;
  date: string;
  source: string;
  url: string;
  kind: StoryKind;
  hasEn: boolean;
} {
  if (isHotStory(entry)) {
    const hasEn = Boolean(entry.en?.title);
    const active = lang === "en" && entry.en ? entry.en : entry.zh;
    return {
      title: active.title,
      tag: active.tag,
      story: active.story,
      take: active.take,
      points: active.points ?? [],
      context: active.context,
      date: entry.date,
      source: entry.source,
      url: entry.url,
      kind: entry.kind,
      hasEn,
    };
  }
  const hasEn = Boolean(entry.en);
  const useEn = lang === "en" && entry.en;
  return {
    title: entry.name,
    tag: useEn ? entry.en!.tag : (entry.tag ?? (entry.date ? "模型发布" : "技术节点")),
    story: useEn ? entry.en!.story : entry.story,
    take: useEn ? entry.en!.take : (entry.take ?? ""),
    points: useEn ? (entry.en!.points ?? []) : (entry.points ?? []),
    context: useEn ? entry.en!.context : (entry.context ?? ""),
    date: entry.date ?? String(entry.year),
    source: entry.vendor ?? "AI Evolution",
    url: entry.url ?? "",
    kind: "release",
    hasEn,
  };
}

export function buildTweetCopy(entry: HotStory | Milestone, lang: Lang): string {
  const c = getEntryCopy(entry, lang);
  const bullets = c.points.slice(0, 3).map((p) => `• ${p}`).join("\n");
  const lines: string[] = [];
  if (c.take) {
    lines.push(c.take);
    lines.push("");
  }
  lines.push(lang === "en" ? `${c.title} (${c.date})` : `${c.title}（${c.date}）`);
  if (bullets) {
    lines.push(bullets);
  } else if (c.story) {
    lines.push(c.story);
  }
  if (c.url) {
    lines.push("");
    lines.push(lang === "en" ? `Source: ${c.url}` : `来源：${c.url}`);
  }
  return lines.join("\n");
}
