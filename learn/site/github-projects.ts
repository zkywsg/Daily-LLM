import raw from "../data/github-projects.json";
import type { EntryCopy, TimelineEntry } from "./timeline";

export type OssCategory = "all" | "agent" | "skills" | "infra" | "creative" | "learn";

export type GitHubProject = {
  id: string;
  repo: string;
  category: Exclude<OssCategory, "all">;
  stars: string;
  lang: string;
  url: string;
  tags: string[];
  zh: EntryCopy;
  en: EntryCopy;
};

export const OSS_CATEGORIES: { id: OssCategory; label: string; labelEn: string }[] = [
  { id: "all", label: "全部", labelEn: "All" },
  { id: "agent", label: "Agent 与编程", labelEn: "Agents & Coding" },
  { id: "skills", label: "技能包与怪招", labelEn: "Skills & Hacks" },
  { id: "infra", label: "推理与部署", labelEn: "Inference & Infra" },
  { id: "creative", label: "视觉与工作流", labelEn: "Visual & Workflows" },
  { id: "learn", label: "极简学习", labelEn: "Learning" },
];

export const githubProjects: GitHubProject[] = raw.projects as GitHubProject[];

export function ossCategoryLabel(cat: Exclude<OssCategory, "all">, lang: "zh" | "en"): string {
  const found = OSS_CATEGORIES.find((c) => c.id === cat);
  return found ? (lang === "en" ? found.labelEn : found.label) : cat;
}

export function projectToShareEntry(p: GitHubProject): TimelineEntry {
  return {
    id: p.id,
    era: "recent",
    line: "oss",
    date: p.stars,
    source: `GitHub · ${p.repo}`,
    url: p.url,
    subtag: p.lang,
    metrics: [p.stars, p.lang, ...p.tags.slice(0, 1)],
    zh: p.zh,
    en: p.en,
  };
}
