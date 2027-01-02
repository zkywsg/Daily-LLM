import claude56Arch from "./media/claude-5-6-arch.jpg";
import claude56Perf from "./media/claude-5-6-perf.jpg";
import grok5BetaArch from "./media/grok-5-beta-arch.jpg";
import grok5BetaPerf from "./media/grok-5-beta-perf.jpg";
import loopedDeltanetArch from "./media/looped-deltanet-arch.jpg";
import riiAgentGuardArch from "./media/rii-agent-guard-arch.jpg";
import tensorGeometryArch from "./media/tensor-geometry-arch.jpg";
import apiPurge2027Meme from "./media/api-purge-2027-meme.jpg";
import codexEnvLeakMeme from "./media/codex-env-leak-meme.jpg";
import metaTokenmaxxingMeme from "./media/meta-tokenmaxxing-meme.jpg";
import nyRaiseActMeme from "./media/ny-raise-act-meme.jpg";
import xqcGrok5StreamMeme from "./media/xqc-grok-5-stream-meme.jpg";

export interface CompanionImage {
  id: string;
  src: string;
  filename: string;
  kindZh: string;
  kindEn: string;
  captionZh: string;
  captionEn: string;
  credit?: string;
}

/**
 * Resolve bundled media URLs safely inside both `about:srcdoc` iframes
 * (dashboards prototype) and GitHub Pages subpaths (`/Daily-LLM/`).
 */
export function resolveMediaUrl(url: string): string {
  if (!url || /^(https?:|data:|blob:)/.test(url)) return url;
  try {
    const base =
      typeof window !== "undefined" &&
      window.location.href &&
      window.location.href !== "about:srcdoc"
        ? window.location.href
        : (typeof window !== "undefined" && window.parent?.location?.href) ||
          document.baseURI;
    return new URL(url, base).href;
  } catch {
    return url;
  }
}

/**
 * Scoped strictly to:
 * - Latest 5 `model` + `tech` entries (architecture diagrams & benchmark/pricing charts)
 * - Latest 5 `event` entries (editorial satire & contrast-meme cards)
 */
export const COMPANION_MEDIA: Record<string, CompanionImage[]> = {
  // ---- Latest 5 Model / Tech ----
  "grok-5-beta-looped-transformer-2027": [
    {
      id: "grok-5-beta-arch",
      src: grok5BetaArch,
      filename: "Daily-LLM-grok-5-beta-arch.jpg",
      kindZh: "模型结构",
      kindEn: "Architecture",
      captionZh: "传统堆叠 Transformer vs Grok 5 1.8T Looped Transformer 循环层复用结构图",
      captionEn: "Stacked Transformer vs Grok 5 1.8T Looped Transformer architecture",
    },
    {
      id: "grok-5-beta-perf",
      src: grok5BetaPerf,
      filename: "Daily-LLM-grok-5-beta-perf.jpg",
      kindZh: "性能对比",
      kindEn: "Pricing & Bench",
      captionZh: "Grok 5 Beta API 定价对比 Opus 5.6 与官方披露 GNC/训练效率亮点",
      captionEn: "Grok 5 Beta API pricing vs Opus 5.6 & key benchmark highlights",
    },
  ],
  "looped-transformer-gated-deltanet-2027": [
    {
      id: "looped-deltanet-arch",
      src: loopedDeltanetArch,
      filename: "Daily-LLM-looped-deltanet-arch.jpg",
      kindZh: "结构对比",
      kindEn: "Architecture",
      captionZh: "闭源 Grok 5 循环复用 vs 开源 Agnes 3.1 Gated DeltaNet + 主机 RAM 卸载双路线",
      captionEn: "Looped Transformer vs Agnes 3.1 Gated DeltaNet + Host-RAM offload",
    },
  ],
  "usc-rii-deepmind-agent-guard-2027": [
    {
      id: "rii-agent-guard-arch",
      src: riiAgentGuardArch,
      filename: "Daily-LLM-rii-agent-guard-arch.jpg",
      kindZh: "机制原理",
      kindEn: "Mechanism",
      captionZh: "USC 免训练 RII 注意力重加权流程与 DeepMind 自动化 Agent 安全护栏结构图",
      captionEn: "USC training-free RII suppression & DeepMind automated agent guardrails",
    },
  ],
  "openai-arithmetic-tensor-geometry-2027": [
    {
      id: "tensor-geometry-arch",
      src: tensorGeometryArch,
      filename: "Daily-LLM-tensor-geometry-arch.jpg",
      kindZh: "理论框架",
      kindEn: "Framework",
      captionZh: "“算术张量几何”理论推导框图与 AI 数学能力三级跳（2023→2027）",
      captionEn: "Arithmetic Tensor Geometry framework & 3-stage AI math progression",
    },
  ],
  "claude-opus-sonnet-5-6": [
    {
      id: "claude-5-6-arch",
      src: claude56Arch,
      filename: "Daily-LLM-claude-5-6-arch.jpg",
      kindZh: "模型结构",
      kindEn: "Architecture",
      captionZh: "Claude 5.6 自适应思考档位、高危自动降级路由护栏与 3D/CAD 输出架构图",
      captionEn: "Claude 5.6 Adaptive Thinking, safety downgrade router & 3D/CAD pipeline",
    },
    {
      id: "claude-5-6-perf",
      src: claude56Perf,
      filename: "Daily-LLM-claude-5-6-perf.jpg",
      kindZh: "性能对比",
      kindEn: "Comparison",
      captionZh: "Claude Opus 5.6 / Sonnet 5.6 分层定位与 Grok 5 Beta 横向对照表",
      captionEn: "Claude 5.6 tiers vs Grok 5 Beta competitive matrix",
    },
  ],

  // ---- Latest 5 Big Events (Satire / Contrast Memes) ----
  "meta-tokenmaxxing-budgets-muse-enterprise-2027": [
    {
      id: "meta-tokenmaxxing-meme",
      src: metaTokenmaxxingMeme,
      filename: "Daily-LLM-meta-tokenmaxxing-meme.jpg",
      kindZh: "内卷梗图",
      kindEn: "Satire Card",
      captionZh: "硅谷大厂内卷进化论：从卷代码行数到卷烧 Token，再被 CTO 连夜发粮票",
      captionEn: "Big tech KPI satire: Git commits -> Tokenmaxxing -> 5-tier budgets",
    },
  ],
  "jan-2027-legacy-api-purge-pricing-shift-2027": [
    {
      id: "api-purge-2027-meme",
      src: apiPurge2027Meme,
      filename: "Daily-LLM-api-purge-2027-meme.jpg",
      kindZh: "开工噩梦",
      kindEn: "Dev Meme",
      captionZh: "元旦开工第一天后端邮箱天塌瞬间：三大厂同时停服、退役、涨价",
      captionEn: "Jan 2 dev inbox nightmare: OpenAI, Anthropic & Google Cloud all at once",
    },
  ],
  "ny-raise-act-effective-2027": [
    {
      id: "ny-raise-act-meme",
      src: nyRaiseActMeme,
      filename: "Daily-LLM-ny-raise-act-meme.jpg",
      kindZh: "前后反差",
      kindEn: "Contrast Card",
      captionZh: "以前出事发公关博客，2027 起头顶悬着纽约州 72h/24h 强制上报罚单钟",
      captionEn: "Voluntary safety blogs vs mandatory NY RAISE Act 72h/24h reporting",
    },
  ],
  "openai-codex-desktop-env-privacy-bug-2027": [
    {
      id: "codex-env-leak-meme",
      src: codexEnvLeakMeme,
      filename: "Daily-LLM-codex-env-leak-meme.jpg",
      kindZh: "双雄梗图",
      kindEn: "Rival Meme",
      captionZh: "开年隐私双雄“蜘蛛侠互指”：12.28 Anthropic vs 01.01 OpenAI，仅隔 72 小时",
      captionEn: "Privacy plot twist meme: Anthropic vs OpenAI pointing 72 hours apart",
    },
  ],
  "xqc-grok-5-rage-coding-700k-stream-2027": [
    {
      id: "xqc-grok-5-stream-meme",
      src: xqcGrok5StreamMeme,
      filename: "Daily-LLM-xqc-grok-5-stream-meme.jpg",
      kindZh: "进化梗图",
      kindEn: "Evolution Meme",
      captionZh: "AI 编程三代进化梗图：2020 手写 Coding → 2025 Vibe Coding → 2027 Rage Coding",
      captionEn: "3-era coding meme: Manual -> Vibe Coding -> Rage Coding (700K live)",
    },
  ],
};

export function getCompanionImages(entryId: string): CompanionImage[] {
  return COMPANION_MEDIA[entryId] ?? [];
}
