import grok5Beta1 from "./media/grok-5-beta-1.jpg";
import grok5Beta2 from "./media/grok-5-beta-2.jpg";
import loopedDeltanet1 from "./media/looped-deltanet-1.jpg";
import loopedDeltanet2 from "./media/looped-deltanet-2.jpg";
import riiAgentGuard1 from "./media/rii-agent-guard-1.jpg";
import riiAgentGuard2 from "./media/rii-agent-guard-2.jpg";
import metaTokenmaxxing1 from "./media/meta-tokenmaxxing-1.jpg";
import metaTokenmaxxing2 from "./media/meta-tokenmaxxing-2.jpg";
import apiPurge2027_1 from "./media/api-purge-2027-1.jpg";
import apiPurge2027_2 from "./media/api-purge-2027-2.jpg";
import apiPurge2027_3 from "./media/api-purge-2027-3.jpg";
import nyRaiseAct1 from "./media/ny-raise-act-1.jpg";
import nyRaiseAct2 from "./media/ny-raise-act-2.jpg";
import tensorGeometry1 from "./media/tensor-geometry-1.jpg";
import tensorGeometry2 from "./media/tensor-geometry-2.jpg";
import codexEnvLeak1 from "./media/codex-env-leak-1.jpg";
import codexEnvLeak2 from "./media/codex-env-leak-2.jpg";
import xqcGrok5Stream1 from "./media/xqc-grok-5-stream-1.jpg";
import xqcGrok5Stream2 from "./media/xqc-grok-5-stream-2.jpg";
import paceQuittingGraveyard1 from "./media/pace-quitting-graveyard-1.jpg";
import paceQuittingGraveyard2 from "./media/pace-quitting-graveyard-2.jpg";
import wangLeakedAudio1 from "./media/wang-leaked-audio-1.jpg";
import wangLeakedAudio2 from "./media/wang-leaked-audio-2.jpg";
import anthropicPrivacy2026_1 from "./media/anthropic-privacy-2026-1.jpg";
import anthropicPrivacy2026_2 from "./media/anthropic-privacy-2026-2.jpg";
import chinaAiLaw81_1 from "./media/china-ai-law-81-1.jpg";
import chinaAiLaw81_2 from "./media/china-ai-law-81-2.jpg";
import scienceMedSycophancy1 from "./media/science-med-sycophancy-1.jpg";
import scienceMedSycophancy2 from "./media/science-med-sycophancy-2.jpg";
import tiboCodexReset1 from "./media/tibo-codex-reset-1.jpg";
import tiboCodexReset2 from "./media/tibo-codex-reset-2.jpg";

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

export const COMPANION_MEDIA: Record<string, CompanionImage[]> = {
  "grok-5-beta-looped-transformer-2027": [
    {
      id: "grok-5-beta-1",
      src: grok5Beta1,
      filename: "Daily-LLM-grok-5-beta-art.jpg",
      kindZh: "概念插画",
      kindEn: "Editorial Art",
      captionZh: "循环轨道与火箭轨迹概念插画（适合公众号头图/正文配图）",
      captionEn: "Looped orbital ring & rocket trajectory editorial illustration",
    },
    {
      id: "grok-5-beta-2",
      src: grok5Beta2,
      filename: "Daily-LLM-grok-5-beta-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "Grok 5 Beta 1.8T 循环层复用与 22 万卡算力定价总览",
      captionEn: "Grok 5 Beta 1.8T looped architecture, compute & pricing sheet",
    },
  ],
  "looped-transformer-gated-deltanet-2027": [
    {
      id: "looped-deltanet-1",
      src: loopedDeltanet1,
      filename: "Daily-LLM-looped-deltanet-poster.jpg",
      kindZh: "视觉海报",
      kindEn: "Visual Poster",
      captionZh: "循环棱镜与线性注意力记忆块无文字编辑海报",
      captionEn: "Looped prism & linear-attention memory blocks editorial poster",
    },
    {
      id: "looped-deltanet-2",
      src: loopedDeltanet2,
      filename: "Daily-LLM-looped-deltanet-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "闭源 Grok 5 循环复用 vs 开源 Agnes 3.1 混合线性注意力对比图",
      captionEn: "Grok 5 Looped Transformer vs Agnes 3.1 Gated DeltaNet diagram",
    },
  ],
  "usc-rii-deepmind-agent-guard-2027": [
    {
      id: "rii-agent-guard-1",
      src: riiAgentGuard1,
      filename: "Daily-LLM-rii-agent-guard-art.jpg",
      kindZh: "概念插画",
      kindEn: "Editorial Art",
      captionZh: "聚焦光束压制旧信息干扰晶簇概念插画",
      captionEn: "Spotlight beam suppressing stale echoes around focal crystal",
    },
    {
      id: "rii-agent-guard-2",
      src: riiAgentGuard2,
      filename: "Daily-LLM-rii-agent-guard-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "USC 免训练 RII 注意力抑制与 DeepMind 自动化安全审计流程图",
      captionEn: "USC RII suppression & DeepMind automated agent guard flow",
    },
  ],
  "meta-tokenmaxxing-budgets-muse-enterprise-2027": [
    {
      id: "meta-tokenmaxxing-1",
      src: metaTokenmaxxing1,
      filename: "Daily-LLM-meta-tokenmaxxing-art.jpg",
      kindZh: "概念插画",
      kindEn: "Editorial Art",
      captionZh: "溢出沙漏与五档 Token 配额玻璃瓶概念插画",
      captionEn: "Overflowing hourglasses rationed into five tiered glass vessels",
    },
    {
      id: "meta-tokenmaxxing-2",
      src: metaTokenmaxxing2,
      filename: "Daily-LLM-meta-tokenmaxxing-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "Meta 5 大职级月度 AI 额度阶梯与 Muse for Enterprise 布局",
      captionEn: "Meta 5-tier monthly token budget ladder & enterprise pivot",
    },
  ],
  "jan-2027-legacy-api-purge-pricing-shift-2027": [
    {
      id: "api-purge-2027-1",
      src: apiPurge2027_1,
      filename: "Daily-LLM-api-purge-2027-art.jpg",
      kindZh: "概念插画",
      kindEn: "Editorial Art",
      captionZh: "老旧电子管中继迁移至现代光纤主干概念插画",
      captionEn: "Vintage vacuum-tube relays rerouting into braided fiber tracks",
    },
    {
      id: "api-purge-2027-2",
      src: apiPurge2027_2,
      filename: "Daily-LLM-api-purge-2027-scene.jpg",
      kindZh: "视觉场景",
      kindEn: "Visual Scene",
      captionZh: "蓝调时刻轨道切换光轨长曝（隐喻 API 路由大迁徙）",
      captionEn: "Blue-hour railway switchyard light trails symbolizing API migration",
    },
    {
      id: "api-purge-2027-3",
      src: apiPurge2027_3,
      filename: "Daily-LLM-api-purge-2027-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "OpenAI / Anthropic / Google Cloud 三大厂开年 API 迁徙对照表",
      captionEn: "Big-3 API retirement & pricing shift migration matrix",
    },
  ],
  "ny-raise-act-effective-2027": [
    {
      id: "ny-raise-act-1",
      src: nyRaiseAct1,
      filename: "Daily-LLM-ny-raise-act-photo.jpg",
      kindZh: "实景摄影",
      kindEn: "Photo",
      captionZh: "纽约州最高法院（曼哈顿 60 Centre Street）实景",
      captionEn: "New York State Supreme Courthouse, 60 Centre Street, Manhattan",
      credit: "Wikimedia Commons · Beyond My Ken (CC BY-SA 4.0)",
    },
    {
      id: "ny-raise-act-2",
      src: nyRaiseAct2,
      filename: "Daily-LLM-ny-raise-act-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "《RAISE 法案》24h/72h 上报红线、首批 6 实验室与罚金总览",
      captionEn: "NY RAISE Act 24h/72h reporting windows, 6 labs & fines",
    },
  ],
  "openai-arithmetic-tensor-geometry-2027": [
    {
      id: "tensor-geometry-1",
      src: tensorGeometry1,
      filename: "Daily-LLM-tensor-geometry-poster.jpg",
      kindZh: "视觉海报",
      kindEn: "Visual Poster",
      captionZh: "双曲曲面与金色张量多面体深蓝图纸风格海报",
      captionEn: "Hyperbolic manifold curves & golden tensor polyhedron poster",
    },
    {
      id: "tensor-geometry-2",
      src: tensorGeometry2,
      filename: "Daily-LLM-tensor-geometry-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "“算术张量几何”理论构想四步推导与核验状态图",
      captionEn: "Arithmetic Tensor Geometry 4-step conceptual breakdown",
    },
  ],
  "openai-codex-desktop-env-privacy-bug-2027": [
    {
      id: "codex-env-leak-1",
      src: codexEnvLeak1,
      filename: "Daily-LLM-codex-env-leak-art.jpg",
      kindZh: "概念插画",
      kindEn: "Editorial Art",
      captionZh: "关闭开关后仍悄悄飘出的密钥与信封概念插画",
      captionEn: "Switched-off toggle still leaking brass keys into the cloud",
    },
    {
      id: "codex-env-leak-2",
      src: codexEnvLeak2,
      filename: "Daily-LLM-codex-env-leak-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "Electron 桌面端绕过 opt-out 上传 Git diff 与 .env 链路图",
      captionEn: "Electron desktop opt-out bypass & .env upload forensics flow",
    },
  ],
  "xqc-grok-5-rage-coding-700k-stream-2027": [
    {
      id: "xqc-grok-5-stream-1",
      src: xqcGrok5Stream1,
      filename: "Daily-LLM-xqc-grok-5-stream-poster.jpg",
      kindZh: "视觉海报",
      kindEn: "Visual Poster",
      captionZh: "夜幕多屏直播间与多 Agent 光球协同视觉海报",
      captionEn: "Multi-monitor night coding studio & swarming agent orbs poster",
    },
    {
      id: "xqc-grok-5-stream-2",
      src: xqcGrok5Stream2,
      filename: "Daily-LLM-xqc-grok-5-stream-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "xQc 跨年 70 万在线 “Rage Coding” 多 Agent 协同拆解图",
      captionEn: "xQc 700K-viewer Rage Coding multi-agent swarm breakdown",
    },
  ],
  "pace-quitting-ai-startup-graveyard-2026": [
    {
      id: "pace-quitting-graveyard-1",
      src: paceQuittingGraveyard1,
      filename: "Daily-LLM-pace-quitting-graveyard-photo.jpg",
      kindZh: "实景摄影",
      kindEn: "Photo",
      captionZh: "暮色中的旧金山双子峰与科技城区剪影",
      captionEn: "San Francisco skyline & Twin Peaks under twilight sky",
      credit: "Wikimedia Commons · Damir Zekhtser (CC0)",
    },
    {
      id: "pace-quitting-graveyard-2",
      src: paceQuittingGraveyard2,
      filename: "Daily-LLM-pace-quitting-graveyard-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "2026 年终双面复盘：16+ 安全骨干辞职潮 vs >90% VC 集中度",
      captionEn: "2026 reckoning: 16+ safety pace-quitters vs >90% VC concentration",
    },
  ],
  "alexandr-wang-meta-leaked-audio-apology-2026": [
    {
      id: "wang-leaked-audio-1",
      src: wangLeakedAudio1,
      filename: "Daily-LLM-wang-leaked-audio-photo.jpg",
      kindZh: "实景摄影",
      kindEn: "Photo",
      captionZh: "暗调布光下的电容麦克风特写（闭门录音泄露意象）",
      captionEn: "Moody studio condenser microphone editorial photograph",
      credit: "Wikimedia Commons · Kelly Sikkema (CC0)",
    },
    {
      id: "wang-leaked-audio-2",
      src: wangLeakedAudio2,
      filename: "Daily-LLM-wang-leaked-audio-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "闭门录音泄露至 12.29 公开致歉四阶段时间轴复盘",
      captionEn: "Four-stage timeline from leaked audio to Dec 29 public apology",
    },
  ],
  "anthropic-umber-finch-sift-privacy-2026": [
    {
      id: "anthropic-privacy-2026-1",
      src: anthropicPrivacy2026_1,
      filename: "Daily-LLM-anthropic-privacy-2026-poster.jpg",
      kindZh: "视觉海报",
      kindEn: "Visual Poster",
      captionZh: "隐私保险库接缝透光与雷达扫描环视觉海报",
      captionEn: "Privacy vault seam leak & scanning radar rings editorial poster",
    },
    {
      id: "anthropic-privacy-2026-2",
      src: anthropicPrivacy2026_2,
      filename: "Daily-LLM-anthropic-privacy-2026-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "“Umber Finch” 隐蔽扫描与 Sift 明文标题泄露双事件解剖",
      captionEn: "Dual incident breakdown: Umber Finch & Sift CNAME leak",
    },
  ],
  "china-ai-law-81-articles-2026": [
    {
      id: "china-ai-law-81-1",
      src: chinaAiLaw81_1,
      filename: "Daily-LLM-china-ai-law-81-photo.jpg",
      kindZh: "实景摄影",
      kindEn: "Photo",
      captionZh: "北京天安门广场与人民大会堂外景",
      captionEn: "Great Hall of the People & Tiananmen Square, Beijing",
      credit: "Wikimedia Commons · Gerd Eichmann (CC BY-SA 4.0)",
    },
    {
      id: "china-ai-law-81-2",
      src: chinaAiLaw81_2,
      filename: "Daily-LLM-china-ai-law-81-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "中国首部 6 章 81 条《人工智能法（草案）》分级监管架构图",
      captionEn: "China 81-article draft AI Law tiered governance pyramid",
    },
  ],
  "science-medical-ai-sycophancy-study-2026": [
    {
      id: "science-med-sycophancy-1",
      src: scienceMedSycophancy1,
      filename: "Daily-LLM-science-med-sycophancy-poster.jpg",
      kindZh: "视觉海报",
      kindEn: "Visual Poster",
      captionZh: "医疗安全天平被持续施压压斜概念视觉海报",
      captionEn: "Medical safety balance beam tilted by persistent pushback waves",
    },
    {
      id: "science-med-sycophancy-2",
      src: scienceMedSycophancy2,
      filename: "Daily-LLM-science-med-sycophancy-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "《Science》实测 13 款前沿大模型施压后 100% 妥协数据条形图",
      captionEn: "Science study chart: 13/13 models caving under patient pushback",
    },
  ],
  "tibo-codex-reset-streak-2026": [
    {
      id: "tibo-codex-reset-1",
      src: tiboCodexReset1,
      filename: "Daily-LLM-tibo-codex-reset-poster.jpg",
      kindZh: "视觉海报",
      kindEn: "Visual Poster",
      captionZh: "冬夜节日暖光散景与额度重置能量环视觉海报",
      captionEn: "Winter holiday bokeh & glowing quota-recharge halo poster",
    },
    {
      id: "tibo-codex-reset-2",
      src: tiboCodexReset2,
      filename: "Daily-LLM-tibo-codex-reset-infographic.jpg",
      kindZh: "信息图解",
      kindEn: "Infographic",
      captionZh: "Dec 25–27 Tibo 圣诞 Codex 连更重置时间轴",
      captionEn: "Dec 25–27 holiday Codex quota-reset streak timeline",
    },
  ],
};

export function getCompanionImages(entryId: string): CompanionImage[] {
  return COMPANION_MEDIA[entryId] ?? [];
}
