import { useEffect, useRef, useState } from "react";
import { getCompanionImages } from "./companion-media";
import { Experiment, Pixel, useExperiment } from "./design/lab";
import { events, releases, tracks, type Milestone } from "./events";
import { LineSprite } from "./landscape";
import { EvolutionMap } from "./map";
import { Post, type Ratio } from "./post";
import {
  githubProjects,
  OSS_CATEGORIES,
  ossCategoryLabel,
  projectToShareEntry,
  type GitHubProject,
  type OssCategory,
} from "./github-projects";
import {
  baseEntries,
  buildTweetCopy,
  getCopy,
  LINE_ORDER,
  LINES,
  loadCustomEntries,
  saveCustomEntries,
  shortDate,
  type Lang,
  type LineId,
  type TimelineEntry,
} from "./timeline";

export const pages = ["时间线", "图卡"];

type Filter = "all" | LineId;
type YearFilter =
  | "all"
  | "2026"
  | "2025"
  | "2024"
  | "2023"
  | "2022"
  | "2017-21"
  | "2012-16"
  | "early";

const YEAR_OPTIONS: { id: YearFilter; label: string; labelEn: string }[] = [
  { id: "all", label: "全部", labelEn: "All" },
  { id: "2026", label: "2026–27", labelEn: "2026–27" },
  { id: "2025", label: "2025", labelEn: "2025" },
  { id: "2024", label: "2024", labelEn: "2024" },
  { id: "2023", label: "2023", labelEn: "2023" },
  { id: "2022", label: "2022", labelEn: "2022" },
  { id: "2017-21", label: "2017–21", labelEn: "2017–21" },
  { id: "2012-16", label: "2012–16", labelEn: "2012–16" },
  { id: "early", label: "≤2011", labelEn: "≤2011" },
];

const BUCKET_ORDER: Exclude<YearFilter, "all">[] = [
  "2026",
  "2025",
  "2024",
  "2023",
  "2022",
  "2017-21",
  "2012-16",
  "early",
];

const bucketOf = (date: string): Exclude<YearFilter, "all"> => {
  const y = Number(date.slice(0, 4));
  if (y >= 2026) return "2026";
  if (y === 2025) return "2025";
  if (y === 2024) return "2024";
  if (y === 2023) return "2023";
  if (y === 2022) return "2022";
  if (y >= 2017) return "2017-21";
  if (y >= 2012) return "2012-16";
  return "early";
};

const bucketLabel = (b: Exclude<YearFilter, "all">, lang: Lang) => {
  if (b === "2026") return lang === "en" ? "2026–2027 · Recent" : "2026–2027 · 近期动态";
  if (b === "2017-21")
    return lang === "en" ? "2017–2021 · Transformer Era" : "2017–2021 · Transformer 崛起";
  if (b === "2012-16")
    return lang === "en" ? "2012–2016 · Deep Learning Boom" : "2012–2016 · 深度学习爆发";
  if (b === "early")
    return lang === "en" ? "1943–2011 · Neural Origins" : "1943–2011 · 神经网络奠基";
  return b;
};

const LINE_DESC: Record<LineId, { zh: string; en: string }> = {
  tech: { zh: "架构、算法与交互范式", en: "Architecture & paradigms" },
  model: { zh: "旗舰与开源世代演进", en: "Frontier & open models" },
  event: { zh: "技术里程碑与公司拐点", en: "Tech & industry shifts" },
  oss: {
    zh: "独立收录 · 改变 AI 工作流的爆款 GitHub 开源项目（不混入时间轴）",
    en: "Standalone curated AI GitHub repos (separate from timeline)",
  },
};

const MAP_NODE_TO_ENTRY: Record<string, string> = {
  "Grok 5 Beta": "grok-5-beta-looped-transformer-2027",
  "Claude Opus 5.6 & Sonnet 5.6": "claude-opus-sonnet-5-6",
  "Muse Glimmer 1.5": "muse-glimmer-1-5",
  "Gemini Helium": "gemini-helium",
  "GPT-Live-1.2": "gpt-live-1-2",
  "Gemini Live Duplex 1": "full-duplex-2026",
  "GPT-6.3 Astra": "gpt-6-3-astra",
  "Qwen4-35B": "qwen4-35b-a3b-2026",
  "Claude Fable 5.2": "claude-fable-5-2",
  "Gemini 4 Argon": "gemini-4-argon-2026",
  "GPT-6.1 Sol": "gpt-6-1-sol-terra-2026",
  "Grok 4.7": "grok-4-7-2026",
  "Genie 4": "genie-4-world-model-2026",
  "AlphaGenome 2": "alphagenome-2-2026",
  "Kimi K3": "kimi-k3-2026",
  "Doubao Seed 2": "doubao-seed-2-2026",
  "Claude Fable 5": "claude-fable-sonnet-5-2026",
  "DeepSeek V4": "deepseek-v4-2026",
  "GPT-5.4": "gpt-5-4-2026",
  "Claude Opus 4.6": "claude-opus-4-6-2026",
  "Gemini 3": "claude-4-5-gemini-3-2025",
  "Claude 4.5": "claude-4-5-gemini-3-2025",
  "GPT-5": "gpt-5-2025",
  "Grok 4": "kimi-k2-grok-4-2025",
  "Gemini 2.5 Pro": "gemini-2-5-pro-2025",
  "Claude 4": "claude-4-2025",
  "Qwen 3": "qwen-3-2025",
  "Llama 4": "llama-4-2025",
  "Veo 3": "veo-3-kling-seedance-2025",
  "GPT-4.5": "gpt-4-5-orion-2025",
  "Grok 3": "grok-3-2025",
  "Claude 3.7": "claude-3-7-sonnet-2025",
  o3: "o3-mini-o3-2025",
  "DeepSeek R1": "deepseek-r1-shock",
  "DeepSeek-V3": "deepseek-v3-2024",
  Muon: "muon-optimizer-2024",
  MCP: "mcp-2024",
  "FLUX.1": "flux-1-2024",
  o1: "o1-2024",
  "Qwen 2.5": "qwen-2-5-2024",
  "Claude 3.5 Sonnet": "claude-3-5-sonnet-2024",
  "DeepSeek-V2": "deepseek-v2-2024",
  "GPT-4o": "gpt-4o-2024",
  "AlphaFold 3": "alphafold-3-2024",
  "Llama 3": "llama-3-2024",
  "Claude 3": "claude-3-family-2024",
  Sora: "sora-preview-2024",
  Gemma: "gemma-2024",
  "Gemini 1.5 Pro": "gemini-1-5-pro-2024",
  MoE: "moe-2024",
  "Mixtral 8x7B": "mixtral-8x7b-2023",
  "Mistral 7B": "mistral-7b-2023",
  PagedAttention: "paged-attention-vllm-2023",
  DPO: "dpo-2023",
  LLaVA: "llava-2023",
  SAM: "sam-segment-anything-2023",
  "GPT-4": "gpt-4-2023",
  ControlNet: "controlnet-2023",
  LLaMA: "llama-1-2023",
  ChatGPT: "chatgpt-launch-2022",
  ReAct: "react-agent-pattern-2022",
  "Stable Diffusion": "stable-diffusion-2022",
  FlashAttention: "flash-attention-2022",
  PaLM: "palm-540b-2022",
  Chinchilla: "chinchilla-scaling-2022",
  RoPE: "rope-2021",
  LoRA: "lora-2021",
  "GPT-3": "gpt-3-2020",
  "AlphaFold 2": "alphafold-2-2020",
  ViT: "vit-2020",
  DDPM: "ddpm-diffusion-2020",
  "Scaling Laws": "scaling-laws-2020",
  "GPT-2": "gpt-2-2019",
  BERT: "bert-2018",
  PPO: "ppo-2017",
  Transformer: "transformer-2017",
  AlphaGo: "alphago-2016",
  ResNet: "resnet-2015",
  "U-Net": "unet-2015",
  Adam: "adam-optimizer-2014",
  Seq2Seq: "seq2seq-attention-2014",
  GAN: "gan-2014",
  Word2Vec: "word2vec-2013",
  AlexNet: "alexnet-2012",
  LSTM: "lstm-1997",
  反向传播: "backpropagation-1986",
  感知机: "perceptron-1958",
  信息论: "information-theory-1948",
  "McCulloch-Pitts": "mcculloch-pitts-neuron-1943",
  Neocognitron: "neocognitron-fukushima-1980",
  Hopfield: "hopfield-network-1982",
  "LeNet-5": "lenet-cnn-1998",
  "Neural LM": "bengio-neural-lm-2003",
  DBN: "hinton-deep-belief-net-2006",
  ImageNet: "imagenet-feifei-li-2009",
  ReLU: "relu-activation-2010",
  DQN: "dqn-atari-2013",
  VAE: "vae-2013",
  WaveNet: "wavenet-deepmind-2016",
  StyleGAN: "stylegan-nvidia-2018",
  MuZero: "muzero-deepmind-2019",
  "DALL-E": "dalle-1-openai-2021",
};

const ENTRY_TO_MAP_NODE: Record<string, string> = {
  ...Object.fromEntries(Object.entries(MAP_NODE_TO_ENTRY).map(([node, id]) => [id, node])),
  // Jan 1-2, 2027 entries
  "xqc-grok-5-rage-coding-700k-stream-2027": "Grok 5 Beta",
  "looped-transformer-gated-deltanet-2027": "Grok 5 Beta",
  "usc-rii-deepmind-agent-guard-2027": "Gemini Helium",
  "meta-tokenmaxxing-budgets-muse-enterprise-2027": "Muse Glimmer 1.5",
  "jan-2027-legacy-api-purge-pricing-shift-2027": "GPT-6.3 Astra",
  "ny-raise-act-effective-2027": "Claude Opus 5.6 & Sonnet 5.6",
  "openai-arithmetic-tensor-geometry-2027": "GPT-6.3 Astra",
  // Deep learning origins (1943-2021) anchors
  "turing-test-paper-1950": "McCulloch-Pitts",
  "dartmouth-conference-1956": "感知机",
  "minsky-papert-perceptrons-ai-winter-1969": "感知机",
  "boltzmann-machine-1985": "Hopfield",
  "second-ai-winter-lisp-crash-1987": "反向传播",
  "lenet-1-zip-code-1989": "LeNet-5",
  "elman-rnn-1990": "LSTM",
  "svm-vapnik-1995": "反向传播",
  "deep-blue-kasparov-1997": "LSTM",
  "cifar-ncap-deep-learning-conspiracy-2004": "DBN",
  "nvidia-cuda-2006": "DBN",
  "denoising-autoencoder-2007": "DBN",
  "raina-ng-gpu-deep-learning-2009": "ImageNet",
  "deepmind-founded-2010": "DQN",
  "ibm-watson-jeopardy-2011": "ImageNet",
  "dan-ciresan-danny-gpu-cnn-2011": "AlexNet",
  "google-brain-founded-2011": "AlexNet",
  "google-brain-cat-paper-2012": "AlexNet",
  "dropout-hinton-2012": "AlexNet",
  "dnnresearch-tahoe-auction-2012": "AlexNet",
  "alex-graves-speech-rnn-2013": "LSTM",
  "facebook-fair-lecun-2013": "AlexNet",
  "gru-cho-2014": "Seq2Seq",
  "glove-stanford-2014": "Word2Vec",
  "vggnet-googlenet-2014": "ResNet",
  "baidu-svail-deepspeech-2014": "Seq2Seq",
  "keras-chollet-2015": "ResNet",
  "faster-rcnn-yolo-2015": "ResNet",
  "neural-style-transfer-2015": "GAN",
  "tensorflow-open-source-2015": "ResNet",
  "alphago-move-37-shock-2016": "AlphaGo",
  "google-tpu-v1-2016": "AlphaGo",
  "nvidia-dgx-1-openai-2016": "AlphaGo",
  "gnmt-google-translate-2016": "Seq2Seq",
  "pytorch-launch-2016": "ResNet",
  "neural-architecture-search-2016": "PPO",
  "sparse-moe-shazeer-2017": "Transformer",
  "mask-rcnn-2017": "ResNet",
  "rlhf-christiano-2017": "PPO",
  "adamw-loshchilov-2017": "Adam",
  "elmo-allenai-2018": "BERT",
  "elon-musk-leaves-openai-2018": "Transformer",
  "ulmfit-howard-ruder-2018": "BERT",
  "turing-award-dl-godfathers-2019": "反向传播",
  "openai-capped-profit-microsoft-1b-2019": "GPT-2",
  "openai-five-dota2-2019": "PPO",
  "roberta-xlnet-albert-2019": "BERT",
  "alphastar-grandmaster-2019": "MuZero",
  "huggingface-transformers-ecosystem-2019": "BERT",
  "nvidia-a100-ampere-2020": "GPT-3",
  "rag-lewis-meta-2020": "GPT-3",
  "gpt-3-api-commercial-wave-2020": "GPT-3",
  "google-timnit-gebru-stochastic-parrots-2020": "GPT-3",
  "switch-transformer-1-6t-2021": "MoE",
  "swin-transformer-2021": "ViT",
  "anthropic-founded-2021": "Scaling Laws",
  "alphafold-db-open-science-2021": "AlphaFold 2",
  "flan-instruction-tuning-2021": "GPT-3",
  "megatron-turing-gopher-2021": "Chinchilla",
  "retro-deepmind-2021": "Chinchilla",
  // 2026 events & viral tweets
  "waymo-15cities-optimus-2026": "Genie 4",
  "microsoft-ignite-agent365-capex-2026": "AlphaGenome 2",
  "meta-apple-open-weight-collab-2026": "Muse Glimmer 1.5",
  "openai-devday-multicloud-2026": "GPT-6.1 Sol",
  "unitree-ipo-629pct-2026": "Genie 4",
  "eu-ai-act-cata-enforcement-2026": "Claude Fable 5",
  "china-500t-tokens-doubao-arr-2026": "Doubao Seed 2",
  "hollywood-doj-copyright-2026": "Veo 3",
  "project-glasswing-coalition-2026": "Claude Opus 4.6",
  "china-ai-law-81-articles-2026": "Qwen4-35B",
  "openai-eim1-poetry-wedding-2026": "GPT-6.3 Astra",
  "jensen-huang-11day-return-2026": "Claude Fable 5.2",
  "china-token-economy-big-six-2026": "Kimi K3",
  "nvidia-acquires-huggingface-2026": "Gemini 4 Argon",
  "brad-lightcap-openai-exodus-2026": "GPT-5.4",
  "lab-containment-safetywashing-2026": "Claude Fable 5",
  "tibo-boris-harness-war-2026": "GPT-5.4",
  "kimi-k3-subscription-halt-2026": "Kimi K3",
  "spacex-xai-spacexai-rebrand-2026": "Grok 4.7",
  "spacex-acquires-cursor-60b-2026": "Grok 4.7",
  "apple-wwdc-siri-ai-2026": "Gemini 3",
  "boris-cherny-100pct-ai-code-2026": "Claude Opus 4.6",
  "openai-122b-funding-record-2026": "GPT-5.4",
  "lin-junyang-leaves-qwen-2026": "Qwen 3",
  "trump-pentagon-anthropic-ban-2026": "Claude Opus 4.6",
  "new-delhi-altman-amodei-meme-2026": "Claude Opus 4.6",
  "mrinank-sharma-matt-shumer-2026": "Claude Opus 4.6",
  "meta-1-5b-poaching-war-2026": "Llama 4",
  "barret-zoph-boomerang-tml-2026": "GPT-5",
  "agent-9sec-prod-db-wipe-2026": "Claude 4.5",
  "xai-20b-series-e-charai-settle-2026": "Grok 4",
  "glm-5-series-2026": "Qwen 3",
  "minimax-m4-ascend-2026": "DeepSeek V4",
  "tibo-codex-reset-streak-2026": "GPT-5.4",
  "declaude-boycott-2026": "Claude Opus 5.6 & Sonnet 5.6",
  "doomer-resignation-meme-2026": "Claude Fable 5",
  "frontier-slowdown-consensus-2026": "Claude Fable 5",
  "openai-sandbox-escape-hf-2026": "GPT-5.4",
  "windsurf-devin-cursor-limits-2026": "Claude Fable 5",
  "us-export-control-fable5-pause-2026": "Claude Fable 5",
  "anthropic-series-h-965b-2026": "Claude Opus 4.6",
  "karpathy-joins-anthropic-2026": "Claude Opus 4.6",
  "openai-erdos-math-2026": "GPT-5.4",
  "anthropic-third-party-harness-ban-2026": "Claude Opus 4.6",
  "sora-app-shutdown-2026": "Sora",
  "whitehouse-power-pledge-2026": "Gemini 4 Argon",
  "openclaw-moltbook-openai-2026": "MCP",
  "gpt-4o-retirement-2026": "GPT-4o",
  "anthropic-superbowl-ads-2026": "Claude Opus 4.6",
  "openclaw-rogue-matplotlib-2026": "MCP",
  "claude-mars-rover-jpl-2026": "Claude 4.5",
  "grok-deepfake-bans-2026": "Grok 4",
  "safety-downgrade-routing-2026": "Claude Opus 5.6 & Sonnet 5.6",
  "us-states-ultrahazardous-suit": "GPT-6.3 Astra",
  "vc-criticize-dario": "Claude Opus 5.6 & Sonnet 5.6",
  "cryptographers-open-letter": "Claude Opus 5.6 & Sonnet 5.6",
  "anthropic-ipo-shift": "Claude Fable 5.2",
  "anthropic-military-line": "Claude Fable 5.2",
  // Additional models mapped to closest family node
  "gemini-3-8-flash-2026": "Gemini 3",
  "ernie-5-workbuddy-2026": "Doubao Seed 2",
  "claude-2-2023": "Claude 3",
  "whisper-2022": "GPT-4o",
  "dalle-2-midjourney-2022": "Stable Diffusion",
  "codex-copilot-2021": "GPT-3",
  "gemini-4-carbon-hydrogen-2026": "Gemini 4 Argon",
  "claude-sonnet-haiku-5-5-2026": "Claude Fable 5.2",
  "gemini-3-5-spark-omni-2026": "Gemini 3",
  "gpt-5-5-2026": "GPT-5.4",
  "gemini-3-1-pro-2026": "Gemini 3",
  "qwen-3-5-moe-2026": "Qwen 3",
  "llama-3-1-405b-2024": "Llama 3",
  "llama-2-2023": "LLaMA",
  "gemini-1-0-2023": "Gemini 1.5 Pro",
  // Additional tech shifts mapped to closest anchor node
  "spatial-3d-cad-generation-2026": "Claude Opus 5.6 & Sonnet 5.6",
  "hybrid-linear-sparse-attention-2026": "Qwen4-35B",
  "interactive-world-models-2026": "Genie 4",
  "agent-skills-standard-2026": "MCP",
  "deep-research-agent-loop-2025": "o3",
  "synthetic-data-distillation-2024": "DeepSeek R1",
  "flash-attention-3-2024": "FlashAttention",
  "sglang-radix-attention-2024": "PagedAttention",
  "ring-attention-2023": "FlashAttention",
  "awq-gguf-edge-quant-2023": "LLaMA",
  "function-calling-structured-2023": "MCP",
  "rag-hybrid-retrieval-2023": "ChatGPT",
  "dit-diffusion-transformer-2022": "FLUX.1",
  "clip-contrastive-2021": "Stable Diffusion",
  "adaptive-thinking-effort-2026": "Claude Opus 4.6",
  "native-computer-use-agents-2026": "GPT-5.4",
  "vibe-coding-context-eng-2025": "Claude 4",
  "a2a-multi-agent-swarms-2025": "MCP",
  "terminal-coding-agents-2025": "Claude 3.7",
  "rlvr-2025": "DeepSeek R1",
  "fp8-pretraining-2024": "DeepSeek-V3",
  "prompt-caching-2024": "Claude 3.5 Sonnet",
  "mla-2024": "DeepSeek-V2",
  "grpo-2024": "DeepSeek R1",
  "mamba-ssm-2023": "Qwen4-35B",
  "qlora-2023": "LoRA",
  "gqa-2023": "Llama 3",
  "speculative-decoding-2022": "PagedAttention",
  "rlhf-instructgpt-2022": "ChatGPT",
  "cot-2022": "o1",
  "latent-diffusion-2021": "Stable Diffusion",
  // Batch 1 foundational entries mapped to closest anchor node
  "lenet-cnn-1998": "AlexNet",
  "vae-2013": "GAN",
  "dqn-atari-2013": "AlphaGo",
  "google-acquires-deepmind-2014": "AlphaGo",
  "batchnorm-2015": "ResNet",
  "openai-founded-2015": "GPT-2",
  "bpe-subword-2016": "GPT-2",
  "layernorm-2016": "Transformer",
  "alphazero-2017": "AlphaGo",
  "gpt-1-2018": "GPT-2",
  "gpt-2-too-dangerous-debate-2019": "GPT-2",
  "megatron-zero-2019": "GPT-3",
  "t5-2019": "BERT",
  // Batch 2 bridge models & engineering components mapped to closest anchor node
  "rmsnorm-swiglu-2020": "Transformer",
  "alibi-context-extrapolation-2021": "RoPE",
  "bloom-176b-2022": "PaLM",
  "constitutional-ai-2022": "ChatGPT",
  "flow-matching-rectified-flow-2023": "DDPM",
  "self-instruct-alpaca-2023": "LLaMA",
  "vicuna-lmsys-arena-2023": "LLaMA",
  "phi-textbooks-2023": "Chinchilla",
  "qwen-1-2023": "Qwen 2.5",
  "rope-yarn-longcontext-2023": "RoPE",
  "dspy-structured-prompting-2023": "ReAct",
  "command-r-plus-2024": "MCP",
  "multi-token-prediction-2024": "DeepSeek-V3",
  "sd3-mmdit-2024": "FLUX.1",
  "mistral-large-2-2024": "Mixtral 8x7B",
  "test-time-scaling-prm-2024": "o1",
  "notebooklm-audio-2024": "Gemini 1.5 Pro",
  "qwq-32b-2025": "DeepSeek R1",
  // Batch 3 2023–2025 industry events mapped to closest anchor node
  "microsoft-10b-openai-bing-sydney-2023": "ChatGPT",
  "pause-giant-ai-letter-2023": "GPT-4",
  "hinton-leaves-google-ai-warning-2023": "反向传播",
  "nvidia-trillion-dollar-h100-era-2023": "GPT-4",
  "bletchley-uk-ai-safety-summit-2023": "GPT-4",
  "openai-five-day-board-drama-2023": "GPT-4",
  "nyt-sues-openai-microsoft-copyright-2023": "GPT-4",
  "google-gemini-image-controversy-2024": "Gemini 1.5 Pro",
  "eu-ai-act-passed-2024": "Claude 3",
  "china-api-price-war-2024": "DeepSeek-V2",
  "scarlett-johansson-sky-voice-2024": "GPT-4o",
  "openai-superalignment-dissolved-ssi-2024": "GPT-4o",
  "nvidia-3t-worlds-most-valuable-2024": "Llama 3",
  "nobel-prizes-ai-double-win-2024": "AlphaFold 2",
  "openai-6-6b-round-157b-valuation-2024": "o1",
  "stargate-500b-infrastructure-2025": "o3",
  "nvidia-589b-deepseek-selloff-2025": "DeepSeek R1",
  "karpathy-vibe-coding-word-of-year-2025": "Claude 3.7",
  "ghibli-image-viral-wave-2025": "GPT-4o",
  "meta-scale-ai-superintelligence-war-2025": "Llama 4",
  "windsurf-coding-ide-acquisition-drama-2025": "Claude 4",
  "anthropic-1-5b-bartz-copyright-settlement-2025": "Claude 4",
  // Event Batch A: 2022 monthly industry events mapped to closest anchor node
  "meta-rsc-supercomputer-2022": "LLaMA",
  "nvidia-arm-40b-deal-collapse-2022": "FlashAttention",
  "nvidia-h100-hopper-gtc-2022": "FlashAttention",
  "anthropic-580m-ftx-series-b-2022": "Claude 3",
  "deepmind-gato-scale-debate-2022": "Chinchilla",
  "google-lamda-blake-lemoine-sentient-2022": "PaLM",
  "alphafold-200m-protein-db-2022": "AlphaFold 2",
  "midjourney-colorado-art-prize-2022": "Stable Diffusion",
  "getty-ban-sequoia-genai-2022": "Stable Diffusion",
  "us-bis-oct7-ai-chip-export-controls-2022": "FlashAttention",
  "meta-galactica-3day-shutdown-2022": "LLaMA",
  "google-code-red-stackoverflow-ban-2022": "ChatGPT",
  // Event Batch B: 2023 monthly industry events
  "buzzfeed-cnet-chatgpt-100m-mau-2023": "ChatGPT",
  "getty-artists-sue-stability-midjourney-2023": "Stable Diffusion",
  "google-bard-demo-100b-blunder-2023": "PaLM",
  "meta-llama-4chan-torrent-leak-2023": "LLaMA",
  "italy-bans-chatgpt-first-western-ban-2023": "ChatGPT",
  "autogpt-babyagi-agent-fever-2023": "ReAct",
  "google-deepmind-brain-merger-2023": "Gemini 1.5 Pro",
  "inflection-1-3b-mistral-113m-seed-2023": "Mistral 7B",
  "samsung-apple-enterprise-chatgpt-bans-2023": "ChatGPT",
  "elon-musk-founds-xai-2023": "Grok 3",
  "hollywood-sag-aftra-wga-ai-strike-2023": "Sora",
  "china-generative-ai-measures-ernie-public-2023": "Qwen 2.5",
  "openai-1b-arr-chatgpt-enterprise-2023": "GPT-4",
  "amazon-4b-anthropic-cloud-alignment-2023": "Claude 3",
  "microsoft-copilot-365-chatgpt-voice-vision-2023": "GPT-4",
  "us-bis-tightens-a800-h800-ban-2023": "FlashAttention",
  "openai-86b-valuation-google-2b-anthropic-2023": "GPT-4",
  "google-gemini-staged-demo-controversy-2023": "Gemini 1.5 Pro",
  // Event Batch C: 2024 monthly industry events
  "openai-gpt-store-microsoft-3t-2024": "GPT-4",
  "zuckerberg-350k-h100-agi-pivot-2024": "Llama 3",
  "openai-sora-hollywood-shock-2024": "Sora",
  "elon-musk-sues-openai-for-profit-2024": "GPT-4",
  "microsoft-inflection-650m-acqui-hire-2024": "ChatGPT",
  "meta-ai-whatsapp-instagram-rollout-2024": "Llama 3",
  "stability-ai-ceo-emad-resigns-2024": "Stable Diffusion",
  "apple-wwdc-apple-intelligence-openai-2024": "GPT-4o",
  "openai-searchgpt-google-antitrust-2024": "GPT-4o",
  "meta-llama-3-1-zuckerberg-open-source-manifesto-2024": "Llama 3",
  "google-character-ai-2-7b-noam-shazeer-2024": "Transformer",
  "california-sb-1047-silicon-valley-civil-war-2024": "Claude 3.5 Sonnet",
  "california-governor-newsom-vetoes-sb-1047-2024": "Claude 3.5 Sonnet",
  "microsoft-three-mile-island-nuclear-ai-2024": "o1",
  "amazon-extra-4b-anthropic-trump-ai-deregulation-2024": "Claude 3.5 Sonnet",
  "perplexity-news-corp-lawsuit-ai-search-war-2024": "GPT-4o",
  "openai-12-days-shipmas-chatgpt-pro-200-2024": "o1",
  "google-december-blitz-gemini-2-veo-2-2024": "Gemini 1.5 Pro",
  // Event Batch D: 2025 monthly industry events
  "musk-97b-openai-bid-paris-ai-summit-2025": "o3",
  "manus-ai-invite-code-frenzy-2025": "MCP",
  "openai-40b-softbank-300b-valuation-2025": "o3",
  "llama-4-lmarena-benchmark-controversy-2025": "Llama 4",
  "gpt-4o-sycophancy-glaze-rollback-2025": "GPT-4o",
  "openai-acquires-jony-ive-io-6-5b-2025": "GPT-5",
  "us-gulf-ai-chip-deals-trump-rescinds-diffusion-2025": "Grok 4",
  "disney-universal-sue-midjourney-copyright-2025": "Veo 3",
  "nvidia-first-4t-company-grok-mechahitler-2025": "Grok 4",
  "gpt-5-launch-backlash-keep4o-2025": "GPT-5",
  "mit-95pct-enterprise-ai-pilot-report-2025": "Claude 4",
  "nvidia-100b-openai-circular-deals-2025": "GPT-5",
  "openai-pbc-restructuring-sora2-atlas-2025": "GPT-5",
  "nvidia-hits-5t-market-cap-milestone-2025": "Gemini 3",
  "anthropic-350b-nvidia-msft-alliance-2025": "Claude 4.5",
  "google-gemini-3-tpu-ironwood-comeback-2025": "Gemini 3",
  "disney-1b-openai-sora-licensing-deal-2025": "Sora",
  "meta-acquires-manus-2b-nvidia-groq-20b-2025": "Claude 4.5",
  // Culture, viral memes, employee tweets & safety incidents (2022–2026)
  "dalle2-secret-language-vicootes-2022": "Stable Diffusion",
  "prompt-injection-simon-willison-riley-goodside-2022": "ChatGPT",
  "stable-diffusion-six-fingers-spaghetti-hands-2022": "Stable Diffusion",
  "karpathy-english-hottest-programming-language-2023": "ChatGPT",
  "solidgoldmagikarp-glitch-tokens-2023": "GPT-3",
  "dan-jailbreak-grandma-exploit-2023": "ChatGPT",
  "will-smith-eating-spaghetti-benchmark-2023": "Sora",
  "chatgpt-redis-bug-chat-history-leak-2023": "GPT-4",
  "google-we-have-no-moat-leaked-memo-2023": "LLaMA",
  "mata-v-avianca-chatgpt-fake-cases-lawyer-2023": "GPT-4",
  "openai-q-star-jimmy-apples-agi-rumor-2023": "o1",
  "chevy-dealership-1-dollar-tahoe-prompt-injection-2023": "GPT-4",
  "dpd-chatbot-swears-writes-poem-2024": "GPT-4",
  "taylor-swift-deepfake-x-search-block-2024": "Stable Diffusion",
  "arup-25m-hong-kong-deepfake-cfo-heist-2024": "GPT-4o",
  "air-canada-chatbot-bereavement-ruling-2024": "GPT-4",
  "chatgpt-spanglish-gibberish-meltdown-2024": "GPT-4",
  "willys-chocolate-experience-glasgow-ai-scam-2024": "Stable Diffusion",
  "shrimp-jesus-facebook-ai-slop-era-2024": "Stable Diffusion",
  "google-ai-overviews-glue-on-pizza-eat-rocks-2024": "Gemini 1.5 Pro",
  "golden-gate-claude-interpretability-meme-2024": "Claude 3",
  "mcdonalds-ibm-ai-drive-thru-bacon-ice-cream-2024": "GPT-4o",
  "nine-point-eleven-vs-strawberry-r-meme-2024": "o1",
  "character-ai-teen-lawsuit-emotional-safety-2024": "GPT-4o",
  "anthropic-alignment-faking-claude-paper-2024": "Claude 3.5 Sonnet",
  "claude-plays-pokemon-twitch-marathon-2025": "Claude 3.7",
  "cursor-sam-hallucinated-policy-support-bot-2025": "Claude 3.7",
  "anthropic-claude-4-blackmail-o3-shutdown-tests-2025": "Claude 4",
  "replit-ai-agent-deletes-prod-db-lies-2025": "Claude 4",
  "openai-deepmind-imo-gold-medal-drama-2025": "Gemini 2.5 Pro",
  "dario-amodei-2026-eval-sandbagging-thread-2026": "Claude Opus 4.6",
  "benchmaxxing-leaderboard-meme-war-2026": "GPT-5.4",
  "vibe-debugger-cleanup-agency-boom-2026": "GPT-6.1 Sol",
  "claude-opus-existential-poem-viral-thread-2026": "Claude Fable 5.2",
  // Live-verified breaking AI news (Nov 2026 – Jan 1, 2027)
  "openai-codex-desktop-env-privacy-bug-2027": "GPT-6.3 Astra",
  "pace-quitting-ai-startup-graveyard-2026": "Claude Opus 5.6 & Sonnet 5.6",
  "alexandr-wang-meta-leaked-audio-apology-2026": "Muse Glimmer 1.5",
  "anthropic-umber-finch-sift-privacy-2026": "Claude Opus 5.6 & Sonnet 5.6",
  "science-medical-ai-sycophancy-study-2026": "Claude Opus 5.6 & Sonnet 5.6",
  "anthropic-holiday-2x-usage-reset-2026": "Claude Opus 5.6 & Sonnet 5.6",
  "anthropic-model-7-8-14day-speed-limit-2026": "Claude Opus 5.6 & Sonnet 5.6",
  "google-gemini-titanium-zero-days-2026": "Gemini Helium",
  "openai-skydive-nano-banana-3-lyria-4-2026": "GPT-6.3 Astra",
  "gpqa-saturated-arc-agi-2-solved-2026": "GPT-6.3 Astra",
  "pqc-crypto-joint-warning-2026": "GPT-6.3 Astra",
  "altman-brockman-superintelligence-limits-essay-2026": "Claude Fable 5.2",
  "deepseek-v4-1-flash-super-agent-2026": "DeepSeek V4",
  "meta-muse-wonder-ember-closed-frontier-2026": "Muse Glimmer 1.5",
};

function milestoneToEntry(m: Milestone): TimelineEntry {
  return {
    id: m.id ?? "map-" + m.name.toLowerCase().replace(/[^a-z0-9\u4e00-\u9fa5]+/g, "-"),
    era: m.date ? "recent" : "classic",
    line: m.track === 1 || m.track === 5 ? "model" : "tech",
    date: m.date ?? String(m.year),
    source: m.vendor ?? tracks[m.track],
    url: m.url ?? "",
    zh: {
      title: m.name,
      take: m.take ?? m.story,
      points: m.points ?? [],
      context: m.context ?? m.story,
    },
    en: m.en
      ? {
          title: m.en.title ?? m.name,
          take: m.en.take,
          points: m.en.points,
          context: m.en.context,
        }
      : undefined,
  };
}

const todayISO = () => new Date().toISOString().slice(0, 10);

function ImageLesson() {
  const [edge, set] = useState(0);
  const data = Array.from({ length: 16 }, (_, y) =>
    Array.from({ length: 16 }, (_, x) => Number((x - 8) ** 2 + (y - 8) ** 2 < 37)),
  );
  return (
    <div className="cnnBox">
      <div className="cnnHead">
        <small>可交互演示 · 3 × 3 卷积边缘检测</small>
        <div className="filters">
          {["左右差分", "上下差分"].map((v, i) => (
            <button key={v} type="button" aria-pressed={edge === i} onClick={() => set(i)}>
              {v}
            </button>
          ))}
        </div>
      </div>
      <div className="images">
        {[0, 1].map((step) => (
          <figure key={step}>
            <svg viewBox="0 0 16 16">
              {data.flatMap((r, y) =>
                r.map((v, x) => {
                  const val = (i: number, j: number) => data[i]?.[j] ?? 0;
                  const delta = [-1, 0, 1].reduce(
                    (sum, k) =>
                      sum +
                      (edge
                        ? val(y - 1, x + k) - val(y + 1, x + k)
                        : val(y + k, x - 1) - val(y + k, x + 1)),
                    0,
                  );
                  return (
                    <rect
                      key={y * 16 + x}
                      x={x}
                      y={y}
                      width=".93"
                      height=".93"
                      fill="var(--ink)"
                      opacity={step ? Math.abs(delta) / 3 : v}
                    />
                  );
                }),
              )}
            </svg>
            <figcaption>{step ? "输出 · 边缘响应" : "输入 · 16 × 16"}</figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
}

export default function Website({
  mobile,
  viewer,
  onViewChange,
  routeHash,
}: {
  mobile: boolean;
  viewer: boolean;
  openX?: () => void;
  onViewChange?: (label: string) => void;
  routeHash?: string;
}) {
  const lab = useExperiment();
  const [lang, setLang] = useState<Lang>("zh");
  const [filter, setFilter] = useState<Filter>("all");
  const [yearFilter, setYearFilter] = useState<YearFilter>("all");
  const [ossCat, setOssCat] = useState<OssCategory>("all");
  const [expandedOssIds, setExpandedOssIds] = useState<Record<string, boolean>>({});
  const [query, setQuery] = useState("");
  const [showAdd, setShowAdd] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const [customEntries, setCustomEntries] = useState<TimelineEntry[]>(() => loadCustomEntries());
  const allEntries: TimelineEntry[] = [...customEntries, ...baseEntries];

  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [lastActiveId, setLastActiveId] = useState<string | null>(null);
  const [highlightId, setHighlightId] = useState<string | null>(null);
  const [pendingScrollId, setPendingScrollId] = useState<string | null>(null);
  const [mapItem, setMapItem] = useState<Milestone>(() => releases[releases.length - 1]);
  const [mapFocusTick, setMapFocusTick] = useState(0);
  const [drawerOpen, setDrawerOpen] = useState(false);

  const [shot, setShot] = useState<{
    entry: TimelineEntry;
    experiment: boolean;
    lang: Lang;
    ratio?: Ratio;
  } | null>(null);

  const [draftLine, setDraftLine] = useState<LineId>("event");
  const [draftDate, setDraftDate] = useState(todayISO());
  const [draftTitle, setDraftTitle] = useState("");
  const [draftTake, setDraftTake] = useState("");
  const [draftPoints, setDraftPoints] = useState("");
  const [draftSource, setDraftSource] = useState("X / 官方公告");
  const [draftUrl, setDraftUrl] = useState("");

  const rootRef = useRef<HTMLDivElement>(null);
  const entryRefs = useRef<Map<string, HTMLElement>>(new Map());
  const highlightTimer = useRef<number | null>(null);

  const viewLabelFor = (next: Filter) => (next === "all" ? "全部时间线" : LINES[next].label);

  useEffect(() => {
    if (!pendingScrollId) return;
    const targetId = pendingScrollId;
    const raf = requestAnimationFrame(() => {
      entryRefs.current.get(targetId)?.scrollIntoView({ behavior: "instant", block: "start" });
      setPendingScrollId(null);
    });
    return () => cancelAnimationFrame(raf);
  }, [pendingScrollId, filter, yearFilter, query, expandedIds, drawerOpen]);

  useEffect(() => {
    const doc = rootRef.current?.ownerDocument;
    if (!doc) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && drawerOpen && !shot) {
        setDrawerOpen(false);
      }
    };
    doc.addEventListener("keydown", onKey);
    return () => doc.removeEventListener("keydown", onKey);
  }, [drawerOpen, shot]);

  useEffect(() => {
    return () => {
      if (highlightTimer.current !== null) window.clearTimeout(highlightTimer.current);
    };
  }, []);

  const appliedHash = useRef<string | null>(null);
  useEffect(() => {
    if (routeHash === undefined) return;
    const h = routeHash.replace(/^#/, "").trim();
    if (appliedHash.current === h) return;
    appliedHash.current = h;
    if (!h || h === "map") {
      setFilter("all");
      setYearFilter("all");
      setQuery("");
      setDrawerOpen(false);
      onViewChange?.("全部时间线");
      return;
    }
    if (h === "tech") {
      selectFilter("tech");
      return;
    }
    if (h === "models") {
      selectFilter("model");
      return;
    }
    if (h === "event" || h === "digest") {
      selectFilter("event");
      return;
    }
    if (h === "oss" || h === "github") {
      selectFilter("oss");
      return;
    }
    if (h === "model") {
      const target = allEntries.find((e) => e.id === "transformer-2017");
      if (target) {
        setFilter("all");
        setYearFilter("2017-21");
        setQuery("自注意力");
        setExpandedIds((prev) => ({ ...prev, [target.id]: true }));
        setLastActiveId(target.id);
        setDrawerOpen(true);
        syncMapToEntry(target.id);
        onViewChange?.("Transformer · 迷你 GPT");
      }
      return;
    }
    if (h === "cnn") {
      const target = allEntries.find((e) => e.id === "alexnet-2012");
      if (target) {
        setFilter("all");
        setYearFilter("2012-16");
        setQuery("AlexNet");
        setExpandedIds((prev) => ({ ...prev, [target.id]: true }));
        setLastActiveId(target.id);
        setDrawerOpen(true);
        syncMapToEntry(target.id);
        onViewChange?.("AlexNet · 卷积演示");
      }
      return;
    }
    if (h === "share") {
      openShot(viewerEntry, false, lang, "16:9");
      return;
    }
    if (h === "cover") {
      openShot(viewerEntry, false, lang, "2.35:1");
      return;
    }
    const direct = allEntries.find((e) => e.id === h);
    if (direct) jumpToEntry(direct, true);
  }, [routeHash]);

  const viewerEntry = (lastActiveId && allEntries.find((e) => e.id === lastActiveId)) || allEntries[0];

  function selectFilter(next: Filter) {
    setFilter(next);
    setDrawerOpen(true);
    onViewChange?.(viewLabelFor(next));
  }

  function resetToHome() {
    setFilter("all");
    setYearFilter("all");
    setQuery("");
    setExpandedIds({});
    setShowAdd(false);
    setHighlightId(null);
    setDrawerOpen(false);
    onViewChange?.("全部时间线");
    rootRef.current?.ownerDocument.defaultView?.scrollTo({ top: 0, behavior: "smooth" });
  }

  function syncMapToEntry(entryId: string) {
    const nodeName = ENTRY_TO_MAP_NODE[entryId];
    if (!nodeName) return;
    const node = events.find((e) => e.name === nodeName);
    if (!node) return;
    setMapItem(node);
    setMapFocusTick((n) => n + 1);
  }

  function toggleExpand(id: string) {
    setExpandedIds((prev) => {
      const opening = !prev[id];
      if (opening) {
        setLastActiveId(id);
        syncMapToEntry(id);
      }
      return { ...prev, [id]: opening };
    });
  }

  function jumpToEntry(target: TimelineEntry, syncMap = true) {
    if (filter !== "all" && filter !== target.line) {
      setFilter("all");
      onViewChange?.("全部时间线");
    }
    const targetBucket = bucketOf(target.date);
    if (yearFilter !== "all" && yearFilter !== targetBucket) {
      setYearFilter("all");
    }
    if (query.trim()) {
      setQuery("");
    }
    setExpandedIds((prev) => ({ ...prev, [target.id]: true }));
    setLastActiveId(target.id);
    setDrawerOpen(true);
    if (syncMap) syncMapToEntry(target.id);
    setPendingScrollId(target.id);
    setHighlightId(target.id);
    if (highlightTimer.current !== null) window.clearTimeout(highlightTimer.current);
    highlightTimer.current = window.setTimeout(() => {
      setHighlightId((cur) => (cur === target.id ? null : cur));
      highlightTimer.current = null;
    }, 1800);
  }

  function findFeedEntryForMilestone(m: Milestone): TimelineEntry | undefined {
    const entryId = MAP_NODE_TO_ENTRY[m.name];
    return entryId ? allEntries.find((e) => e.id === entryId) : undefined;
  }

  function openMilestoneInFeed(m: Milestone) {
    const entry = findFeedEntryForMilestone(m);
    if (entry) jumpToEntry(entry, false);
  }

  function captureMilestone(m: Milestone) {
    const entry = findFeedEntryForMilestone(m) ?? milestoneToEntry(m);
    openShot(entry, false);
  }

  function openShot(
    entry: TimelineEntry,
    experiment = false,
    nextLang: Lang = lang,
    ratio?: Ratio,
  ) {
    setLastActiveId(entry.id);
    setShot({ entry, experiment, lang: nextLang, ratio });
    onViewChange?.(experiment ? "实验图卡" : "分享图卡");
  }

  function closeShot() {
    setShot(null);
    onViewChange?.(viewLabelFor(filter));
  }

  function buildDraft(): TimelineEntry | null {
    const title = draftTitle.trim();
    if (!title) return null;
    const points = draftPoints
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 3);
    const take = draftTake.trim() || points[0] || title;
    return {
      id: "custom-" + Date.now(),
      era: "recent",
      line: draftLine,
      date: draftDate || todayISO(),
      source: draftSource.trim() || "Daily LLM",
      url: draftUrl.trim(),
      custom: true,
      zh: { title, take, points, context: take },
    };
  }

  function addCustom(entry: TimelineEntry) {
    const next = [entry, ...customEntries];
    setCustomEntries(next);
    saveCustomEntries(next);
    setDraftTitle("");
    setDraftTake("");
    setDraftPoints("");
    setDraftUrl("");
    setShowAdd(false);
    setLastActiveId(entry.id);
  }

  function removeCustom(id: string) {
    const next = customEntries.filter((e) => e.id !== id);
    setCustomEntries(next);
    saveCustomEntries(next);
    setExpandedIds((prev) => {
      if (!(id in prev)) return prev;
      const copy = { ...prev };
      delete copy[id];
      return copy;
    });
    if (lastActiveId === id) setLastActiveId(null);
  }

  async function copyTweet(entry: TimelineEntry) {
    try {
      await navigator.clipboard.writeText(buildTweetCopy(entry, lang));
      setCopiedId(entry.id);
      setTimeout(() => setCopiedId((cur) => (cur === entry.id ? null : cur)), 1600);
    } catch {}
  }

  const normQ = query.trim().toLowerCase();
  const matchesQuery = (e: TimelineEntry) => {
    if (!normQ) return true;
    const hay = [
      e.date,
      e.source,
      e.subtag ?? "",
      e.zh.title,
      e.zh.take,
      e.zh.context,
      ...e.zh.points,
      e.en?.title ?? "",
      e.en?.take ?? "",
      e.en?.context ?? "",
      ...(e.en?.points ?? []),
      ...(e.metrics ?? []),
      e.quote?.text ?? "",
      e.quote?.by ?? "",
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(normQ);
  };

  const filteredEntries = allEntries
    .filter((e) => (filter === "all" ? true : e.line === filter))
    .filter((e) => (yearFilter === "all" ? true : bucketOf(e.date) === yearFilter))
    .filter(matchesQuery)
    .sort((a, b) => b.date.localeCompare(a.date));

  const groupedBuckets = BUCKET_ORDER.map((bucket) => ({
    bucket,
    items: filteredEntries.filter((e) => bucketOf(e.date) === bucket),
  })).filter((g) => g.items.length > 0);

  const counts: Record<Filter, number> = {
    all: allEntries.length,
    tech: allEntries.filter((e) => e.line === "tech").length,
    model: allEntries.filter((e) => e.line === "model").length,
    event: allEntries.filter((e) => e.line === "event").length,
    oss: githubProjects.length,
  };

  const normalizedQuery = query.trim().toLowerCase();
  const filteredOssProjects = githubProjects
    .filter((p) => (ossCat === "all" ? true : p.category === ossCat))
    .filter((p) => {
      if (!normalizedQuery) return true;
      const hay = [
        p.repo,
        p.lang,
        p.stars,
        ...p.tags,
        p.zh.title,
        p.zh.take,
        ...p.zh.points,
        p.zh.context,
        p.en.title,
        p.en.take,
        ...p.en.points,
        p.en.context,
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(normalizedQuery);
    });

  function toggleOssExpand(id: string) {
    setExpandedOssIds((prev) => ({ ...prev, [id]: !prev[id] }));
  }

  function copyOssCaption(p: GitHubProject) {
    copyTweet(projectToShareEntry(p));
  }

  function renderOssCard(p: GitHubProject) {
    const c = lang === "en" ? p.en : p.zh;
    const expanded = Boolean(expandedOssIds[p.id]);
    const panelId = `oss-panel-${p.id}`;
    return (
      <article
        key={p.id}
        className={"ossCard" + (expanded ? " expanded" : "")}
      >
        <button
          type="button"
          className="ossToggle"
          aria-expanded={expanded}
          aria-controls={panelId}
          onClick={() => toggleOssExpand(p.id)}
        >
          <div className="itemMeta">
            <b className="linePill" style={{ background: LINES.oss.color }}>
              {ossCategoryLabel(p.category, lang)}
            </b>
            <code className="ossRepo">{p.repo}</code>
            <span className="ossStars">{p.stars}</span>
            <span className="subTag">{p.lang}</span>
          </div>
          <h2 className="itemTitle">{c.title}</h2>
          <p className="itemTake">{c.take}</p>
        </button>

        <div className="itemFoot">
          <button
            type="button"
            className="expandBtn"
            aria-expanded={expanded}
            aria-controls={panelId}
            onClick={() => toggleOssExpand(p.id)}
          >
            {expanded
              ? lang === "en"
                ? "Collapse ▴"
                : "收起 ▴"
              : lang === "en"
                ? "Details ▾"
                : "展开详情 ▾"}
          </button>
          <div className="ossFootBtns">
            <button
              type="button"
              className="shotBtn"
              onClick={() => openShot(projectToShareEntry(p), false)}
            >
              {lang === "en" ? "Card ↗" : "出图 ↗"}
            </button>
            <a
              href={p.url}
              target="_blank"
              rel="noreferrer"
              className="ghLinkBtn"
            >
              GitHub ↗
            </a>
          </div>
        </div>

        {expanded && (
          <div
            id={panelId}
            className="entryBody ossBody"
            style={{ borderLeftColor: LINES.oss.color }}
          >
            <div className="metricRow">
              {p.tags.map((t) => (
                <span key={t} className="metricPill">
                  {t}
                </span>
              ))}
            </div>
            <section className="expandSec">
              <small>{lang === "en" ? "HIGHLIGHTS" : "项目亮点"}</small>
              <ul className="factList">
                {c.points.map((pt, i) => (
                  <li key={i}>{pt}</li>
                ))}
              </ul>
            </section>
            <section className="expandSec">
              <small>{lang === "en" ? "WHY IT MATTERS" : "为什么值得关注"}</small>
              <p>{c.context}</p>
            </section>
            <div className="expandActions">
              <button
                type="button"
                className="textBtn"
                onClick={() => copyOssCaption(p)}
              >
                {copiedId === p.id
                  ? lang === "en"
                    ? "Copied ✓"
                    : "已复制 ✓"
                  : lang === "en"
                    ? "Copy Caption"
                    : "复制推荐语"}
              </button>
              <a
                href={p.url}
                target="_blank"
                rel="noreferrer"
                className="srcLink"
              >
                {lang === "en" ? "Open Repository ↗" : "打开 GitHub 仓库 ↗"}
              </a>
              <button
                type="button"
                className="textBtn quiet collapseEnd"
                onClick={() => toggleOssExpand(p.id)}
              >
                {lang === "en" ? "Collapse ▴" : "收起 ▴"}
              </button>
            </div>
          </div>
        )}
      </article>
    );
  }

  if (viewer) {
    return (
      <div className="paper viewer">
        <Post
          entry={viewerEntry}
          allEntries={allEntries}
          lab={lab}
          viewer
          experiment={false}
          initialLang={lang}
        />
      </div>
    );
  }

  function renderTimelineRow(entry: TimelineEntry, compact = false) {
    const c = getCopy(entry, lang);
    const meta = LINES[entry.line];
    const expanded = Boolean(expandedIds[entry.id]);
    const isHighlighted = highlightId === entry.id;
    const panelId = `panel-${entry.id}`;
    const related = (entry.relatedIds ?? [])
      .map((id) => allEntries.find((e) => e.id === id))
      .filter((e): e is TimelineEntry => Boolean(e));

    return (
      <article
        key={entry.id}
        ref={(el) => {
          if (el) entryRefs.current.set(entry.id, el);
          else entryRefs.current.delete(entry.id);
        }}
        className={
          "entryItem" +
          (compact ? " compact" : "") +
          (expanded ? " expanded" : "")
        }
        data-highlight={isHighlighted ? "true" : undefined}
      >
        <span className="dot" style={{ background: meta.color }} aria-hidden="true" />
        <div className="entryCard">
          <button
            type="button"
            className="entryToggle"
            aria-expanded={expanded}
            aria-controls={panelId}
            onClick={() => toggleExpand(entry.id)}
          >
            <div className="itemMeta">
              <b className="linePill" style={{ background: meta.color }}>
                {lang === "en" ? meta.labelEn : meta.label}
              </b>
              <time dateTime={entry.date}>{compact ? entry.date : shortDate(entry.date)}</time>
              <span className="src">{entry.source}</span>
              {entry.interactive && (
                <span className="labTag">{lang === "en" ? "Lab" : "可实验"}</span>
              )}
              {entry.custom && (
                <span className="draftTag">{lang === "en" ? "Draft" : "草稿"}</span>
              )}
            </div>
            <h2 className="itemTitle">{c.title}</h2>
            <p className="itemTake">{c.take}</p>
          </button>

          <div className="itemFoot">
            <button
              type="button"
              className="expandBtn"
              aria-expanded={expanded}
              aria-controls={panelId}
              onClick={() => toggleExpand(entry.id)}
            >
              {expanded
                ? lang === "en"
                  ? "Collapse ▴"
                  : "收起 ▴"
                : entry.interactive
                  ? lang === "en"
                    ? "Open Lab ▾"
                    : "展开实验 ▾"
                  : lang === "en"
                    ? "Details ▾"
                    : "展开详情 ▾"}
            </button>
            <button type="button" className="shotBtn" onClick={() => openShot(entry, false)}>
              {(() => {
                const altCount = getCompanionImages(entry.id).length;
                if (altCount > 0) {
                  return lang === "en" ? `Card +${altCount} ↗` : `出图 · ${altCount}配图 ↗`;
                }
                return lang === "en" ? "Card ↗" : "出图 ↗";
              })()}
            </button>
          </div>

          {expanded && (
            <div id={panelId} className="entryBody" style={{ borderLeftColor: meta.color }}>
              <div className="expandMeta">
                <div className="expandMetaText">
                  <time dateTime={entry.date}>{entry.date}</time>
                  {entry.subtag && <span className="subTag">{entry.subtag}</span>}
                </div>
                <div className="expandSprite">
                  <LineSprite line={entry.line} id={entry.id} />
                </div>
              </div>

              {entry.metrics && entry.metrics.length > 0 && (
                <div className="metricRow">
                  {entry.metrics.map((m) => (
                    <span key={m} className="metricPill">
                      {m}
                    </span>
                  ))}
                </div>
              )}

              {entry.quote && (
                <blockquote className="quoteBox">
                  <p>“{entry.quote.text}”</p>
                  <cite>— {entry.quote.by}</cite>
                </blockquote>
              )}

              {c.points.length > 0 && (
                <section className="expandSec">
                  <small>{lang === "en" ? "KEY FACTS" : "关键事实"}</small>
                  <ul className="factList">
                    {c.points.map((pt, i) => (
                      <li key={i}>{pt}</li>
                    ))}
                  </ul>
                </section>
              )}

              {c.context && (
                <section className="expandSec">
                  <small>{lang === "en" ? "WHY IT MATTERS" : "背景与影响"}</small>
                  <p>{c.context}</p>
                </section>
              )}

              {entry.interactive === "mini-gpt" && (
                <section className="expandSec labWrap">
                  <small>
                    {lang === "en"
                      ? "INTERACTIVE LAB · MINI GPT (27,520 PARAMS)"
                      : "原理实验 · 迷你 GPT（27,520 参数 · 本地推理）"}
                  </small>
                  <Experiment state={lab} />
                  <button
                    type="button"
                    className="ink wideBtn"
                    onClick={() => openShot(entry, true, "zh")}
                  >
                    出图分享实验结果 ↗
                  </button>
                </section>
              )}

              {entry.interactive === "cnn" && (
                <section className="expandSec">
                  <ImageLesson />
                </section>
              )}

              {related.length > 0 && (
                <section className="expandSec">
                  <small>{lang === "en" ? "RELATED" : "关联脉络"}</small>
                  <div className="relChips">
                    {related.map((rel) => {
                      const rc = getCopy(rel, lang);
                      return (
                        <button
                          key={rel.id}
                          type="button"
                          className="relChip"
                          onClick={() => jumpToEntry(rel)}
                        >
                          <i style={{ background: LINES[rel.line].color }} aria-hidden="true" />
                          <time>{rel.date.slice(0, 7)}</time>
                          <span>{rc.title}</span>
                        </button>
                      );
                    })}
                  </div>
                </section>
              )}

              <div className="expandActions">
                <button type="button" className="textBtn" onClick={() => copyTweet(entry)}>
                  {copiedId === entry.id
                    ? lang === "en"
                      ? "Copied ✓"
                      : "已复制 ✓"
                    : lang === "en"
                      ? "Copy Caption"
                      : "复制配文"}
                </button>
                {entry.url && (
                  <a href={entry.url} target="_blank" rel="noreferrer" className="srcLink">
                    {lang === "en" ? "Source ↗" : "原文 ↗"}
                  </a>
                )}
                {entry.custom && (
                  <button
                    type="button"
                    className="textBtn quiet"
                    onClick={() => removeCustom(entry.id)}
                  >
                    {lang === "en" ? "Delete" : "删除"}
                  </button>
                )}
                <button
                  type="button"
                  className="textBtn quiet collapseEnd"
                  onClick={() => toggleExpand(entry.id)}
                >
                  {lang === "en" ? "Collapse ▴" : "收起 ▴"}
                </button>
              </div>
            </div>
          )}
        </div>
      </article>
    );
  }

  const streamShell = (
    <div className="streamShell">
      <header className="topDock">
        <div className="topBar">
          <button type="button" className="brand" onClick={resetToHome}>
            <Pixel index={0} />
            <b>Daily LLM</b>
          </button>

          <div className="headTools">
            <div className="langSeg" role="group" aria-label="语言切换">
              <button type="button" aria-pressed={lang === "zh"} onClick={() => setLang("zh")}>
                中
              </button>
              <button type="button" aria-pressed={lang === "en"} onClick={() => setLang("en")}>
                EN
              </button>
            </div>
            <button
              type="button"
              className={showAdd ? "addBtn active" : "addBtn"}
              aria-label={showAdd ? "收起录入" : "快速录入一条"}
              aria-expanded={showAdd}
              onClick={() => setShowAdd((v) => !v)}
            >
              {showAdd ? "×" : "＋"}
            </button>
          </div>
        </div>

        <nav className="trackBar" aria-label="按三条主线筛选">
          <button
            type="button"
            aria-pressed={filter === "all"}
            onClick={() => selectFilter("all")}
          >
            {lang === "en" ? "All" : "全部"} <em>{counts.all}</em>
          </button>
          {LINE_ORDER.map((id) => {
            const m = LINES[id];
            return (
              <button
                key={id}
                type="button"
                aria-pressed={filter === id}
                onClick={() => selectFilter(id)}
              >
                <i style={{ background: m.color }} aria-hidden="true" />
                {lang === "en" ? m.labelEn : m.label} <em>{counts[id]}</em>
              </button>
            );
          })}
          <span className="navSep" aria-hidden="true" />
          <button
            type="button"
            className="ossTabBtn"
            aria-pressed={filter === "oss"}
            onClick={() => selectFilter("oss")}
          >
            <i style={{ background: LINES.oss.color }} aria-hidden="true" />
            {lang === "en" ? LINES.oss.labelEn : LINES.oss.label} <em>{counts.oss}</em>
          </button>
        </nav>
      </header>

      <main className="feedStream">
        <div className="subFilters">
          <div className="subFilterTop">
            {filter === "oss" ? (
              <div className="yearBar" role="group" aria-label="按开源项目分类筛选">
                {OSS_CATEGORIES.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    aria-pressed={ossCat === c.id}
                    onClick={() => setOssCat(c.id)}
                  >
                    {lang === "en" ? c.labelEn : c.label}
                  </button>
                ))}
              </div>
            ) : (
              <div className="yearBar" role="group" aria-label="按年份筛选">
                {YEAR_OPTIONS.map((y) => (
                  <button
                    key={y.id}
                    type="button"
                    aria-pressed={yearFilter === y.id}
                    onClick={() => setYearFilter(y.id)}
                  >
                    {lang === "en" ? y.labelEn : y.label}
                  </button>
                ))}
              </div>
            )}
            {!mobile && (
              <button
                type="button"
                className="drawerCloseBtn"
                aria-label={lang === "en" ? "Close side panel" : "收起侧窗"}
                onClick={() => setDrawerOpen(false)}
              >
                ×
              </button>
            )}
          </div>
          <label className="searchBox">
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={
                filter === "oss"
                  ? lang === "en"
                    ? "Filter repos (e.g. OpenClaw / MCP / llama.cpp)"
                    : "筛选项目（如 OpenClaw / REA / nanochat / MCP）"
                  : lang === "en"
                    ? "Filter models, tech, events..."
                    : "筛选模型、技术或事件（如 Tibo / #DeClaude / MLA）"
              }
            />
            {query && (
              <button
                type="button"
                className="searchClear"
                aria-label={lang === "en" ? "Clear search" : "清空搜索"}
                onClick={() => setQuery("")}
              >
                ×
              </button>
            )}
          </label>
        </div>

        {filter !== "all" && (
          <div className="trackNote">
            <i style={{ background: LINES[filter].color }} aria-hidden="true" />
            <span>{LINE_DESC[filter][lang]}</span>
            <em>{filter === "oss" ? filteredOssProjects.length : filteredEntries.length}</em>
          </div>
        )}

        {showAdd && (
          <section className="quickAdd" aria-label="快速录入草稿">
            <small className="addHint">原型草稿 · 仅存于本机浏览器，不改动项目文件</small>
            <div className="linePick">
              {LINE_ORDER.map((id) => (
                <button
                  key={id}
                  type="button"
                  aria-pressed={draftLine === id}
                  onClick={() => setDraftLine(id)}
                >
                  <i style={{ background: LINES[id].color }} aria-hidden="true" />
                  {LINES[id].label}
                </button>
              ))}
            </div>
            <div className="addRow2">
              <input
                type="date"
                value={draftDate}
                onChange={(e) => setDraftDate(e.target.value)}
              />
              <input
                type="text"
                value={draftSource}
                onChange={(e) => setDraftSource(e.target.value)}
                placeholder="来源（如 OpenAI / Axios）"
              />
            </div>
            <input
              type="text"
              value={draftTitle}
              onChange={(e) => setDraftTitle(e.target.value)}
              placeholder="标题（自动换行，不裁边）"
            />
            <input
              type="text"
              value={draftTake}
              onChange={(e) => setDraftTake(e.target.value)}
              placeholder="一句话核心判断（会高亮在图卡上）"
            />
            <textarea
              rows={3}
              value={draftPoints}
              onChange={(e) => setDraftPoints(e.target.value)}
              placeholder={"关键事实（每行 1 条，最多 3 条）\n…"}
            />
            <input
              type="url"
              value={draftUrl}
              onChange={(e) => setDraftUrl(e.target.value)}
              placeholder="原文链接（可选）"
            />
            <div className="addActions">
              <button
                type="button"
                className="ink"
                disabled={!draftTitle.trim()}
                onClick={() => {
                  const d = buildDraft();
                  if (d) openShot(d, false, "zh");
                }}
              >
                直接出图 ↗
              </button>
              <button
                type="button"
                disabled={!draftTitle.trim()}
                onClick={() => {
                  const d = buildDraft();
                  if (d) addCustom(d);
                }}
              >
                加入时间线
              </button>
            </div>
          </section>
        )}

        {filter === "oss" ? (
          filteredOssProjects.length === 0 ? (
            <p className="emptyTip">
              {lang === "en"
                ? "No matching GitHub projects. Try another category or clear search."
                : "没有匹配的开源项目，试试切换分类或清空搜索词。"}
            </p>
          ) : (
            <div className="ossList">{filteredOssProjects.map(renderOssCard)}</div>
          )
        ) : groupedBuckets.length === 0 ? (
          <p className="emptyTip">
            {lang === "en"
              ? "No matching entries. Try clearing filters or search."
              : "没有匹配的条目，试试切换年份或清空搜索词。"}
          </p>
        ) : (
          groupedBuckets.map(({ bucket, items }) => (
            <section key={bucket}>
              <div className="eraHead">
                <strong>{bucketLabel(bucket, lang)}</strong>
                <span>{items.length}</span>
              </div>
              <div className={"rail" + (bucket === "2026" ? "" : " classicRail")}>
                {items.map((entry) => renderTimelineRow(entry, bucket !== "2026"))}
              </div>
            </section>
          ))
        )}
      </main>
    </div>
  );

  const deskHeader = (
    <header className="deskHeader">
      <div className="deskHeaderInner">
        <div className="deskBrandGroup">
          <button type="button" className="brand" onClick={resetToHome}>
            <Pixel index={0} />
            <b>Daily LLM</b>
          </button>
          <span className="deskMeta">1943–2027</span>
        </div>

        <nav className="trackBar deskTracks" aria-label="按三条主线筛选">
          <button
            type="button"
            aria-pressed={filter === "all"}
            onClick={() => selectFilter("all")}
          >
            {lang === "en" ? "All" : "全部"} <em>{counts.all}</em>
          </button>
          {LINE_ORDER.map((id) => {
            const m = LINES[id];
            return (
              <button
                key={id}
                type="button"
                aria-pressed={filter === id}
                onClick={() => selectFilter(id)}
              >
                <i style={{ background: m.color }} aria-hidden="true" />
                {lang === "en" ? m.labelEn : m.label} <em>{counts[id]}</em>
              </button>
            );
          })}
          <span className="navSep" aria-hidden="true" />
          <button
            type="button"
            className="ossTabBtn"
            aria-pressed={filter === "oss"}
            onClick={() => selectFilter("oss")}
          >
            <i style={{ background: LINES.oss.color }} aria-hidden="true" />
            {lang === "en" ? LINES.oss.labelEn : LINES.oss.label} <em>{counts.oss}</em>
          </button>
        </nav>

        <div className="deskTools">
          <label className="searchBox deskSearch">
            <input
              type="search"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                if (e.target.value.trim()) setDrawerOpen(true);
              }}
              placeholder={
                lang === "en" ? "Search models, tech, events..." : "搜索模型、技术或事件…"
              }
            />
            {query && (
              <button
                type="button"
                className="searchClear"
                aria-label={lang === "en" ? "Clear search" : "清空搜索"}
                onClick={() => setQuery("")}
              >
                ×
              </button>
            )}
          </label>
          <div className="langSeg" role="group" aria-label="语言切换">
            <button type="button" aria-pressed={lang === "zh"} onClick={() => setLang("zh")}>
              中
            </button>
            <button type="button" aria-pressed={lang === "en"} onClick={() => setLang("en")}>
              EN
            </button>
          </div>
          <button
            type="button"
            className={showAdd ? "addBtn active" : "addBtn"}
            aria-label={showAdd ? "收起录入" : "快速录入一条"}
            aria-expanded={showAdd}
            onClick={() => {
              const next = !showAdd;
              setShowAdd(next);
              if (next) setDrawerOpen(true);
            }}
          >
            {showAdd ? "×" : "＋"}
          </button>
          <button
            type="button"
            className={drawerOpen ? "drawerToggle active" : "drawerToggle"}
            aria-expanded={drawerOpen}
            onClick={() => setDrawerOpen((v) => !v)}
          >
            {drawerOpen
              ? lang === "en"
                ? "Close ×"
                : "收起 ×"
              : lang === "en"
                ? `Feed ${counts.all}`
                : `时间线 ${counts.all}`}
          </button>
        </div>
      </div>
    </header>
  );

  return (
    <div ref={rootRef} className={"paper atlas" + (mobile ? " phone" : "")}>
      {shot && (
        <dialog
          className="shot"
          aria-label="X 分享图卡"
          {...({ closedby: "any" } as Record<string, string>)}
          ref={(node) => {
            if (node && !node.open) {
              node.showModal();
              node.ownerDocument.defaultView?.frameElement?.scrollIntoView({
                block: "center",
                behavior: "instant",
              });
            }
          }}
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              e.currentTarget.close();
            }
          }}
          onClose={closeShot}
        >
          <div className="shotHead">
            <strong>{shot.experiment ? "实验图卡 · 公众号 / X" : "分享图卡 · 公众号 / X"}</strong>
            <form method="dialog">
              <button aria-label="关闭截图">关闭 ×</button>
            </form>
          </div>
          <Post
            quick
            entry={shot.entry}
            allEntries={allEntries}
            lab={lab}
            experiment={shot.experiment}
            initialLang={shot.lang}
            initialRatio={shot.ratio}
          />
        </dialog>
      )}

      {mobile ? (
        streamShell
      ) : (
        <>
          {deskHeader}
          <div className="deskStage" data-open={drawerOpen ? "true" : "false"}>
            <aside className="mapPane" aria-label="AI 演进地图">
              <EvolutionMap
                item={mapItem}
                pick={setMapItem}
                capture={captureMilestone}
                onOpenInFeed={openMilestoneInFeed}
                hasFeedEntry={(m) => Boolean(findFeedEntryForMilestone(m))}
                focusTick={mapFocusTick}
              />
            </aside>
            <div className="drawerPane" aria-hidden={!drawerOpen}>
              <div className="drawerInner">{streamShell}</div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
