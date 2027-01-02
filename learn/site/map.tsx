import { useRef, useState, useEffect, type PointerEvent } from "react";
import { events, tracks, releases, type Milestone } from "./events";
import { Sprite, Valley } from "./landscape";

const lanes = [0, 1, 2, 5, 3, 4];
const dates = Array.from(new Set(events.map((e) => e.date ?? String(e.year))));
const end = dates.length - 1;
const slot = (e: Milestone) => dates.indexOf(e.date ?? String(e.year));
const byName = (name: string) => events.find((e) => e.name === name)!;
const latest = releases[releases.length - 1];
const edges: [string, string, string, boolean?][] = [
  ["反向传播", "AlexNet", "用反向传播训练卷积网络"],
  ["Transformer", "BERT", "使用编码器学习上下文"],
  ["Transformer", "GPT-2", "沿解码器方向发展"],
  ["Transformer", "ViT", "把词序列换成图像块"],
  ["ViT", "CLIP", "可用 ViT 作为视觉编码器"],
  ["ResNet", "CLIP", "另一种视觉编码器方案"],
  ["Transformer", "RT-1", "用序列建模生成机器人动作"],
  ["RT-1", "RT-2", "从机器人策略走向视觉语言动作模型"],
  ["CLIP", "RT-2", "图文对齐与视觉语言控制", true],
  ["GPT-4", "GPT-4o", "从图文输入扩展到语音交互"],
  ["JPEG", "JPEG AI", "传统编码与学习式编码", true],
  ["GPT-4o", "Gemini Live Duplex 1", "从多模态对话到边听边说", true],
  ["Gemini Live Duplex 1", "GPT-Live-1.2", "48 小时内两大厂正面对决全双工音视频", true],
  ["DeepSeek R1", "Gemini Helium", "从推理突破转向 Agent 低成本高吞吐", true],
  ["CLIP", "Muse Glimmer 1.5", "从图文对齐到端侧 30B 开源多模态 Agent", true],
  ["Claude Fable 5.2", "Claude Opus 5.6 & Sonnet 5.6", "从编程主力进阶到长时 Agent 与 3D 空间建模"],
  ["GPT-6.3 Astra", "Claude Opus 5.6 & Sonnet 5.6", "12 月旗舰编程与复杂任务正面对照", true],
  ["o1", "GPT-6.3 Astra", "复杂推理任务的不同阶段", true],
  ["DeepSeek R1", "Claude Fable 5.2", "复杂任务的不同技术路线", true],
  ["Claude Fable 5.2", "GPT-6.3 Astra", "同期编程与分析能力对照", true],
  ["GPT-6.3 Astra", "Gemini Live Duplex 1", "同月发布，分别聚焦专业任务与实时对话", true],
  ["GPT-3", "ChatGPT", "从提示示例到多轮对话", true],
  ["ChatGPT", "DeepSeek R1", "对话能力与推理能力对照", true],
  ["AlexNet", "ResNet", "深层视觉网络的演进", true],
  ["Transformer", "CLIP", "文本编码器利用 Transformer 表示文本"],
  ["GPT-2", "GPT-3", "扩大自回归语言模型规模"],
  ["GPT-3", "GPT-4", "语言模型向图文输入演进", true],
  ["Transformer", "FlashAttention", "分块驻留 SRAM 消除注意力显存瓶颈"],
  ["FlashAttention", "Gemini 2.5 Pro", "支撑百万级原生多模态长上下文"],
  ["GPT-4", "Claude 3.5 Sonnet", "编程与 Artifacts 交互体验对照", true],
  ["Claude 3.5 Sonnet", "Claude 4", "扩展思考结合终端自主编程"],
  ["Claude 4", "Claude Opus 4.6", "1M 上下文与自适应 max 深度思考"],
  ["Claude Opus 4.6", "Claude Fable 5.2", "高复杂度工程任务接力升级"],
  ["o1", "GPT-5", "快响应与深推理统一为一个旗舰"],
  ["GPT-5", "GPT-5.4", "融合 Codex 与原生 Computer Use"],
  ["GPT-5.4", "GPT-6.3 Astra", "复杂工具链与高阶研究持续迭代"],
  ["MoE", "DeepSeek-V3", "671B 稀疏专家 + MLA 极致性价比"],
  ["DeepSeek-V3", "DeepSeek R1", "在强基座上用 GRPO 激发推理"],
  ["Gemini 2.5 Pro", "Gemini 4 Argon", "稀疏 MoE 架构瞄准工程与防御"],
  ["Gemini 4 Argon", "Gemini Helium", "从旗舰推理走向低 Token 成本 Agent"],
  ["Llama 3", "Muse Glimmer 1.5", "开源权重走向单卡 30B 1M 端侧 Agent", true],
  ["LLaMA", "Llama 3", "从 1.4T 研究权重飞跃至 15T 商用基座"],
  ["Llama 3", "Llama 4", "从纯稠密路线转向早期融合多模态 MoE"],
  ["Llama 4", "Muse Glimmer 1.5", "开源多模态进一步压进单卡 30B", true],
  ["Mistral 7B", "Mixtral 8x7B", "将 7B 效率思路扩展至 8 专家稀疏 MoE"],
  ["Mixtral 8x7B", "MoE", "推动稀疏专家路由进入开源主流"],
  ["Gemini 1.5 Pro", "Gemini 2.5 Pro", "百万上下文叠加深度推理"],
  ["Gemini 2.5 Pro", "Gemini 3", "原生音视频与多模态速度跃升"],
  ["Gemini 3", "Gemini 4 Argon", "稀疏 MoE 瞄准工程与防御旗舰"],
  ["DeepSeek-V2", "DeepSeek-V3", "MLA 叠加 FP8 训练推至 671B 规模"],
  ["DeepSeek R1", "DeepSeek V4", "从开源推理冲击波演进至 1M 上下文"],
  ["Claude 3", "Claude 3.5 Sonnet", "代码质量与 Artifacts 引发开发者迁移"],
  ["Claude 3.5 Sonnet", "Claude 3.7", "首发混合思考与 Claude Code 预览"],
  ["Claude 3.7", "Claude 4", "扩展思考正式耦合长程终端编程"],
  ["Claude 4", "Claude 4.5", "强化持续数小时的编码与操机可靠性"],
  ["Claude 4.5", "Claude Opus 4.6", "1M 上下文与 max 自适应思考"],
  ["Claude Opus 4.6", "Claude Fable 5", "迈入 Claude 5 常驻思考世代"],
  ["Claude Fable 5", "Claude Fable 5.2", "修复出口合规后加速双线迭代"],
  ["o1", "o3", "引入标准 reasoning_effort 推理档位"],
  ["o3", "GPT-5", "快慢思考统一为一个自动路由旗舰"],
  ["GPT-5.4", "GPT-6.1 Sol", "升级 GPT-6 星座家族编程与操机"],
  ["GPT-6.1 Sol", "GPT-6.3 Astra", "12 月旗舰热修替换"],
  ["Grok 3", "Grok 4", "扩建 Colossus 集群强化科研推理"],
  ["Grok 4", "Grok 4.7", "参战九月最拥挤发版月"],
  ["Qwen 2.5", "Qwen 3", "全尺寸开源加入混合思考开关"],
  ["Qwen 3", "Qwen4-35B", "演进为 1M 上下文混合线性 + 稀疏注意力"],
  ["DeepSeek-V3", "Kimi K3", "2.8T 巨型 MoE 聚焦长程编程与深度研究", true],
  ["Stable Diffusion", "FLUX.1", "DiT + Flow Matching 攻克手部与文字"],
  ["Sora", "Veo 3", "补齐原生对白与音效的同步视频生成"],
  ["Veo 3", "Genie 4", "从被动视频跃迁为实时交互 3D 世界"],
  ["Adam", "Muon", "牛顿-舒尔茨正交化矩阵优化器"],
  ["GPT-4o", "GPT-4.5", "高情商无监督预训练规模极限"],
  ["GPT-4.5", "GPT-5", "从昂贵稠密转向统一路由快慢思考"],
  ["DeepSeek-V3", "Doubao Seed 2", "豆包全模态生态破 500 亿 ARR", true],
  ["AlphaGo", "AlphaGenome 2", "AI for Science 迈向单细胞基因组", true],
  ["信息论", "反向传播", "交叉熵损失与梯度优化奠定基础", true],
  ["感知机", "反向传播", "从单层线性分类迈向多层可训网络"],
  ["LSTM", "Seq2Seq", "循环网络组合编码-解码与注意力"],
  ["Seq2Seq", "Transformer", "抛弃循环结构、完全转向自注意力"],
  ["ResNet", "U-Net", "跳跃连接保留多尺度空间细节", true],
  ["U-Net", "DDPM", "作为早期扩散模型核心去噪骨干"],
  ["DDPM", "Stable Diffusion", "从像素扩散迁移至低维潜空间扩散"],
  ["PPO", "ChatGPT", "作为 RLHF 核心强化学习优化器"],
  ["AlphaGo", "AlphaFold 2", "从博弈搜索跨越到科学发现", true],
  ["AlphaFold 2", "AlphaGenome 2", "从蛋白质结构延伸至 DNA 调控预测"],
  ["Scaling Laws", "Chinchilla", "修正参数与数据量最优配比"],
  ["GPT-3", "PaLM", "规模与架构组件升级（SwiGLU+RoPE）", true],
  ["ReAct", "MCP", "从思考-行动循环演进为标准化工具协议"],
  ["Stable Diffusion", "ControlNet", "为扩散模型注入零卷积空间条件控制"],
  ["ViT", "SAM", "从图像块分类走向提示式万物分割"],
  ["CLIP", "LLaVA", "将视觉编码器接入开源语言模型"],
  ["LLaVA", "GPT-4o", "从拼接式视觉语言助手走向原生多模态", true],
  ["AlphaFold 2", "AlphaFold 3", "从蛋白质扩展至 DNA/RNA/小分子复合物"],
  ["Gemini 1.5 Pro", "Gemma", "同源研究权重下沉为轻量开源模型"],
  ["McCulloch-Pitts", "感知机", "引入可学习权重规则迈向第一台感知机"],
  ["Hopfield", "反向传播", "推动联结主义穿越寒冬并走向多层误差反传", true],
  ["Hopfield", "DBN", "经玻尔兹曼机演化出逐层无监督 RBM 预训练"],
  ["反向传播", "DBN", "预训练后用全局反向传播微调深层网络"],
  ["DBN", "AlexNet", "重新点燃深层表征学习并吸引核心人才", true],
  ["Neocognitron", "LeNet-5", "融合局部感受野、卷积权值共享与反向传播"],
  ["LeNet-5", "AlexNet", "从手写数字扩展到 GPU + 大规模彩色图像识别"],
  ["ImageNet", "AlexNet", "1400 万标注图像提供跨临界点数据燃料"],
  ["ReLU", "AlexNet", "破解饱和梯度消失让深层卷积高速收敛"],
  ["Neural LM", "Word2Vec", "将连续词向量预测简化为高效分布式嵌入"],
  ["DQN", "AlphaGo", "将深度强化学习从雅达利像素推向围棋博弈"],
  ["AlphaGo", "MuZero", "从已知规则进阶为自建潜空间世界模型"],
  ["VAE", "DDPM", "从概率变分潜空间走向迭代去噪生成", true],
  ["GAN", "StyleGAN", "经风格注入实现 1024×1024 逼真人脸巅峰"],
  ["CLIP", "DALL-E", "同日发布并协同完成文生图与语义重排", true],
  ["WaveNet", "GPT-4o", "从原始声波合成演进为原生全双工语音对话", true],
  ["Grok 4.7", "Grok 5 Beta", "演进为 1.8T Looped Transformer 与 100T Token 训成"],
  ["Claude Opus 5.6 & Sonnet 5.6", "Grok 5 Beta", "跨年旗舰编程与工程推理正面对照", true],
];

const clamp = (x: number, a: number, b: number) => Math.max(a, Math.min(x, b));
const main = [
  "Transformer",
  "ViT",
  "CLIP",
  "RT-2",
  "GPT-4o",
  "AlexNet",
  "JPEG AI",
  "DeepSeek R1",
  "ChatGPT",
  "反向传播",
  "JPEG",
  "LoRA",
  "MoE",
  "Adam",
  "感知机",
  "LSTM",
  "o1",
  "FlashAttention",
  "Llama 3",
  "Claude 3.5 Sonnet",
  "MCP",
  "DeepSeek-V3",
  "Claude 4",
  "Gemini 2.5 Pro",
  "GPT-5",
  "GPT-5.4",
  "Gemini 4 Argon",
  "Gemini 1.5 Pro",
  "DeepSeek-V2",
  "o3",
  "Llama 4",
  "Qwen 3",
  "Gemini 3",
  "DeepSeek V4",
  "GPT-6.1 Sol",
  "Qwen4-35B",
  "Kimi K3",
  "FLUX.1",
  "Veo 3",
  "Genie 4",
  "AlphaGenome 2",
  "Muon",
  "Seq2Seq",
  "U-Net",
  "DDPM",
  "AlphaFold 2",
  "PaLM",
  "ReAct",
  "SAM",
  "LLaVA",
  "AlphaFold 3",
  "McCulloch-Pitts",
  "LeNet-5",
  "Neural LM",
  "DBN",
  "ImageNet",
  "DQN",
  "VAE",
  "StyleGAN",
  "DALL-E",
  "Grok 5 Beta",
];

type View = { center: number; span: number; y: number };
const extra = (span: number) => Math.max(0, 4 - span) * 48;
function bound(v: View) {
  const span = clamp(v.span, 2, end);
  return { span, center: clamp(v.center, span / 2, end - span / 2), y: clamp(v.y, 0, extra(span)) };
}
const start = (span: number) => bound({ center: end - span / 2, span, y: 0 });

const STAGE_HEIGHT = 480;

export function EvolutionMap({
  item,
  pick,
  capture,
  onOpenInFeed,
  hasFeedEntry,
  focusTick = 0,
}: {
  item: Milestone;
  pick: (e: Milestone) => void;
  capture: (item: Milestone) => void;
  onOpenInFeed?: (item: Milestone) => void;
  hasFeedEntry?: (item: Milestone) => boolean;
  focusTick?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const itemRef = useRef(item);
  itemRef.current = item;

  const [width, resize] = useState(720);
  const [view, set] = useState(() => start(14));
  const [focus, highlight] = useState(false);
  const [lane, filter] = useState(-1);
  const [hover, preview] = useState<Milestone | null>(null);
  const points = useRef(new Map<number, { x: number; y: number }>());
  const moved = useRef(false);
  const pointers = points.current;

  const mobile = width < 650;
  const gutter = mobile ? 60 : 104;
  const pad = mobile ? 26 : 69;
  const length = Math.max(100, width - gutter - pad * 2);
  const left = view.center - view.span / 2;
  const dx = length / view.span;
  const x = (e: Milestone) => gutter + pad + (slot(e) - left) * dx;
  const y = (e: Milestone) => 78 + lanes.indexOf(e.track) * (68 + extra(view.span) / 5) - view.y;
  const links = edges.filter(([a, b]) => a === item.name || b === item.name);
  const near = new Set(links.flatMap(([a, b]) => [a, b]));
  near.add(item.name);
  const visible = (e: Milestone) => (lane !== -1 ? lane === e.track : !focus || near.has(e.name));

  function locate(e: Milestone, zoom = false, openFeed = true) {
    pick(e);
    filter(-1);
    highlight(!zoom && edges.some(([a, b]) => a === e.name || b === e.name));
    preview(null);
    set((v) => {
      const span = zoom ? (mobile ? 4 : 8) : v.span;
      return bound({ span, center: slot(e), y: (lanes.indexOf(e.track) * extra(span)) / 5 });
    });
    if (openFeed && hasFeedEntry?.(e)) onOpenInFeed?.(e);
  }

  function preset(span: number) {
    filter(-1);
    highlight(false);
    pick(latest);
    set(start(span));
    preview(null);
  }

  function move(scale: number, anchor: number, shift = 0, dy = 0) {
    set((v) => {
      const span = clamp(v.span / scale, 2, end);
      const pos = (anchor - gutter - pad) / length;
      return bound({
        span,
        center: v.center + (pos - 0.5) * (v.span - span) - (shift * span) / length,
        y: v.y - dy + (extra(span) - extra(v.span)) * 0.5,
      });
    });
  }

  useEffect(() => {
    if (!focusTick) return;
    const target = itemRef.current;
    filter(-1);
    highlight(edges.some(([a, b]) => a === target.name || b === target.name));
    preview(null);
    set((v) => {
      const span = clamp(Math.min(v.span, 14), 2, end);
      return bound({
        span,
        center: slot(target),
        y: (lanes.indexOf(target.track) * extra(span)) / 5,
      });
    });
  }, [focusTick]);

  useEffect(() => {
    const root = ref.current!;
    let initial = true;
    const observer = new ResizeObserver(([entry]) => {
      const w = entry.contentRect.width;
      if (w > 0) {
        resize(w);
        if (initial && w < 650) set(start(5));
        initial = false;
      }
    });
    observer.observe(root);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const root = ref.current!;
    function wheel(e: WheelEvent) {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 15 : 1;
      const pan = e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY);
      move(
        pan ? 1 : Math.exp(-clamp(e.deltaY * unit, -120, 120) * 0.003),
        e.clientX - root.getBoundingClientRect().left,
        pan ? -(e.deltaX || e.deltaY) * unit : 0,
      );
      preview(null);
    }
    root.addEventListener("wheel", wheel, { passive: false });
    return () => root.removeEventListener("wheel", wheel);
  }, [width]);

  function down(e: PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return;
    if (!pointers.size) moved.current = false;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size > 1) moved.current = true;
    (e.target as Element).setPointerCapture(e.pointerId);
  }

  function drag(e: PointerEvent<HTMLDivElement>) {
    const old = pointers.get(e.pointerId);
    if (!old) return;
    const sx = e.clientX - old.x;
    const sy = e.clientY - old.y;
    if (!moved.current && Math.hypot(sx, sy) < 4) return;
    moved.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    preview(null);

    const peer = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
    const ratio = peer
      ? Math.hypot(peer.x - e.clientX, peer.y - e.clientY) /
        Math.max(1, Math.hypot(peer.x - old.x, peer.y - old.y))
      : 1;
    move(
      ratio,
      (peer ? (peer.x + old.x) / 2 : old.x) - e.currentTarget.getBoundingClientRect().left,
      peer ? sx / 2 : sx,
      peer ? sy / 2 : sy,
    );
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  }

  const labels = new Set<Milestone>();
  const labelWidth = (e: Milestone) => Math.max(56, e.name.length * 7.6 + 20);
  const labelPos = (e: Milestone) =>
    clamp(x(e), gutter + labelWidth(e) / 2 + 2, width - labelWidth(e) / 2 - 3);
  const inFrame = (e: Milestone) =>
    x(e) > gutter + 6 && x(e) < width - 6 && y(e) > 36 && y(e) < STAGE_HEIGHT - 12;

  for (const e of [
    hover,
    item,
    ...(focus ? [...near].map(byName) : []),
    ...releases.slice().reverse(),
    ...main.map(byName),
    ...events,
  ]) {
    if (!e || !inFrame(e) || !visible(e) || y(e) > STAGE_HEIGHT - 24) continue;
    if (
      [...labels].some(
        (b) =>
          e.track === b.track &&
          Math.abs(labelPos(b) - labelPos(e)) < (labelWidth(e) + labelWidth(b)) / 2 + 5,
      )
    )
      continue;
    labels.add(e);
  }

  const ticks: Milestone[] = [];
  for (const e of [item, ...events.slice().reverse()])
    if (
      x(e) > gutter + 12 &&
      x(e) < width - 14 &&
      ticks.every((b) => Math.abs(x(e) - x(b)) > (e.date || b.date ? 76 : 52))
    )
      ticks.push(e);

  const canOpenInFeed = Boolean(hasFeedEntry?.(item));

  return (
    <section className="evo">
      <div className="mapTitle">
        <div className="mapHeadLeft">
          <h1>演进地图</h1>
          <small>1943—2027 · {events.length} 节点</small>
        </div>
        <div className="mapTools">
          <button type="button" onClick={() => preset(end)}>
            全景
          </button>
          <button type="button" onClick={() => preset(mobile ? 5 : 14)}>
            重置
          </button>
          <button
            type="button"
            aria-label="缩小"
            onClick={() => move(1 / 1.4, gutter + pad + length / 2)}
          >
            −
          </button>
          <output>{Math.round((end / view.span) * 100)}%</output>
          <button
            type="button"
            aria-label="放大"
            onClick={() => move(1.4, gutter + pad + length / 2)}
          >
            ＋
          </button>
          <button type="button" className="ink" onClick={() => locate(latest, true, false)}>
            近期 ↗
          </button>
        </div>
      </div>

      <div className="mapLegend">
        <span>实线 领域</span>
        <span>↗ 联系</span>
        <span>┄ 对照</span>
        <select
          aria-label="定位近期模型"
          value=""
          onChange={(e) => locate(byName(e.target.value), true, true)}
        >
          <option value="" disabled>
            定位模型
          </option>
          {[...releases].reverse().map((e) => (
            <option key={e.name} value={e.name}>
              {e.date} · {e.name}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => {
            filter(-1);
            if (!focus && !inFrame(item)) locate(item, false, false);
            highlight(!focus);
          }}
          aria-pressed={focus}
        >
          {focus ? "显示全部" : "只看脉络"}
        </button>
      </div>

      <div
        ref={ref}
        className="stageMap"
        tabIndex={0}
        aria-label="演进地图，可用方向键平移，按加减键缩放"
        onKeyDown={(e) => {
          if (e.key === "+" || e.key === "=" || e.key === "-")
            move(e.key === "-" ? 0.8 : 1.25, gutter + pad + length / 2);
          else if (e.key.startsWith("Arrow")) {
            e.preventDefault();
            move(
              1,
              0,
              e.key === "ArrowRight" ? -80 : e.key === "ArrowLeft" ? 80 : 0,
              e.key === "ArrowDown" ? -40 : e.key === "ArrowUp" ? 40 : 0,
            );
          }
        }}
        onPointerDown={down}
        onPointerMove={drag}
        onPointerUp={(e) => pointers.delete(e.pointerId)}
        onPointerCancel={(e) => pointers.delete(e.pointerId)}
        onLostPointerCapture={(e) => {
          if (!e.currentTarget.hasPointerCapture(e.pointerId)) pointers.delete(e.pointerId);
        }}
        onClickCapture={(e) => {
          if (moved.current && e.detail) {
            e.preventDefault();
            e.stopPropagation();
          }
        }}
      >
        <Valley />
        <svg className="rails" width={width} height={STAGE_HEIGHT}>
          <defs>
            <marker id="forkArrow" orient="auto" markerWidth="6" markerHeight="6" refX="5" refY="3">
              <path d="M0 0L6 3L0 6Z" fill="var(--ink)" />
            </marker>
          </defs>
          {ticks.map((e) => (
            <path
              key={e.name}
              d={"M" + x(e) + " 34V472"}
              stroke="var(--ink)"
              strokeOpacity=".12"
              strokeDasharray="3 6"
            />
          ))}
          {lanes.map((t) => {
            const group = events.filter((e) => e.track === t);
            const a = group[0];
            const b = group[group.length - 1];
            return (
              <path
                key={t}
                d={"M" + x(a) + " " + y(a) + "H" + x(b)}
                fill="none"
                stroke={"var(--track" + t + ")"}
                strokeWidth="4"
                strokeLinecap="round"
                opacity={focus || (lane !== -1 && lane !== t) ? 0.18 : 0.85}
              />
            );
          })}
          {edges.map(([a, b, desc, compare]) => {
            const u = byName(a);
            const v = byName(b);
            const involved = item === u || item === v;
            if ((compare && !involved) || (!involved && (focus || lane !== -1))) return null;
            const xa = x(u);
            const xb = x(v);
            const ya = y(u);
            const yb = y(v);
            const mid = (xa + xb) / 2;
            const d =
              ya === yb
                ? "M" +
                  xa +
                  " " +
                  ya +
                  " Q" +
                  mid +
                  " " +
                  (ya - 48) +
                  " " +
                  (xb - 11) +
                  " " +
                  (yb - 4)
                : "M" +
                  xa +
                  " " +
                  ya +
                  " C" +
                  mid +
                  " " +
                  ya +
                  " " +
                  mid +
                  " " +
                  yb +
                  " " +
                  (xb - 11) +
                  " " +
                  yb;
            return (
              <g key={a + b} opacity={involved ? 1 : 0.68}>
                <title>{desc}</title>
                <path d={d} stroke="var(--paper)" strokeWidth="6" fill="none" />
                <path
                  d={d}
                  stroke={compare ? "var(--ink)" : "var(--track" + v.track + ")"}
                  fill="none"
                  strokeWidth={involved ? 2.8 : 2}
                  strokeDasharray={compare ? "5 5" : undefined}
                  markerEnd="url(#forkArrow)"
                />
              </g>
            );
          })}
        </svg>

        <div className="axisMap">
          {ticks.map((e) => (
            <span style={{ left: clamp(x(e), gutter + 31, width - 33) }} key={e.name}>
              {e.date ? e.date.slice(2).replaceAll("-", "/") : e.year}
            </span>
          ))}
        </div>

        {events.filter(inFrame).map((e) => (
          <button
            type="button"
            key={e.name}
            className={
              "stopMap" +
              (labels.has(e) ? " labeled" : "") +
              (e === item ? " active" : "") +
              (visible(e) ? "" : " dimmed")
            }
            style={{ left: x(e), top: y(e), color: "var(--track" + e.track + ")" }}
            aria-label={(e.date || e.year) + " " + e.name}
            title={e.name + " · " + (e.date || e.year)}
            onPointerEnter={(ev) => {
              if (ev.pointerType === "mouse" && !pointers.size) preview(e);
            }}
            onPointerLeave={() => preview(null)}
            onClick={() => {
              pick(e);
              filter(-1);
              highlight(edges.some(([a, b]) => a === e.name || b === e.name));
              if (hasFeedEntry?.(e)) onOpenInFeed?.(e);
            }}
          >
            <i />
            {labels.has(e) && (
              <>
                <b style={{ left: labelPos(e) - x(e) + 14 }}>{e.name}</b>
                {(main.includes(e.name) || e.date || e === item) && <Sprite name={e.name} />}
              </>
            )}
          </button>
        ))}

        <div className="laneKeys" style={{ width: gutter }}>
          <button
            type="button"
            onClick={() => {
              filter(-1);
              highlight(false);
            }}
          >
            全部
          </button>
          {lanes.map((t) => (
            <button
              type="button"
              key={t}
              style={{ top: y(events.find((e) => e.track === t)!), color: "var(--track" + t + ")" }}
              aria-pressed={lane === t}
              onClick={() => {
                if (t !== lane) {
                  const nodes = events.filter((e) => e.track === t);
                  const first = slot(nodes[0]);
                  const last = slot(nodes[nodes.length - 1]);
                  set(bound({ center: (first + last) / 2, span: Math.max(last - first, 4), y: 0 }));
                  pick(nodes[nodes.length - 1]);
                }
                filter(t === lane ? -1 : t);
                highlight(false);
              }}
            >
              {tracks[t]}
            </button>
          ))}
        </div>
      </div>

      <div className="mapBar">
        <span>1943</span>
        <input
          type="range"
          aria-label="平移时间轴"
          min={view.span / 2}
          max={end - view.span / 2}
          value={view.center}
          step="any"
          onChange={(e) => set({ ...view, center: +e.target.value })}
        />
        <span>2027</span>
        <span>点击节点展开详情 · 滚轮缩放 · 拖动平移</span>
      </div>

      <div className="mapInfo">
        <Sprite name={item.name} />
        <div className="mapInfoMain">
          <small>
            {item.date || item.year}　/　{item.vendor || tracks[item.track]}
            {item === latest ? " · 最新" : ""}
          </small>
          <h2>{item.name}</h2>
          <p>
            {item.story}{" "}
            {item.url && (
              <a href={item.url} target="_blank" rel="noreferrer">
                来源 ↗
              </a>
            )}
          </p>
        </div>
        <div className="mapInfoBtns">
          <button type="button" onClick={() => capture(item)}>
            出图 ↗
          </button>
          {canOpenInFeed && (
            <button type="button" className="ink" onClick={() => onOpenInFeed?.(item)}>
              展开详情 →
            </button>
          )}
        </div>
      </div>

      {links.length > 0 && (
        <div className="linkStrip">
          {links.map(([a, b, desc, compare]) => {
            const next = byName(a === item.name ? b : a);
            return (
              <button type="button" key={a + b} onClick={() => locate(next)}>
                <b>
                  {a === item.name ? "→ " : "← "}
                  {next.name}
                </b>
                <span>
                  {compare ? "对照 · " : ""}
                  {desc}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
