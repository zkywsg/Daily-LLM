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
];
type View = { center: number; span: number; y: number };
const extra = (span: number) => Math.max(0, 4 - span) * 48;
function bound(v: View) {
  const span = clamp(v.span, 2, end);
  return { span, center: clamp(v.center, span / 2, end - span / 2), y: clamp(v.y, 0, extra(span)) };
}
const start = (span: number) => bound({ center: end - span / 2, span, y: 0 });
export function EvolutionMap({
  open,
  archive,
  capture,
  item,
  pick,
}: {
  open: (e: Milestone) => void;
  archive: () => void;
  capture: (item: Milestone) => void;
  item: Milestone;
  pick: (e: Milestone) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, resize] = useState(1040),
    [view, set] = useState(() => start(16));
  const [focus, highlight] = useState(false),
    [lane, filter] = useState(-1),
    [hover, preview] = useState<Milestone | null>(null);
  const points = useRef(new Map<number, { x: number; y: number }>()),
    moved = useRef(false);
  const pointers = points.current;
  const mobile = width < 650;
  const gutter = mobile ? 60 : 104,
    pad = mobile ? 26 : 69;
  const length = Math.max(100, width - gutter - pad * 2);
  const left = view.center - view.span / 2;
  const dx = length / view.span;
  const x = (e: Milestone) => gutter + pad + (slot(e) - left) * dx;
  const y = (e: Milestone) => 83 + lanes.indexOf(e.track) * (60 + extra(view.span) / 5) - view.y;
  const links = edges.filter(([a, b]) => a === item.name || b === item.name);
  const near = new Set(links.flatMap(([a, b]) => [a, b]));
  near.add(item.name);
  const visible = (e: Milestone) => (lane !== -1 ? lane === e.track : !focus || near.has(e.name));
  function locate(e: Milestone, zoom = false) {
    pick(e);
    filter(-1);
    highlight(!zoom && edges.some(([a, b]) => a === e.name || b === e.name));
    preview(null);
    set((v) => {
      const span = zoom ? (mobile ? 4 : 8) : v.span;
      return bound({ span, center: slot(e), y: (lanes.indexOf(e.track) * extra(span)) / 5 });
    });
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
    const sx = e.clientX - old.x,
      sy = e.clientY - old.y;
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
  const labelPos = (e: Milestone) =>
    clamp(x(e), gutter + labelWidth(e) / 2 + 2, width - labelWidth(e) / 2 - 3);
  const labelWidth = (e: Milestone) => Math.max(56, e.name.length * 7.6 + 20);
  const inFrame = (e: Milestone) =>
    x(e) > gutter + 6 && x(e) < width - 6 && y(e) > 40 && y(e) < 422;
  for (const e of [
    hover,
    item,
    ...(focus ? [...near].map(byName) : []),
    ...releases.slice().reverse(),
    ...main.map(byName),
    ...events,
  ]) {
    if (!e || !inFrame(e) || !visible(e) || y(e) > 401) continue;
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
  return (
    <section className="evo">
      <div className="mapTitle">
        <div>
          <small>DAILY LLM　 /　 1948 — 2026</small>
          <h1>人工智能演进图鉴</h1>
        </div>
        <div className="mapTools">
          <button onClick={() => preset(end)}>全景</button>
          <button onClick={() => preset(mobile ? 5 : 16)}>重置</button>
          <button aria-label="缩小" onClick={() => move(1 / 1.4, gutter + pad + length / 2)}>
            −
          </button>
          <output>{Math.round((end / view.span) * 100)}%</output>
          <button aria-label="放大" onClick={() => move(1.4, gutter + pad + length / 2)}>
            ＋
          </button>
          <button className="ink" onClick={() => locate(latest, true)}>
            近期发布 ↗
          </button>
        </div>
      </div>
      <div className="mapLegend">
        <span>实线　领域时间线</span>
        <span>↗　技术联系</span>
        <span>┄　能力对照</span>
        <span>●　同点交汇</span>
        <select
          aria-label="定位近期模型"
          value=""
          onChange={(e) => locate(byName(e.target.value), true)}
        >
          <option value="" disabled>
            定位近期模型
          </option>
          {[...releases].reverse().map((e) => (
            <option key={e.name} value={e.name}>
              {e.date} · {e.name}
            </option>
          ))}
        </select>
        <button
          onClick={() => {
            filter(-1);
            if (!focus && !inFrame(item)) locate(item);
            highlight(!focus);
          }}
          aria-pressed={focus}
        >
          {focus ? "显示全部路线" : "只看选中脉络"}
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
        <svg className="rails" width={width} height="434">
          <defs>
            <marker id="forkArrow" orient="auto" markerWidth="6" markerHeight="6" refX="5" refY="3">
              <path d="M0 0L6 3L0 6Z" fill="var(--ink)" />
            </marker>
          </defs>
          {ticks.map((e) => (
            <path
              key={e.name}
              d={"M" + x(e) + " 35V425"}
              stroke="var(--ink)"
              strokeOpacity=".12"
              strokeDasharray="3 6"
            />
          ))}
          {lanes.map((t) => {
            const group = events.filter((e) => e.track === t);
            const a = group[0],
              b = group[group.length - 1];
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
            const u = byName(a),
              v = byName(b),
              involved = item === u || item === v;
            if ((compare && !involved) || (!involved && (focus || lane !== -1))) return null;
            const xa = x(u),
              xb = x(v),
              ya = y(u),
              yb = y(v),
              mid = (xa + xb) / 2;
            const d =
              ya === yb
                ? "M" +
                  xa +
                  " " +
                  ya +
                  " Q" +
                  mid +
                  " " +
                  (ya - 51) +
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
              if (e === item && lane === -1) open(e);
              else {
                pick(e);
                filter(-1);
                highlight(edges.some(([a, b]) => a === e.name || b === e.name));
              }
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
            onClick={() => {
              filter(-1);
              highlight(false);
            }}
          >
            全部
          </button>
          {lanes.map((t) => (
            <button
              key={t}
              style={{ top: y(events.find((e) => e.track === t)!), color: "var(--track" + t + ")" }}
              aria-pressed={lane === t}
              onClick={() => {
                if (t !== lane) {
                  const nodes = events.filter((e) => e.track === t);
                  const first = slot(nodes[0]),
                    last = slot(nodes[nodes.length - 1]);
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
        <span>1948</span>
        <input
          type="range"
          aria-label="平移时间轴"
          min={view.span / 2}
          max={end - view.span / 2}
          value={view.center}
          step="any"
          onChange={(e) => set({ ...view, center: +e.target.value })}
        />
        <span>2026</span>
        <span>{mobile ? "双指缩放 · 单指拖动" : "滚轮缩放 · 拖动平移"} · 年份非等距</span>
      </div>
      <div className="mapInfo">
        <Sprite name={item.name} />
        <div>
          <small>
            {item.date || item.year}　/　{item.vendor || tracks[item.track]}{" "}
            {item === latest ? " · 最新收录" : ""}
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
        <button onClick={() => capture(item)}>截图 ↗</button>
        <button className="ink" onClick={() => open(item)}>
          {item.date ? "查看发布" : "打开图解"} →
        </button>
      </div>
      <div className="linkStrip">
        {links.map(([a, b, desc, compare]) => {
          const next = byName(a === item.name ? b : a);
          return (
            <button key={a + b} onClick={() => locate(next)}>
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
        {!links.length && <button onClick={archive}>查看同期技术档案 →</button>}
      </div>
      <div className="newList">
        <small>近期发布　/　官方公告选编，非实时</small>
        {[...releases].reverse().map((e) => (
          <button key={e.name} onClick={() => locate(e, true)}>
            {e.date?.slice(5)}　{e.name}
          </button>
        ))}
        <button onClick={archive}>全部 {events.length} 个节点 →</button>
      </div>
    </section>
  );
}
