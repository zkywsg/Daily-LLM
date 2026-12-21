import { useState, useMemo } from "react";
import {weights,load,softmax,ablate} from "../model";
import "./paper.theme.css";
const base = load(weights);
const faces = [
  [
    "..###....###..",
    ".#####..#####.",
    ".##........##.",
    "..#........#..",
    ".#..........#.",
    ".#..##..##..#.",
    ".#.###..###.#.",
    ".#.##....##.#.",
    ".#....##....#.",
    "..#........#..",
    "...########...",
  ],
  [
    "..##......##..",
    "..#.#....#.#..",
    "..#..####..#..",
    ".#..........#.",
    ".#..........#.",
    ".#..#....#..#.",
    "##..#....#..##",
    ".#....##....#.",
    "##..........##",
    "..#........#..",
    "...########...",
  ],
  [
    "...##....##...",
    "..#..#..#..#..",
    "..#..#..#..#..",
    "..#..####..#..",
    ".#..........#.",
    "#............#",
    "#..##....##..#",
    "#............#",
    ".#....##....#.",
    "..#........#..",
    "...########...",
  ],
];
const prompts = ["熊猫住在", "小猫", "兔子吃了"];
export function Pixel({ index }: { index: number }) {
  return (
    <svg width="74" height="63" viewBox="0 0 14 12" shapeRendering="crispEdges" aria-hidden="true">
      {faces[index].flatMap((row, y) =>
        [...row].map((v, x) =>
          v === "#" ? (
            <rect key={x + "," + y} x={x} y={y} width="1" height="1" fill="currentColor" />
          ) : null,
        ),
      )}
      <path d="M2 8h2v1H2zm8 0h2v1h-2z" fill="var(--peach)" />
    </svg>
  );
}
const pct = (v: number) => (100 * v).toFixed(1) + "%";
function top(values: number[]) {
  return softmax(values)
    .map((p, i) => ({ p, c: weights.chars[i] }))
    .sort((a, b) => b.p - a.p)[0];
}

export function Stack({
  angle,
  layer,
  head,
  off,
  choose,
}: {
  angle: number;
  layer: number;
  head: number;
  off: boolean;
  choose: (l: number, h: number) => void;
}) {
  const a = (angle * Math.PI) / 180;
  // Orthographic camera looking down on the x-z plane.
  function point(x: number, y: number, z: number) {
    return [
      215 + x * Math.cos(a) - z * Math.sin(a),
      y + 0.38 * (x * Math.sin(a) + z * Math.cos(a)),
    ];
  }
  function slab(
    x: number,
    y: number,
    w: number,
    d: number,
    fill: string,
    label: string,
    level = -1,
    id = -1,
  ) {
    const corners = [
      [x - w / 2, -d / 2],
      [x + w / 2, -d / 2],
      [x + w / 2, d / 2],
      [x - w / 2, d / 2],
    ];
    const rim = corners.map(([u, v]) => point(u, y, v));
    const bottom = corners.map(([u, v]) => point(u, y + 11, v));
    const [cx, cy] = point(x, y, 0);
    const active = level === layer && id === head;
    return (
      <g
        key={y + "-" + x}
        style={{ cursor: id >= 0 ? "pointer" : "default" }}
        onClick={() => {
          if (id >= 0) choose(level, id);
        }}
        stroke="var(--ink)"
        strokeWidth={active ? 2.6 : 1.3}
        strokeLinejoin="round"
      >
        {[1, 2].map((i) => (
          <polygon
            key={i}
            points={[rim[i], rim[i + 1], bottom[i + 1], bottom[i]].join(" ")}
            fill={i === 1 ? "var(--edge)" : "var(--cream)"}
          />
        ))}
        <polygon
          points={rim.join(" ")}
          fill={active ? (off ? "var(--edge)" : "var(--yellow)") : fill}
        />
        <text
          x={cx}
          y={cy + 4}
          fontSize="13"
          textAnchor="middle"
          fill="var(--ink)"
          stroke="none"
          fontWeight="600"
          transform={
            "rotate(" + (Math.atan(0.38 * Math.tan(a)) * 180) / Math.PI + " " + cx + " " + cy + ")"
          }
        >
          {active && off ? "×" : label}
        </text>
      </g>
    );
  }
  return (
    <svg viewBox="0 0 430 460" role="group" aria-label="迷你 GPT 两层结构，数据自下向上流动">
      {[
        [-125, 21],
        [125, 21],
        [-125, -21],
        [125, -21],
      ].map(([x, z]) => (
        <path
          key={x + "," + z}
          d={"M" + point(x, 68, z) + "L" + point(x, 395, z)}
          stroke="var(--line)"
          strokeDasharray="4 4"
        />
      ))}
      {slab(0, 396, 290, 65, "var(--cream)", "字向量 ＋ 位置")}
      {[0, 1].map((l) => (
        <g key={l}>
          {[0, 1, 2, 3].map((h) =>
            slab(
              (h - 1.5) * 74,
              323 - l * 138,
              65,
              74,
              l ? "var(--lilac)" : "var(--mint)",
              "H" + (h + 1),
              l,
              h,
            ),
          )}
          {slab(
            0,
            260 - l * 138,
            290,
            54,
            l ? "var(--lilac)" : "var(--mint)",
            "前馈网络  ·  32 → 128 → 32",
          )}
        </g>
      ))}
      {slab(0, 57, 290, 55, "var(--peach)", "输出  ·  48 个候选字")}
      <path d="M30 392V60l-5 8m5-8 5 8" stroke="var(--ink)" fill="none" />
      <text x="8" y="298" fontSize="12">
        01
      </text>
      <text x="8" y="160" fontSize="12">
        02
      </text>
    </svg>
  );
}
export function useExperiment() {
  const [index, prompt] = useState(0),
    [angle, turn] = useState(26),
    [layer, setLayer] = useState(1),
    [head, setHead] = useState(2),
    [off, mute] = useState(false);
  const text = prompts[index];
  const ids = base.encode(text);
  const original = useMemo(() => base.forward(base.encode(text)), [text]);
  const result = useMemo(
    () => (off ? load(ablate(weights, [{ layer, head }])).forward(ids) : original),
    [off, layer, head, original],
  );
  const row = result.attn[layer][head][ids.length - 1];
  const answer = top(result.logits);
  function choose(l: number, h: number) {
    setLayer(l);
    setHead(h);
    mute(false);
  }
  return {
    index,
    prompt,
    angle,
    turn,
    layer,
    head,
    off,
    mute,
    text,
    row,
    answer,
    choose,
    original,
    result,
    baseline: top(original.logits),
  };
}
export function Experiment({ state }: { state: ReturnType<typeof useExperiment> }) {
  const {
    index,
    prompt,
    angle,
    turn,
    layer,
    head,
    off,
    mute,
    text,
    row,
    answer,
    choose,
    original,
    result,
  } = state;
  return (
    <div className="paper">
      <div className="pap-head">
        <label>DAILY LLM　 /　 FIELD NOTES</label>
        <span>图解模型　·　No. 01</span>
      </div>
      <div className="pap-grid">
        <div className="pap-copy">
          <Pixel index={index} />
          <h2>
            下一个字，
            <br />
            它猜什么？
          </h2>
          <p>换个开头，看看这台小小的语言模型怎样接话。</p>
          <div className="pap-options">
            {prompts.map((v, i) => (
              <button key={v} aria-pressed={i === index} onClick={() => prompt(i)}>
                {v}
              </button>
            ))}
          </div>
          <div className="pap-answer">
            {text}
            <mark>{answer.c}</mark>
          </div>
          <p>
            第一候选的概率为 <b>{pct(answer.p)}</b>。
            {off && (
              <>
                关闭前为「{top(original.logits).c}」 {pct(top(original.logits).p)}。
              </>
            )}
          </p>
        </div>
        <div className="pap-stack">
          <Stack {...{ angle, layer, head, off, choose }} />
          <label>
            旋转视角
            <input
              type="range"
              min="4"
              max="38"
              value={angle}
              onChange={(e) => turn(+e.target.value)}
            />
            {angle}°
          </label>
        </div>
        <div className="pap-read">
          <h3>它在看哪个字？</h3>
          <p>点图里的 H1–H4，查看最后一个字「{text.slice(-1)}」分给各位置的注意力。</p>
          <div className="pap-options">
            {[0, 1].map((l) => (
              <button key={l} aria-pressed={layer === l} onClick={() => choose(l, head)}>
                第 {l + 1} 层
              </button>
            ))}
          </div>
          <div className="pap-options">
            {[0, 1, 2, 3].map((h) => (
              <button key={h} aria-pressed={h === head} onClick={() => choose(layer, h)}>
                H{h + 1}
              </button>
            ))}
          </div>
          <div className="pap-bars">
            {row.map((v, i) => (
              <div key={i}>
                {text[i]}
                <span>
                  <i style={{ width: pct(v) }} />
                </span>
                {pct(v)}
              </div>
            ))}
          </div>
          <button className="pap-mute" onClick={() => mute(!off)}>
            {off ? "恢复" : "关闭"} H{head + 1} 的输出
          </button>
          <p>
            {off
              ? "保留权重图，仅把这个头对后续计算的贡献清零。"
              : "试着关闭一个头，观察预测有没有变化。"}
          </p>
        </div>
      </div>
      <div className="pap-foot">
        <b>逐层试读</b>
        {result.lens.map((values, i) => (
          <span key={i}>
            {i ? "第 " + i + " 层后" : "进入模型块前"}　<strong>{top(values).c}</strong>{" "}
            {pct(top(values).p)}
          </span>
        ))}
      </div>
      <p>将各阶段的表示送进同一个输出层，比较第一候选。注意力权重本身不能解释预测的全部原因。</p>
    </div>
  );
}
