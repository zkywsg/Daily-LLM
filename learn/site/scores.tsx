import { useState } from "react";

export function Scores() {
  const [metric, set] = useState(0),
    [index, pick] = useState(5);
  const scores = [
    [31, 43, 57, 61, 79, 86],
    [19, 37, 49, 70, 82, 76],
  ][metric];
  const score = scores[index];
  const points = scores.map((s, i) => [38 + i * 91, 173 - s * 1.55]);
  const line = points.map((p) => p.join(",")).join(" ");
  return (
    <section>
      <div className="row">
        <h3>

          模型能力演进
        </h3>
        <small>模拟数据</small>
      </div>
      <div className="row">
        <h2>
          {score} <small>/ 100　排名 {1 + scores.filter((s) => s > score).length} / 6</small>
        </h2>
        <select aria-label="测评维度" value={metric} onChange={(e) => set(+e.target.value)}>
          <option value="0">数学推理</option>
          <option value="1">代码生成</option>
        </select>
      </div>
      <svg viewBox="0 0 530 185" width="100%" aria-label="六代虚构模型成绩">
        <defs>
          <linearGradient id="agArea" x2="0" y2="1">
            <stop stopColor="var(--track0)" stopOpacity=".32" />
            <stop offset="1" stopColor="var(--track0)" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0, 25, 50, 75, 100].map((s) => (
          <g key={s} transform={"translate(0 " + (173 - s * 1.55) + ")"}>
            <path d="M32 0H520" stroke="var(--axis)" />
            <text fill="var(--tick)" fontSize="12">
              {s}
            </text>
          </g>
        ))}
        <polygon points={"38,173 " + line + " 493,173"} fill="url(#agArea)" />
        <polyline points={line} fill="none" stroke="var(--track0)" strokeWidth="3" />
        {points.map(([x, y], i) => (
          <circle
            style={{ cursor: "pointer" }}
            onClick={() => pick(i)}
            key={x}
            cx={x}
            cy={y}
            r={i === index ? 8 : 5}
            stroke="var(--track0)"
            strokeWidth="3"
            fill={i === index ? "white" : "var(--dot)"}
          />
        ))}
      </svg>
      <div className="row">
        {scores.map((s, i) => (
          <button key={i} aria-pressed={index === i} onClick={() => pick(i)}>
            M{i + 1}
          </button>
        ))}
      </div>
      <p>
        虚构模型 M{index + 1}{" "}
        {index
          ? "· 较上一代 " +
            (score - scores[index - 1] > 0 ? "+" : "") +
            (score - scores[index - 1]) +
            " 分"
          : "· 首代基准"}
        ，仅演示同条件对比。
      </p>
    </section>
  );
}
