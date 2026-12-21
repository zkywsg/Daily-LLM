import type { Story } from "./digest";
import { useEffect, useRef, useState } from "react";
import { Pixel, Stack, type useExperiment } from "./design/lab";
import { events, tracks, type Milestone } from "./events";
import { Sprite } from "./landscape";
// Keep Latin words together when mixing Chinese text and model names.
function lines(text: string, size: number, width = 920) {
  const ctx = document.createElement("canvas").getContext("2d")!;
  ctx.font = size + "px system-ui, sans-serif";
  const result: string[] = [];
  let line = "";
  for (const token of text.match(/[a-zA-Z0-9.-]+|./gu) ?? []) {
    if (ctx.measureText(line + token).width > width && !/^[，。？！、]/.test(token)) {
      result.push(line.trim());
      line = "";
    }
    line += token;
  }
  return [...result, line.trim()];
}
const pct = (p: number) => (100 * p).toFixed(1) + "%";
export function Post({
  lab,
  item,
  experiment,
  viewer,
  quick = false,
  news,
}: {
  lab: ReturnType<typeof useExperiment>;
  item: Milestone;
  experiment: boolean;
  viewer: boolean;
  quick?: boolean;
  news?: Story;
}) {
  const [ratio, set] = useState(quick ? 1350 : 1920),
    [error, fail] = useState(false);
  const ref = useRef<SVGSVGElement>(null);
  const h = viewer ? 1920 : ratio;
  const long = h === 1920;
  const { index, text, answer, baseline, row, angle, layer, head, off } = lab;
  const history = events
    .slice(0, events.indexOf(item) + 1)
    .filter((e) => e.track === item.track)
    .slice(-6);
  const [png, ready] = useState<File>();
  const name = news?.title ?? (experiment ? "Mini-GPT" : item.name);
  async function renderImage() {
    const svg = ref.current!;
    const style = svg.ownerDocument.defaultView!.getComputedStyle(svg);
    const xml = new XMLSerializer()
      .serializeToString(svg)
      .replace(/var\((--[\w-]+)\)/g, (_, key) => style.getPropertyValue(key).trim());
    const url = URL.createObjectURL(new Blob([xml], { type: "image/svg+xml;charset=utf-8" }));
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const canvas = document.createElement("canvas");
      canvas.width = 1080;
      canvas.height = h;
      canvas.getContext("2d")!.drawImage(img, 0, 0, 1080, h);
      const blob = await new Promise<Blob>((resolve, reject) =>
        canvas.toBlob((b) => (b ? resolve(b) : reject())),
      );
      return new File([blob], "Daily-LLM-" + name + "-" + h + ".png", { type: "image/png" });
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  useEffect(() => {
    if (!quick) return;
    let active = true;
    ready(undefined);
    fail(false);
    renderImage().then(
      (file) => {
        if (active) ready(file);
      },
      () => {
        if (active) fail(true);
      },
    );
    return () => {
      active = false;
    };
  }, [quick, h, news, item, experiment, text, angle, layer, head, off]);
  async function save() {
    try {
      const file = png ?? (await renderImage());
      const link = document.createElement("a");
      link.download = file.name;
      link.href = URL.createObjectURL(file);
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
      fail(false);
    } catch {
      fail(true);
    }
  }
  async function share() {
    if (!png) return;
    try {
      await navigator.share({ files: [png] });
    } catch (e) {
      if ((e as Error).name !== "AbortError") fail(true);
    }
  }
  return (
    <div className="post">
      <svg
        ref={ref}
        width="1080"
        height={h}
        viewBox={"0 0 1080 " + h}
        fill="var(--ink)"
        color="var(--ink)"
        fontFamily="system-ui, sans-serif"
        fontSize="38"
      >
        <rect width="1080" height={h} fill="var(--paper)" />
        <text x="72" y="94" fontSize="32" letterSpacing="3">
          DAILY LLM　 /　 {news ? "科技大事记" : experiment ? "模型手记" : "演进图鉴"}
        </text>
        <path d={"M72 136H1008 M72 " + (h - 132) + "H1008"} stroke="var(--ink)" strokeWidth="2" />
        {news ? (
          <>
            <rect x="72" y="205" width="224" height="74" fill="var(--yellow)" />
            <text x="96" y="257" fontSize="43" fontWeight="700">
              行业事件
            </text>
            <text x="332" y="256">
              {news.date}
            </text>
            <g transform="translate(844 177) scale(2)">
              <Pixel index={0} />
            </g>
            <text x="72" y={long ? 470 : 418} fontWeight="700" fontSize="66">
              {news.title}
            </text>
            {lines(news.story, 49).map((line, i) => (
              <text key={i} x="72" y={(long ? 642 : 552) + i * 84} fontSize="49">
                {line}
              </text>
            ))}
            {long && (
              <>
                <rect x="72" y="1130" width="936" height="534" rx="24" fill="var(--fog)" />
                <text x="116" y="1232" fontSize="44" fontWeight="700">
                  事件背景
                </text>
                {lines(news.context, 42, 836).map((line, i) => (
                  <text key={i} x="116" y={1336 + i * 70} fontSize="42">
                    {line}
                  </text>
                ))}
              </>
            )}
          </>
        ) : experiment ? (
          <>
            <g transform="translate(830 182) scale(2.1)">
              <Pixel index={index} />
            </g>
            <text x="72" y="270" fontSize="84" fontWeight="700">
              {text}
            </text>
            <rect x={90 + text.length * 84} y="184" width="108" height="108" fill="var(--yellow)" />
            <text x={102 + text.length * 84} y="270" fontSize="84">
              {answer.c}
            </text>
            <text x="72" y="370">
              模型的第一候选是「{answer.c}」，概率 {pct(answer.p)}。
            </text>
            {long && (
              <svg x="205" y="410" width="670" height="720">
                <Stack {...{ angle, layer, head, off }} choose={() => {}} />
              </svg>
            )}
            <g transform={"translate(72 " + (long ? 1210 : 508) + ")"}>
              <text fontSize="45" fontWeight="700">
                第 {layer + 1} 层 · H{head + 1}　{off ? "已关闭输出" : "注意力分布"}
              </text>
              <text y="74" fontSize="34">
                「{text.slice(-1)}」分配给各位置的注意力权重
              </text>
              {row.map((v, i) => (
                <g key={i} transform={"translate(0 " + (150 + i * 80) + ")"}>
                  <text>{text[i]}</text>
                  <rect x="80" y="-30" width="620" height="30" fill="var(--mint)" />
                  <rect x="80" y="-30" width={620 * v} height="30" />
                  <text x="925" textAnchor="end">
                    {pct(v)}
                  </text>
                </g>
              ))}
              <text y="502" fontSize="33">
                {off
                  ? "关闭前的第一候选为「" + baseline.c + "」，概率 " + pct(baseline.p) + "。"
                  : "用两层、八个注意力头预测下一个字。"}
              </text>
            </g>
          </>
        ) : (
          <>
            <text x="72" y="230">
              {item.date || item.year}　/　{tracks[item.track]}
            </text>
            <text x="72" y="366" fontSize={Math.min(88, 1100 / item.name.length)} fontWeight="700">
              {item.name}
            </text>
            <svg x="804" y="190" width="180" height="180" viewBox="0 0 16 13">
              <Sprite name={item.name} />
            </svg>
            {lines(item.story, 42).map((l, i) => (
              <text key={i} x="72" y={475 + i * 62} fontSize="42">
                {l}
              </text>
            ))}
            {history.map((e, i) => {
              const step = (h - 850) / history.length;
              return (
                <g key={e.name} transform={"translate(100 " + (724 + i * step) + ")"}>
                  {i > 0 && <path d={"M0 0v-" + step} stroke="var(--ink)" strokeWidth="3" />}
                  <circle
                    r="18"
                    fill={e === item ? "var(--peach)" : "var(--mint)"}
                    stroke="var(--ink)"
                    strokeWidth="3"
                  />
                  <text x="60" y="15" fontSize="45">
                    {e.year}
                  </text>
                  <text
                    x="290"
                    y="15"
                    fontSize={Math.min(53, 980 / e.name.length)}
                    fontWeight="600"
                  >
                    {e.name}
                  </text>
                </g>
              );
            })}
          </>
        )}
        <text x="72" y={h - 58} fontSize="31">
          {news
            ? "来源　/　" + news.source + "　 ·　 " + new URL(news.url).hostname.replace("www.", "")
            : experiment
              ? "Mini GPT　 /　 27,520 参数　·　本地推理"
              : "AI Evolution　 /　 同领域节点选编"}
        </text>
      </svg>
      {!viewer && (
        <div className="filters">
          <button aria-pressed={long} onClick={() => set(1920)}>
            9:16
          </button>
          <button aria-pressed={!long} onClick={() => set(1350)}>
            4:5
          </button>
          <button onClick={save}>下载 PNG ↓</button>
          {quick && png && navigator.canShare?.({ files: [png] }) && (
            <button className="ink" onClick={share}>
              系统分享 ↗
            </button>
          )}
          {quick && (
            <small>
              1080 × {h}　{long ? (news ? "含事件背景" : "竖版长图") : "适合发推"}
            </small>
          )}
          {error && <p>操作失败，请重试或下载 PNG。</p>}
        </div>
      )}
    </div>
  );
}
