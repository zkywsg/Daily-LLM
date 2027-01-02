import { useEffect, useRef, useState } from "react";
import { Pixel, Stack, type useExperiment } from "./design/lab";
import { LineSprite } from "./landscape";
import {
  buildTweetCopy,
  getCopy,
  LINES,
  loadXHandle,
  saveXHandle,
  type Lang,
  type TimelineEntry,
} from "./timeline";

type Ratio = "4:5" | "16:9" | "9:16";

const DIMS: Record<Ratio, { w: number; h: number; label: string; hint: string }> = {
  "4:5": { w: 1080, h: 1350, label: "4:5", hint: "X 竖图 · 信息流最稳" },
  "16:9": { w: 1600, h: 900, label: "16:9", hint: "X 横图 · 零裁切卡片" },
  "9:16": { w: 1080, h: 1920, label: "9:16", hint: "竖版长图 · 含背景与脉络" },
};

function lines(text: string, size: number, width = 920, maxLines = 8, bold = false): string[] {
  if (!text) return [];
  const ctx = document.createElement("canvas").getContext("2d");
  if (!ctx) return [text];
  ctx.font = `${bold ? "700 " : ""}${size}px system-ui, sans-serif`;
  const result: string[] = [];
  let line = "";
  const tokens = text.match(/[a-zA-Z0-9.$%+&/_:'’–-]+|\s+|./gu) ?? [];
  const noLineStart = /^[，。？！、：；”）\].,!?;:]/;
  for (const token of tokens) {
    if (token === "\n") {
      result.push(line.trim());
      line = "";
      continue;
    }
    const candidate = line + token;
    if (line.trim() && ctx.measureText(candidate).width > width && !noLineStart.test(token)) {
      result.push(line.trim());
      line = /^\s+$/.test(token) ? "" : token;
    } else {
      if (!line && /^\s+$/.test(token)) continue;
      line = candidate;
    }
  }
  if (line.trim()) result.push(line.trim());
  if (result.length > maxLines) {
    const trimmed = result.slice(0, maxLines);
    const last = trimmed[maxLines - 1];
    trimmed[maxLines - 1] = last.length > 2 ? last.slice(0, -1).trim() + "…" : last + "…";
    return trimmed;
  }
  return result;
}

function measureWidth(text: string, size: number, bold = false): number {
  const ctx = document.createElement("canvas").getContext("2d");
  if (!ctx) return text.length * size * 0.7;
  ctx.font = `${bold ? "700 " : ""}${size}px system-ui, sans-serif`;
  return ctx.measureText(text).width;
}

function hostOf(url: string): string {
  if (!url) return "";
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
}

const pct = (p: number) => (100 * p).toFixed(1) + "%";

export function Post({
  entry,
  allEntries = [],
  lab,
  experiment = false,
  viewer = false,
  quick = false,
  initialLang = "zh",
}: {
  entry: TimelineEntry;
  allEntries?: TimelineEntry[];
  lab: ReturnType<typeof useExperiment>;
  experiment?: boolean;
  viewer?: boolean;
  quick?: boolean;
  initialLang?: Lang;
}) {
  const [ratio, setRatio] = useState<Ratio>(quick ? "4:5" : "9:16");
  const [lang, setLang] = useState<Lang>(initialLang);
  const [handle, setHandle] = useState<string>(() => loadXHandle());
  const [copied, setCopied] = useState(false);
  const [error, fail] = useState(false);
  const ref = useRef<SVGSVGElement>(null);

  useEffect(() => {
    setLang(initialLang);
  }, [initialLang, entry.id]);

  const activeRatio: Ratio = viewer ? "9:16" : ratio;
  const { w, h, hint } = DIMS[activeRatio];
  const isWide = activeRatio === "16:9";
  const isTall = activeRatio === "9:16";

  const { index, text, answer, baseline, row, angle, layer, head, off } = lab;
  const copy = getCopy(entry, lang);
  const meta = LINES[entry.line];
  const accentFill = meta.color;
  const tagText = lang === "en" ? meta.labelEn : meta.label;
  const tagFontSize = isWide ? 28 : 32;
  const tagPad = isWide ? 24 : 28;
  const tagWidth = Math.max(
    isWide ? 116 : 136,
    Math.ceil(measureWidth(tagText, tagFontSize, true)) + tagPad * 2,
  );

  const related = (entry.relatedIds ?? [])
    .map((id) => allEntries.find((e) => e.id === id))
    .filter((e): e is TimelineEntry => Boolean(e))
    .slice(0, 4);

  const [png, ready] = useState<File>();
  const slug = (experiment ? "Mini-GPT" : entry.id)
    .replace(/[^a-zA-Z0-9\u4e00-\u9fa5_-]+/g, "-")
    .slice(0, 40);

  async function renderImage() {
    const svg = ref.current!;
    const style = svg.ownerDocument.defaultView!.getComputedStyle(svg);
    const xml = new XMLSerializer()
      .serializeToString(svg)
      .replace(/var\((--[\w-]+)\)/g, (_, key) => style.getPropertyValue(key).trim() || key);
    const url = URL.createObjectURL(new Blob([xml], { type: "image/svg+xml;charset=utf-8" }));
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      canvas.getContext("2d")!.drawImage(img, 0, 0, w, h);
      const blob = await new Promise<Blob>((resolve, reject) =>
        canvas.toBlob((b) => (b ? resolve(b) : reject())),
      );
      return new File(
        [blob],
        `Daily-LLM-${slug}-${lang}-${activeRatio.replace(":", "x")}.png`,
        { type: "image/png" },
      );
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
  }, [quick, w, h, lang, handle, entry, experiment, text, angle, layer, head, off]);

  async function save() {
    try {
      const file = await renderImage();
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

  async function copyTweet() {
    try {
      await navigator.clipboard.writeText(buildTweetCopy(entry, lang));
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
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

  const host = hostOf(entry.url);
  const cleanHandle = handle.trim() || "@DailyLLM_ai";
  const rightFooter = cleanHandle + " · Daily LLM";
  const rawSourceLabel = experiment
    ? lang === "en"
      ? "Mini GPT / 27,520 params · local"
      : "Mini GPT / 27,520 参数 · 本地推理"
    : (lang === "en" ? "Source / " : "来源 / ") + entry.source + (host ? " · " + host : "");
  const footerFontSize = isWide ? 25 : 28;
  const maxSourceW = w - 144 - measureWidth(rightFooter, footerFontSize, true) - 36;
  const sourceLabel = (() => {
    let s = rawSourceLabel;
    if (measureWidth(s, footerFontSize, false) <= maxSourceW) return s;
    while (s.length > 6 && measureWidth(s + "…", footerFontSize, false) > maxSourceW) {
      s = s.slice(0, -1).trimEnd();
    }
    return s + "…";
  })();
  const kickerLabel = experiment
    ? lang === "en"
      ? "DAILY LLM  /  MODEL LAB"
      : "DAILY LLM  /  模型手记"
    : `DAILY LLM  /  ${lang === "en" ? meta.labelEn.toUpperCase() : meta.label}`;

  function renderPortrait() {
    const titleSizeRaw = lang === "en" ? 54 : 58;
    const probe = lines(copy.title, titleSizeRaw, 735, 4, true);
    const titleSize = probe.length > 2 ? (lang === "en" ? 46 : 50) : titleSizeRaw;
    const titleLineH = Math.round(titleSize * 1.28);
    const titleLines = lines(copy.title, titleSize, 750, 3, true);
    const titleStartY = 326;
    const afterTitleY = titleStartY + (titleLines.length - 1) * titleLineH;

    const takeLines = lines(copy.take || copy.context, 36, 824, 4, true);
    const takeBoxY = afterTitleY + 46;
    const takeLineH = 52;
    const takeBoxH = 82 + takeLines.length * takeLineH + 22;
    const afterTakeY = takeBoxY + takeBoxH;

    const factsStartY = afterTakeY + 58;
    const pointLinesList = copy.points.slice(0, 3).map((pt) => lines(pt, 32, 840, 2));
    const footerLineY = h - 128;

    return (
      <>
        <rect x="72" y="176" width={tagWidth} height="60" rx="8" fill={accentFill} />
        <text x={72 + tagPad} y="218" fontSize={tagFontSize} fontWeight="700">
          {tagText}
        </text>
        <text x={72 + tagWidth + 28} y="217" fontSize="32" fill="var(--quiet)">
          {entry.date}
        </text>
        <svg x="842" y="160" width="166" height="136" viewBox="0 0 16 13">
          <LineSprite line={entry.line} id={entry.id} />
        </svg>

        {titleLines.map((ln, i) => (
          <text key={i} x="72" y={titleStartY + i * titleLineH} fontSize={titleSize} fontWeight="700">
            {ln}
          </text>
        ))}

        <g>
          <rect
            x="72"
            y={takeBoxY}
            width="936"
            height={takeBoxH}
            rx="16"
            fill="var(--cream)"
            stroke="var(--ink)"
            strokeWidth="2.5"
          />
          <rect x="72" y={takeBoxY} width="12" height={takeBoxH} rx="6" fill={accentFill} />
          <text
            x="114"
            y={takeBoxY + 48}
            fontSize="26"
            fontWeight="700"
            letterSpacing="2"
            fill="var(--quiet)"
          >
            {lang === "en" ? "KEY TAKE" : "核心判断"}
          </text>
          {takeLines.map((ln, i) => (
            <text
              key={i}
              x="114"
              y={takeBoxY + 98 + i * takeLineH}
              fontSize="36"
              fontWeight="600"
            >
              {ln}
            </text>
          ))}
        </g>

        {pointLinesList.length > 0 && (
          <g transform={`translate(72 ${factsStartY})`}>
            <text fontSize="26" fontWeight="700" letterSpacing="2" fill="var(--quiet)">
              {lang === "en" ? "KEY FACTS" : "关键事实"}
            </text>
            {(() => {
              let cursor = 54;
              return pointLinesList.map((ptLines, idx) => {
                const startY = cursor;
                cursor += ptLines.length * 46 + 24;
                if (factsStartY + startY > footerLineY - 40) return null;
                return (
                  <g key={idx}>
                    <circle cx="14" cy={startY - 11} r="8" fill="var(--ink)" />
                    {ptLines.map((ln, li) => (
                      <text key={li} x="44" y={startY + li * 46} fontSize="32">
                        {ln}
                      </text>
                    ))}
                  </g>
                );
              });
            })()}
          </g>
        )}

        {isTall && (
          <g>
            <rect x="72" y="1220" width="936" height="516" rx="24" fill="var(--fog)" />
            <text x="116" y="1296" fontSize="32" fontWeight="700" letterSpacing="1">
              {related.length > 0
                ? lang === "en"
                  ? "CONTEXT & THREAD"
                  : "背景与关联脉络"
                : lang === "en"
                  ? "CONTEXT"
                  : "背景与影响"}
            </text>
            {lines(copy.context || copy.take, 33, 848, related.length > 0 ? 3 : 6).map((ln, i) => (
              <text key={i} x="116" y={1360 + i * 52} fontSize="33" fill="var(--ink)">
                {ln}
              </text>
            ))}
            {related.length > 0 && (
              <g transform="translate(116 1544)">
                <path d="M0 -18 H848" stroke="var(--line)" strokeWidth="2" />
                {related.slice(0, 3).map((rel, i) => {
                  const rc = getCopy(rel, lang);
                  return (
                    <g key={rel.id} transform={`translate(0 ${24 + i * 50})`}>
                      <circle cx="10" cy="-10" r="8" fill={LINES[rel.line].color} stroke="var(--ink)" strokeWidth="2" />
                      <text x="34" y="0" fontSize="28" fill="var(--quiet)">
                        {rel.date.slice(0, 7)}
                      </text>
                      <text x="168" y="0" fontSize="29" fontWeight="600">
                        {lines(rc.title, 29, 670, 1)[0]}
                      </text>
                    </g>
                  );
                })}
              </g>
            )}
          </g>
        )}
      </>
    );
  }

  function renderWide() {
    const titleSizeRaw = lang === "en" ? 50 : 54;
    const probe = lines(copy.title, titleSizeRaw, 830, 4, true);
    const titleSize = probe.length > 2 ? (lang === "en" ? 42 : 46) : titleSizeRaw;
    const titleLineH = Math.round(titleSize * 1.26);
    const titleLines = lines(copy.title, titleSize, 836, 3, true);
    const titleStartY = 282;
    const afterTitleY = titleStartY + (titleLines.length - 1) * titleLineH;

    const takeLines = lines(copy.take || copy.context, 31, 760, 4, true);
    const takeBoxY = Math.max(434, afterTitleY + 42);
    const takeLineH = 46;
    const takeBoxH = Math.min(744 - takeBoxY, 74 + takeLines.length * takeLineH + 20);
    const pointLinesList = copy.points.slice(0, 3).map((pt) => lines(pt, 26, 446, 3));
    const dateX = 72 + tagWidth + 24;
    const dateW = measureWidth(entry.date, 29, false);
    const topMetrics = (entry.metrics ?? []).slice(0, 2);

    return (
      <>
        <rect x="72" y="148" width={tagWidth} height="52" rx="8" fill={accentFill} />
        <text x={72 + tagPad} y="185" fontSize={tagFontSize} fontWeight="700">
          {tagText}
        </text>
        <text x={dateX} y="184" fontSize="29" fill="var(--quiet)">
          {entry.date}
        </text>
        {(() => {
          let mx = dateX + dateW + 22;
          return topMetrics.map((m) => {
            const mw = Math.ceil(measureWidth(m, 22, true)) + 28;
            if (mx + mw > 920) return null;
            const curX = mx;
            mx += mw + 10;
            return (
              <g key={m}>
                <rect
                  x={curX}
                  y="156"
                  width={mw}
                  height="38"
                  rx="19"
                  fill="var(--cream)"
                  stroke="var(--line)"
                  strokeWidth="2"
                />
                <text
                  x={curX + mw / 2}
                  y="182"
                  textAnchor="middle"
                  fontSize="22"
                  fontWeight="700"
                  fill="var(--ink)"
                >
                  {m}
                </text>
              </g>
            );
          });
        })()}

        {titleLines.map((ln, i) => (
          <text key={i} x="72" y={titleStartY + i * titleLineH} fontSize={titleSize} fontWeight="700">
            {ln}
          </text>
        ))}

        <g>
          <rect
            x="72"
            y={takeBoxY}
            width="848"
            height={takeBoxH}
            rx="16"
            fill="var(--cream)"
            stroke="var(--ink)"
            strokeWidth="2.5"
          />
          <rect x="72" y={takeBoxY} width="12" height={takeBoxH} rx="6" fill={accentFill} />
          <text
            x="110"
            y={takeBoxY + 42}
            fontSize="23"
            fontWeight="700"
            letterSpacing="2"
            fill="var(--quiet)"
          >
            {lang === "en" ? "KEY TAKE" : "核心判断"}
          </text>
          {takeLines.map((ln, i) => (
            <text
              key={i}
              x="110"
              y={takeBoxY + 88 + i * takeLineH}
              fontSize="31"
              fontWeight="600"
            >
              {ln}
            </text>
          ))}
        </g>

        <rect x="960" y="148" width="568" height="596" rx="22" fill="var(--fog)" />
        <text
          x="1002"
          y="214"
          fontSize="25"
          fontWeight="700"
          letterSpacing="2"
          fill="var(--quiet)"
        >
          {lang === "en" ? "KEY FACTS" : "关键事实"}
        </text>
        <svg x="1396" y="164" width="96" height="80" viewBox="0 0 16 13">
          <LineSprite line={entry.line} id={entry.id} />
        </svg>
        <path d="M1002 246 H1488" stroke="var(--line)" strokeWidth="2" />

        {pointLinesList.length > 0 ? (
          (() => {
            let cursor = 300;
            return pointLinesList.map((ptLines, idx) => {
              const startY = cursor;
              const blockH = ptLines.length * 38;
              cursor += blockH + 22;
              if (startY + blockH > 728) return null;
              return (
                <g key={idx}>
                  <circle cx="1014" cy={startY - 9} r="7" fill="var(--ink)" />
                  {ptLines.map((ln, li) => (
                    <text key={li} x="1038" y={startY + li * 38} fontSize="26">
                      {ln}
                    </text>
                  ))}
                </g>
              );
            });
          })()
        ) : (
          lines(copy.context, 28, 468, 6).map((ln, i) => (
            <text key={i} x="1002" y={306 + i * 44} fontSize="28">
              {ln}
            </text>
          ))
        )}
      </>
    );
  }

  function renderExperiment() {
    if (isWide) {
      return (
        <>
          <text x="72" y="240" fontSize="72" fontWeight="700">
            {text}
          </text>
          <rect x={92 + text.length * 72} y="168" width="96" height="96" fill="var(--yellow)" />
          <text x={102 + text.length * 72} y="240" fontSize="72">
            {answer.c}
          </text>
          <text x="72" y="328" fontSize="34">
            模型第一候选是「{answer.c}」，概率 {pct(answer.p)}。
          </text>
          <svg x="120" y="360" width="540" height="400">
            <Stack {...{ angle, layer, head, off }} choose={() => {}} />
          </svg>
          <rect x="820" y="148" width="708" height="596" rx="22" fill="var(--fog)" />
          <g transform="translate(866 226)">
            <text fontSize="36" fontWeight="700">
              第 {layer + 1} 层 · H{head + 1}　{off ? "已关闭输出" : "注意力分布"}
            </text>
            <text y="58" fontSize="28" fill="var(--quiet)">
              「{text.slice(-1)}」分配给各位置的注意力权重
            </text>
            {row.map((v, i) => (
              <g key={i} transform={`translate(0 ${136 + i * 74})`}>
                <text fontSize="30">{text[i]}</text>
                <rect x="72" y="-24" width="388" height="26" fill="var(--cream)" />
                <rect x="72" y="-24" width={388 * v} height="26" fill="var(--ink)" />
                <text x="614" textAnchor="end" fontSize="30">
                  {pct(v)}
                </text>
              </g>
            ))}
          </g>
        </>
      );
    }
    return (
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
        {isTall && (
          <svg x="205" y="410" width="670" height="720">
            <Stack {...{ angle, layer, head, off }} choose={() => {}} />
          </svg>
        )}
        <g transform={`translate(72 ${isTall ? 1210 : 508})`}>
          <text fontSize="45" fontWeight="700">
            第 {layer + 1} 层 · H{head + 1}　{off ? "已关闭输出" : "注意力分布"}
          </text>
          <text y="74" fontSize="34">
            「{text.slice(-1)}」分配给各位置的注意力权重
          </text>
          {row.map((v, i) => (
            <g key={i} transform={`translate(0 ${150 + i * 80})`}>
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
              ? `关闭前的第一候选为「${baseline.c}」，概率 ${pct(baseline.p)}。`
              : "用两层、八个注意力头预测下一个字。"}
          </text>
        </g>
      </>
    );
  }

  return (
    <div className={"post" + (isWide ? " wide" : "")}>
      <svg
        ref={ref}
        width={w}
        height={h}
        viewBox={`0 0 ${w} ${h}`}
        fill="var(--ink)"
        color="var(--ink)"
        fontFamily="system-ui, sans-serif"
        fontSize={isWide ? "30" : "38"}
      >
        <rect width={w} height={h} fill="var(--paper)" />
        <text x="72" y={isWide ? 72 : 92} fontSize={isWide ? 26 : 30} letterSpacing="3">
          {kickerLabel}
        </text>
        <path
          d={`M72 ${isWide ? 106 : 132}H${w - 72} M72 ${isWide ? 788 : h - 128}H${w - 72}`}
          stroke="var(--ink)"
          strokeWidth="2"
        />

        {experiment ? renderExperiment() : isWide ? renderWide() : renderPortrait()}

        <text x="72" y={isWide ? 848 : h - 56} fontSize={isWide ? 25 : 28} fill="var(--quiet)">
          {sourceLabel}
        </text>
        <text
          x={w - 72}
          y={isWide ? 848 : h - 56}
          textAnchor="end"
          fontSize={isWide ? 25 : 28}
          fontWeight="600"
          fill="var(--ink)"
        >
          {rightFooter}
        </text>
      </svg>

      {!viewer && (
        <div className="postTools">
          <div className="filters">
            {(["4:5", "16:9", "9:16"] as Ratio[]).map((r) => (
              <button key={r} aria-pressed={activeRatio === r} onClick={() => setRatio(r)}>
                {DIMS[r].label}
              </button>
            ))}
            {!experiment && (
              <>
                <span className="toolSep" />
                <button aria-pressed={lang === "zh"} onClick={() => setLang("zh")}>
                  中
                </button>
                <button
                  aria-pressed={lang === "en"}
                  disabled={!copy.hasEn}
                  title={copy.hasEn ? "切换英文图卡" : "该条目暂无英文版"}
                  onClick={() => setLang("en")}
                >
                  EN
                </button>
              </>
            )}
          </div>

          <div className="filters handleRow">
            <label className="handleInput">
              <span>署名</span>
              <input
                type="text"
                value={handle}
                placeholder="@DailyLLM_ai"
                onChange={(e) => {
                  setHandle(e.target.value);
                  saveXHandle(e.target.value);
                }}
              />
            </label>
          </div>

          <div className="filters">
            <button onClick={copyTweet}>
              {copied ? "已复制 X 配文 ✓" : "复制 X 配文"}
            </button>
            <button className="ink" onClick={save}>
              下载 PNG ↓
            </button>
            {quick && png && navigator.canShare?.({ files: [png] }) && (
              <button onClick={share}>系统分享 ↗</button>
            )}
          </div>

          {quick && (
            <small className="postMeta">
              {w} × {h}　·　{hint}
            </small>
          )}
          {error && <p>操作失败，请重试或下载 PNG。</p>}
        </div>
      )}

    </div>
  );
}
