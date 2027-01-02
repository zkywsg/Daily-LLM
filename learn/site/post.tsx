import { useEffect, useRef, useState } from "react";
import { getCompanionImages, resolveMediaUrl, type CompanionImage } from "./companion-media";
import { Pixel, Stack, type useExperiment } from "./design/lab";
import { LineSprite } from "./landscape";
import {
  buildTweetCopy,
  buildWeChatCopy,
  buildWeChatHtml,
  getCopy,
  getWeChatParts,
  LINES,
  loadXHandle,
  saveXHandle,
  type Lang,
  type TimelineEntry,
} from "./timeline";

export type Ratio = "16:9" | "2.35:1" | "4:5" | "9:16";

const DIMS: Record<Ratio, { w: number; h: number; label: string; hint: string }> = {
  "16:9": { w: 1600, h: 900, label: "横版 16:9", hint: "公众号正文横图 · X 横卡" },
  "2.35:1": { w: 1800, h: 766, label: "封面 2.35:1", hint: "公众号头条封面（900×383 @2x）" },
  "4:5": { w: 1080, h: 1350, label: "竖版 4:5", hint: "X / 小红书竖图" },
  "9:16": { w: 1080, h: 1920, label: "长图 9:16", hint: "完整背景与关联脉络" },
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
  initialRatio,
}: {
  entry: TimelineEntry;
  allEntries?: TimelineEntry[];
  lab: ReturnType<typeof useExperiment>;
  experiment?: boolean;
  viewer?: boolean;
  quick?: boolean;
  initialLang?: Lang;
  initialRatio?: Ratio;
}) {
  const [ratio, setRatio] = useState<Ratio>(initialRatio ?? (quick ? "16:9" : "9:16"));
  const [lang, setLang] = useState<Lang>(initialLang);
  const [handle, setHandle] = useState<string>(() => loadXHandle());
  const [copiedMode, setCopiedMode] = useState<"wechat" | "x" | null>(null);
  const [error, fail] = useState(false);
  const [showCopyPreview, setShowCopyPreview] = useState(false);
  const [previewImg, setPreviewImg] = useState<CompanionImage | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const ref = useRef<SVGSVGElement>(null);

  useEffect(() => {
    setLang(initialLang);
    setShowCopyPreview(false);
    setPreviewImg(null);
  }, [initialLang, entry.id]);

  useEffect(() => {
    if (initialRatio) setRatio(initialRatio);
  }, [initialRatio, entry.id]);

  const activeRatio: Ratio = viewer ? "9:16" : ratio;
  const { w, h, hint } = DIMS[activeRatio];
  const isCover = activeRatio === "2.35:1";
  const isWide = activeRatio === "16:9" || isCover;
  const isTall = activeRatio === "9:16";
  const companions = !viewer && !experiment ? getCompanionImages(entry.id) : [];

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
        `Daily-LLM-${slug}-${lang}-${activeRatio.replace(":", "x").replace(".", "_")}.png`,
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
      setCopiedMode("x");
      setTimeout(() => setCopiedMode(null), 1800);
    } catch {
      fail(true);
    }
  }

  async function copyWeChat() {
    const plain = buildWeChatCopy(entry, lang);
    const svg = ref.current;
    const style = svg ? svg.ownerDocument.defaultView?.getComputedStyle(svg) : null;
    const resolveVar = (val: string) => {
      const m = /^var\((--[\w-]+)\)$/.exec(val.trim());
      return m && style ? style.getPropertyValue(m[1]).trim() || val : val;
    };
    const palette = style
      ? {
          ink: style.getPropertyValue("--ink").trim() || "currentColor",
          quiet: style.getPropertyValue("--quiet").trim() || "currentColor",
          cream: style.getPropertyValue("--cream").trim() || "transparent",
          line: style.getPropertyValue("--line").trim() || "currentColor",
          accent: resolveVar(meta.color),
        }
      : undefined;
    const html = buildWeChatHtml(entry, lang, palette);

    try {
      if (typeof ClipboardItem !== "undefined" && navigator.clipboard?.write) {
        await navigator.clipboard.write([
          new ClipboardItem({
            "text/html": new Blob([html], { type: "text/html" }),
            "text/plain": new Blob([plain], { type: "text/plain" }),
          }),
        ]);
      } else {
        await navigator.clipboard.writeText(plain);
      }
      setCopiedMode("wechat");
      setTimeout(() => setCopiedMode(null), 1800);
    } catch {
      try {
        await navigator.clipboard.writeText(plain);
        setCopiedMode("wechat");
        setTimeout(() => setCopiedMode(null), 1800);
      } catch {
        fail(true);
      }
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

  async function downloadCompanion(item: CompanionImage) {
    const resolved = resolveMediaUrl(item.src);
    setDownloadingId(item.id);
    try {
      const res = await fetch(resolved);
      if (!res.ok) throw new Error("fetch failed");
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.download = item.filename;
      link.href = objUrl;
      link.click();
      setTimeout(() => URL.revokeObjectURL(objUrl), 60000);
    } catch {
      const link = document.createElement("a");
      link.download = item.filename;
      link.href = resolved;
      link.target = "_blank";
      link.rel = "noreferrer";
      link.click();
    } finally {
      setTimeout(() => setDownloadingId(null), 500);
    }
  }

  async function downloadAllCompanions() {
    for (const item of companions) {
      await downloadCompanion(item);
      await new Promise((r) => setTimeout(r, 260));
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

  function renderCover() {
    const titleSizeRaw = lang === "en" ? 54 : 58;
    const probe = lines(copy.title, titleSizeRaw, 1088, 4, true);
    const titleSize = probe.length > 2 ? (lang === "en" ? 44 : 48) : titleSizeRaw;
    const titleLineH = Math.round(titleSize * 1.24);
    const titleLines = lines(copy.title, titleSize, 1096, 2, true);
    const titleStartY = 266;
    const afterTitleY = titleStartY + (titleLines.length - 1) * titleLineH;

    const takeLines = lines(copy.take || copy.context, 30, 1030, 2, true);
    const takeBoxY = Math.max(418, afterTitleY + 42);
    const takeBoxH = Math.min(636 - takeBoxY, 68 + takeLines.length * 44 + 22);
    const badgeMetrics = (entry.metrics ?? []).slice(0, 2);

    return (
      <>
        <rect x="72" y="138" width={tagWidth} height="52" rx="8" fill={accentFill} />
        <text x={72 + tagPad} y="175" fontSize={tagFontSize} fontWeight="700">
          {tagText}
        </text>
        <text x={72 + tagWidth + 24} y="174" fontSize="29" fill="var(--quiet)">
          {entry.date}
        </text>

        {titleLines.map((ln, i) => (
          <text key={i} x="72" y={titleStartY + i * titleLineH} fontSize={titleSize} fontWeight="700">
            {ln}
          </text>
        ))}

        <g>
          <rect
            x="72"
            y={takeBoxY}
            width="1120"
            height={takeBoxH}
            rx="16"
            fill="var(--cream)"
            stroke="var(--ink)"
            strokeWidth="2.5"
          />
          <rect x="72" y={takeBoxY} width="12" height={takeBoxH} rx="6" fill={accentFill} />
          <text
            x="110"
            y={takeBoxY + 40}
            fontSize="22"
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
              y={takeBoxY + 86 + i * 44}
              fontSize="30"
              fontWeight="600"
            >
              {ln}
            </text>
          ))}
        </g>

        <rect x="1244" y="136" width="484" height="500" rx="24" fill="var(--fog)" />
        <svg x="1394" y={badgeMetrics.length ? 204 : 292} width="184" height="150" viewBox="0 0 16 13">
          <LineSprite line={entry.line} id={entry.id} />
        </svg>
        {badgeMetrics.length > 0 ? (
          badgeMetrics.map((m, i) => {
            const label = lines(m, 25, 380, 1, true)[0];
            const pw = Math.min(416, Math.max(180, Math.ceil(measureWidth(label, 25, true)) + 48));
            const px = 1486 - pw / 2;
            const py = 408 + i * 68;
            return (
              <g key={m}>
                <rect
                  x={px}
                  y={py}
                  width={pw}
                  height="52"
                  rx="26"
                  fill="var(--cream)"
                  stroke="var(--ink)"
                  strokeWidth="2"
                />
                <text
                  x="1486"
                  y={py + 35}
                  textAnchor="middle"
                  fontSize="25"
                  fontWeight="700"
                  fill="var(--ink)"
                >
                  {label}
                </text>
              </g>
            );
          })
        ) : (
          <text
            x="1486"
            y="498"
            textAnchor="middle"
            fontSize="25"
            fontWeight="700"
            fill="var(--quiet)"
          >
            {lines(entry.source, 25, 400, 1, true)[0]}
          </text>
        )}
      </>
    );
  }

  function renderExperiment() {
    if (isCover) {
      return (
        <>
          <g transform="translate(72 162) scale(1.6)">
            <Pixel index={index} />
          </g>
          <text x="200" y="246" fontSize="72" fontWeight="700">
            {text}
          </text>
          <rect x={220 + text.length * 72} y="174" width="96" height="96" fill="var(--yellow)" />
          <text x={232 + text.length * 72} y="246" fontSize="72">
            {answer.c}
          </text>
          <text x="72" y="346" fontSize="34">
            第一候选「{answer.c}」· 概率 {pct(answer.p)}
          </text>
          <text x="72" y="424" fontSize="28" fill="var(--quiet)">
            2 层 · 8 个注意力头 · 27,520 参数浏览器本地推理
          </text>
          <rect x="1032" y="136" width="696" height="500" rx="24" fill="var(--fog)" />
          <g transform="translate(1078 206)">
            <text fontSize="30" fontWeight="700">
              第 {layer + 1} 层 · H{head + 1}　{off ? "已关闭输出" : "注意力分布"}
            </text>
            {row.slice(0, 5).map((v, i) => (
              <g key={i} transform={`translate(0 ${72 + i * 68})`}>
                <text fontSize="28">{text[i]}</text>
                <rect x="68" y="-22" width="388" height="24" fill="var(--cream)" />
                <rect x="68" y="-22" width={388 * v} height="24" fill="var(--ink)" />
                <text x="588" textAnchor="end" fontSize="28">
                  {pct(v)}
                </text>
              </g>
            ))}
          </g>
        </>
      );
    }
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
        <text x="72" y={isCover ? 66 : isWide ? 72 : 92} fontSize={isWide ? 26 : 30} letterSpacing="3">
          {kickerLabel}
        </text>
        <path
          d={`M72 ${isCover ? 96 : isWide ? 106 : 132}H${w - 72} M72 ${isCover ? 672 : isWide ? 788 : h - 128}H${w - 72}`}
          stroke="var(--ink)"
          strokeWidth="2"
        />

        {experiment
          ? renderExperiment()
          : isCover
            ? renderCover()
            : isWide
              ? renderWide()
              : renderPortrait()}

        <text x="72" y={isCover ? 726 : isWide ? 848 : h - 56} fontSize={isWide ? 25 : 28} fill="var(--quiet)">
          {sourceLabel}
        </text>
        <text
          x={w - 72}
          y={isCover ? 726 : isWide ? 848 : h - 56}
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
            {(["16:9", "2.35:1", "4:5", "9:16"] as Ratio[]).map((r) => (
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
            <button onClick={copyWeChat}>
              {copiedMode === "wechat" ? "已复制公众号文案 ✓" : "复制公众号文案"}
            </button>
            <button
              aria-pressed={showCopyPreview}
              onClick={() => setShowCopyPreview((v) => !v)}
            >
              {showCopyPreview ? "收起文案" : "预览文案"}
            </button>
            <button onClick={copyTweet}>
              {copiedMode === "x" ? "已复制 X 配文 ✓" : "复制 X 配文"}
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

      {!viewer && !experiment && showCopyPreview && (() => {
        const parts = getWeChatParts(entry, lang);
        const charCount = buildWeChatCopy(entry, lang).replace(/\s+/g, "").length;
        return (
          <section
            className="wechatPreview"
            aria-label={lang === "en" ? "WeChat copy preview" : "公众号文案预览"}
          >
            <div className="wechatPreviewHead">
              <b>{lang === "en" ? "WeChat Layout Preview" : "公众号短版排版预览"}</b>
              <span>
                {lang === "en"
                  ? `~${charCount} chars · paste-ready`
                  : `约 ${charCount} 字 · 适配公众号粘贴`}
              </span>
            </div>
            <div className="wechatPreviewBody">
              <p className="wechatPreviewTitle">
                <span className="wechatPreviewTag" style={{ background: accentFill }}>
                  {parts.lineName}
                </span>
                {parts.title}
              </p>
              {parts.lead && <p className="wechatPreviewLead">{parts.lead}</p>}
              {parts.bullets.length > 0 && (
                <div className="wechatPreviewBullets">
                  {parts.bullets.map((b, i) => (
                    <p key={i}>· {b}</p>
                  ))}
                </div>
              )}
              {parts.footer && <p className="wechatPreviewFoot">{parts.footer}</p>}
            </div>
          </section>
        );
      })()}

      {companions.length > 0 && (
        <section className="companionPanel" aria-label={lang === "en" ? "Related backup images" : "相关备选配图"}>
          <div className="companionHead">
            <div className="companionTitleGroup">
              <b>
                {lang === "en"
                  ? `Related Backup Images · ${companions.length}`
                  : `相关备选配图 · ${companions.length} 张`}
              </b>
              <span>
                {lang === "en"
                  ? "16:9 watermark-free · ready for WeChat & X posts"
                  : "16:9 原创无水印 · 适配公众号正文与 X 配图"}
              </span>
            </div>
            {companions.length > 1 && (
              <button type="button" className="companionAllBtn" onClick={downloadAllCompanions}>
                {lang === "en" ? "Download All ↓" : "一键下载全部 ↓"}
              </button>
            )}
          </div>

          {previewImg && (
            <div className="companionLightbox">
              <img
                src={resolveMediaUrl(previewImg.src)}
                alt={lang === "en" ? previewImg.captionEn : previewImg.captionZh}
              />
              <div className="companionLightboxBar">
                <div className="companionLightboxCopy">
                  <b>{lang === "en" ? previewImg.kindEn : previewImg.kindZh}</b>
                  <span>{lang === "en" ? previewImg.captionEn : previewImg.captionZh}</span>
                  {previewImg.credit && <small className="companionCredit">{previewImg.credit}</small>}
                </div>
                <div className="companionActions">
                  <button
                    type="button"
                    className="ink"
                    onClick={() => downloadCompanion(previewImg)}
                  >
                    {lang === "en" ? "Download JPG ↓" : "下载此图 ↓"}
                  </button>
                  <button type="button" onClick={() => setPreviewImg(null)}>
                    {lang === "en" ? "Close ×" : "收起预览 ×"}
                  </button>
                </div>
              </div>
            </div>
          )}

          <div
            className={
              "companionGrid" +
              (companions.length === 1 ? " single" : companions.length >= 3 ? " tri" : "")
            }
          >
            {companions.map((item) => {
              const isOpen = previewImg?.id === item.id;
              return (
                <article key={item.id} className={"companionCard" + (isOpen ? " active" : "")}>
                  <button
                    type="button"
                    className="companionThumbBtn"
                    onClick={() => setPreviewImg(isOpen ? null : item)}
                    title={lang === "en" ? "Click to enlarge preview" : "点击放大预览"}
                  >
                    <img
                      src={resolveMediaUrl(item.src)}
                      alt={lang === "en" ? item.captionEn : item.captionZh}
                      loading="lazy"
                    />
                    <span className="companionZoomHint">
                      {isOpen
                        ? lang === "en"
                          ? "Previewing"
                          : "预览中"
                        : lang === "en"
                          ? "Zoom"
                          : "点击放大"}
                    </span>
                  </button>
                  <div className="companionMeta">
                    <div className="companionMetaTop">
                      <span className="companionKind">
                        {lang === "en" ? item.kindEn : item.kindZh}
                      </span>
                      <button
                        type="button"
                        className="companionDlBtn"
                        disabled={downloadingId === item.id}
                        onClick={() => downloadCompanion(item)}
                      >
                        {downloadingId === item.id
                          ? lang === "en"
                            ? "Saving…"
                            : "下载中…"
                          : lang === "en"
                            ? "JPG ↓"
                            : "下载 JPG ↓"}
                      </button>
                    </div>
                    <p>{lang === "en" ? item.captionEn : item.captionZh}</p>
                    {item.credit && <small className="companionCredit">{item.credit}</small>}
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
