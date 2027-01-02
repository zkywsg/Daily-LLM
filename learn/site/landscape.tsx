import { Pixel } from "./design/lab";
const sprites = [
  [
    ".....kkkkkk.....",
    "....kyyyyyyk....",
    "...kywwyyyyyk...",
    "...kywyyyyyyk...",
    "...kyyykkyyyk...",
    "....kykyykyk....",
    ".....kykkyk.....",
    ".....kwwwwk.....",
    ".....kggggk.....",
    "......kkkk......",
  ],
  [
    "....kkkkk.......",
    "...kyyyyk..kkk..",
    ".kkkkkkkkkkkkkk.",
    "kpppppkkkkpppppk",
    "kppppkwwwwkppppk",
    "kwwwkwkbbkwkwwwk",
    "kwwwkwkbbkwkwwwk",
    "kwwwkwkkkkwkwwwk",
    "kggggkwwwwkggggk",
    ".kkkkkkkkkkkkkk.",
  ],
  [
    "..kkkkkkkkkkkk..",
    ".kwwwwwwwwwwwwk.",
    ".kwkkkkkkkkkkwk.",
    ".kwkggggggggkwk.",
    ".kwkgwgggwggkwk.",
    ".kwkggwwwgggkwk.",
    ".kwkkkkkkkkkkwk.",
    ".kwwwwwwwwppwwk.",
    "..kkkkkkkkkkkk..",
    ".....kggggk.....",
    "...kkkkkkkkkk...",
  ],
  [
    ".......kk.......",
    ".......kk.......",
    "...kkkkkkkkkk...",
    "..kwwwwwwwwwwk..",
    ".kkwkkkkkkkkwk k.".replace(" ", ""),
    "kykwkgbggbgkwkyk",
    "kykwkgbggbgkwkyk",
    ".kkwkkkkkkkkwkk.",
    "..kwwwwppwwwwk..",
    "...kkkkkkkkkk...",
    "....kggggggk....",
    "...kyyyyyyyyk...",
    "....kkkkkkkk....",
  ],
  [
    "....kkkkkkkk....",
    "..kkbbbbbbbbkk..",
    ".kbbbbbbbbbbbbk.",
    "kbbwwbbwwbbwwbbk",
    "kbbwwbbwwbbwwbbk",
    "kbbbbbbbbbbbbbbk",
    ".kbbbbbbbbbbbbk.",
    "..kkbbkkkkkkkk..",
    "...kbk..........",
    "...kk...........",
  ],
];
const colors: Record<string, string> = {
  k: "ink",
  g: "pine",
  b: "blue",
  p: "peach",
  y: "yellow",
  w: "cream",
};
export function Sprite({ name }: { name: string }) {
  if (/Transformer|GPT-2/.test(name)) return <Pixel index={0} />;
  if (/JPEG/.test(name))
    return (
      <svg viewBox="0 0 16 13" shapeRendering="crispEdges" aria-hidden="true">
        <path d="M0 0h16v13H0z" fill="var(--ink)" />
        <path d="M1 1h14v11H1z" fill="var(--cream)" />
        <path d="M2 2h12v8H2z" fill="var(--blue)" />
        <path d="M10 3h3v3h-3z" fill="var(--yellow)" />
        <path d="M2 9h1V7h2V5h2v2h2v2h2V8h2V7h1v3H2Z" fill="var(--pine)" />
      </svg>
    );
  const i = /Alex|ResNet|GAN|CLIP|FLUX|Veo|Sora|Stable Diffusion|U-Net|DDPM|ControlNet|SAM/.test(name)
    ? 1
    : /RT-|π|Genie/.test(name)
      ? 3
      : /GPT|R1|o1|o3|BERT|Word|LSTM|Gemini|Claude|Muse|Llama|LLaMA|Qwen|DeepSeek|Mistral|Mixtral|Grok|Kimi|Doubao|Seq2Seq|PaLM|Gemma|LLaVA/.test(name)
        ? 4
        : /信息|感知|反向/.test(name)
          ? 0
          : 2;
  return (
    <svg viewBox="0 0 16 13" shapeRendering="crispEdges" aria-hidden="true">
      {sprites[i].flatMap((r, y) =>
        [...r].map((c, x) =>
          c === "." ? null : (
            <rect
              key={x + "-" + y}
              x={x}
              y={y + 13 - sprites[i].length}
              width="1"
              height="1"
              fill={"var(--" + colors[c] + ")"}
            />
          ),
        ),
      )}
    </svg>
  );
}
export function StorySprite({ kind }: { kind?: string }) {
  const idx =
    kind === "lawsuit"
      ? 2
      : kind === "security"
        ? 3
        : kind === "market"
          ? 1
          : kind === "release"
            ? 4
            : 0;
  return (
    <svg viewBox="0 0 16 13" shapeRendering="crispEdges" aria-hidden="true">
      {sprites[idx].flatMap((r, y) =>
        [...r].map((c, x) =>
          c === "." ? null : (
            <rect
              key={x + "-" + y}
              x={x}
              y={y + 13 - sprites[idx].length}
              width="1"
              height="1"
              fill={"var(--" + colors[c] + ")"}
            />
          ),
        ),
      )}
    </svg>
  );
}
export function LineSprite({
  line,
  id,
}: {
  line: "tech" | "model" | "event" | "oss";
  id?: string;
}) {
  if (id === "transformer-2017") return <Pixel index={0} />;
  const idx = line === "tech" ? 2 : line === "model" ? 4 : line === "oss" ? 3 : 1;
  return (
    <svg viewBox="0 0 16 13" shapeRendering="crispEdges" aria-hidden="true">
      {sprites[idx].flatMap((r, y) =>
        [...r].map((c, x) =>
          c === "." ? null : (
            <rect
              key={x + "-" + y}
              x={x}
              y={y + 13 - sprites[idx].length}
              width="1"
              height="1"
              fill={"var(--" + colors[c] + ")"}
            />
          ),
        ),
      )}
    </svg>
  );
}
export function Valley() {
  return (
    <svg className="valley" viewBox="0 0 1100 290" preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <pattern id="grass" width="83" height="49" patternUnits="userSpaceOnUse">
          <path d="M10 30h4v4h4v-7h4v10H10zM62 6h6v3h-6z" fill="var(--pine)" opacity=".4" />
        </pattern>
        <g id="fir" stroke="var(--ink)" strokeWidth="1.6" strokeLinejoin="round">
          <path d="M-3 0v-19h6V0z" fill="var(--peach)" />
          <path d="M0-55l-12 22h5l-11 18h6l-10 10h44L12-15h6L7-33h5Z" fill="var(--pine)" />
          <path d="M0-48L-5-36H0l-8 16h6l-7 10" stroke="var(--mint)" strokeWidth="3" fill="none" />
        </g>
      </defs>
      <circle cx="846" cy="76" r="50" fill="var(--yellow)" />
      <path
        d="M0 99L90 43l27 19 52-38 118 91 82-48 95 49 77-41 58 33 130-86 49 43 35-12 45 43 123-51 119 63V180H0Z"
        fill="var(--fog)"
      />
      <path
        d="M130 52l39-28 42 33-32-9-11 10-11-12zM678 56l51-34 38 33-31-8-9 9-12-12z"
        fill="var(--cream)"
      />
      <path d="M0 94Q80 54 210 119T490 106T770 106T1100 78V290H0Z" fill="var(--mint)" />
      <path d="M0 131Q100 171 242 110T531 135T822 125T1100 134V290H0Z" fill="var(--meadow)" />
      <path d="M0 131Q100 171 242 110T531 135T822 125T1100 134V290H0Z" fill="url(#grass)" />
      {[
        [28, 175, 1.1],
        [62, 173, 0.66],
        [188, 270, 0.9],
        [225, 274, 1.38],
        [257, 266, 0.75],
        [416, 132, 0.9],
        [447, 146, 1.3],
        [640, 126, 0.7],
        [665, 135, 1.05],
        [869, 267, 1.2],
        [897, 267, 0.8],
        [1072, 147, 1.3],
        [1038, 145, 0.75],
      ].map(([x, y, s]) => (
        <use key={x} href="#fir" transform={"translate(" + x + " " + y + ") scale(" + s + ")"} />
      ))}
      {[75, 301, 515, 931].map((x, i) => (
        <path
          key={x}
          transform={"translate(" + x + " " + (i % 2 ? 44 : 18) + ")"}
          d="M0 18h9v-8h10V2h21v7h10v6h15v7H0Z"
          fill="var(--cream)"
        />
      ))}
      {Array.from({ length: 36 }, (_, i) => (
        <path
          key={i}
          transform={"translate(" + ((i * 157) % 1090) + " " + (228 + (i % 5) * 13) + ")"}
          d="M0 0h4v-4h4v4h4v4H8v4H4V4H0Z"
          fill={i % 2 ? "var(--cream)" : "var(--peach)"}
        />
      ))}
    </svg>
  );
}
