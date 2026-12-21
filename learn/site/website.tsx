import { useState, useRef, useLayoutEffect } from "react";
import { events, releases, tracks, type Milestone } from "./events";
import { Experiment, Pixel, useExperiment } from "./design/lab";
import { Sprite } from "./landscape";
import { Scores } from "./scores";
import { Post } from "./post";
import { Digest, type Story } from "./digest";
export const pages = ["演进地图", "内部图解", "技术档案", "模型测评", "分享图卡", "大事记"];
import { EvolutionMap } from "./map";
const finds = (name: string) => events.find((e) => e.name === name)!;
const ranges = [
  [1948, 2011],
  [2012, 2016],
  [2017, 2021],
  [2022, 2026],
];
const gpt = (e: Milestone) =>
  !e.date && e.track === 1 && !["LSTM", "Word2Vec", "BERT"].includes(e.name);
function ImageLesson() {
  const [edge, set] = useState(0);
  const data = Array.from({ length: 16 }, (_, y) =>
    Array.from({ length: 16 }, (_, x) => Number((x - 8) ** 2 + (y - 8) ** 2 < 37)),
  );
  return (
    <div className="lesson">
      <h2>卷积怎样找到轮廓？</h2>
      <p>用一个简化的 3 × 3 差分核扫过圆形。白色表示响应为零，颜色越深表示两侧差异越大。</p>
      <div className="filters">
        {["左右差分", "上下差分"].map((v, i) => (
          <button key={v} aria-pressed={edge === i} onClick={() => set(i)}>
            {v}
          </button>
        ))}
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
      <p>这是卷积原理演示，未加载原模型权重。</p>
    </div>
  );
}
export default function Website({
  page,
  setPage,
  mobile,
  viewer,
  openX,
}: {
  page: number;
  setPage: (n: number) => void;
  mobile: boolean;
  viewer: boolean;
  openX: () => void;
}) {
  const atlas = useRef<HTMLDivElement>(null);
  const readingPosition = useRef(0);
  useLayoutEffect(() => {
    if (!mobile) return;
    const win = atlas.current?.ownerDocument.defaultView;
    win?.scrollTo(0, page === 5 ? readingPosition.current : 0);
  }, [page, mobile]);
  const lab = useExperiment();
  const [shot, capture] = useState<Story | Milestone | "lab" | null>(null);
  const [mapItem, setMapItem] = useState(releases[releases.length - 1]);
  const [item, choose] = useState(finds("Transformer")),
    [track, filter] = useState(-1),
    [range, period] = useState(-1),
    [experiment, showLab] = useState(true);
  function pick(e: Milestone) {
    choose(e);
    showLab(gpt(e));
  }
  function open(e: Milestone) {
    pick(e);
    setPage(1);
  }
  const list = events.filter(
    (e) =>
      (track === -1 || track === e.track) &&
      (range === -1 || (e.year >= ranges[range][0] && e.year <= ranges[range][1])),
  );
  const related = events.filter((e) => e.track === item.track);
  const sheet = <Post {...{ lab, item, experiment, viewer, openX }} />;

  return (
    <>
      {viewer && (
        <div className="paper viewer">
          {page === 0 ? <Post lab={lab} item={mapItem} viewer experiment={false} /> : sheet}
        </div>
      )}
      <div
        ref={atlas}
        className={
          "paper atlas" + (mobile ? " phone" : "") + (mobile && page === 5 ? " reading" : "")
        }
        hidden={viewer}
      >
        {shot && (
          <dialog
            className="shot"
            aria-label="截图分享"
            ref={(node) => {
              if (node && !node.open) {
                node.showModal();
                node.ownerDocument.defaultView?.frameElement?.scrollIntoView({
                  block: "center",
                  behavior: "instant",
                });
              }
            }}
            onClose={() => capture(null)}
          >
            <div className="shotHead">
              <strong>截图分享</strong>
              <form method="dialog">
                <button aria-label="关闭截图">关闭 ×</button>
              </form>
            </div>
            <Post
              quick
              lab={lab}
              item={shot !== "lab" && "track" in shot ? shot : item}
              news={shot !== "lab" && "title" in shot ? shot : undefined}
              viewer={false}
              experiment={shot === "lab"}
            />
          </dialog>
        )}
        <header>
          <button className="brand" onClick={() => setPage(mobile ? 5 : 0)}>
            <Pixel index={0} />
            Daily LLM
          </button>
          {mobile ? (
            page === 5 ? (
              <span className="readerLabel">科技大事记</span>
            ) : (
              <button onClick={() => setPage(5)}>← 返回大事记</button>
            )
          ) : (
            <>
              <nav>
                {[5, 0].map((i) => (
                  <button key={i} aria-pressed={page === i} onClick={() => setPage(i)}>
                    {pages[i]}
                  </button>
                ))}
              </nav>
            </>
          )}
        </header>
        {(mobile || page === 5) && (
          <div hidden={page !== 5}>
            <Digest open={open} capture={capture} mobile={mobile} />
            {mobile && (
              <button
                className="readerMap"
                onClick={() => {
                  readingPosition.current = atlas.current?.ownerDocument.defaultView?.scrollY ?? 0;
                  setPage(0);
                }}
              >
                探索 AI 演进地图 →
              </button>
            )}
          </div>
        )}
        <div hidden={page !== 0}>
          <EvolutionMap
            capture={capture}
            item={mapItem}
            pick={(e) => {
              setMapItem(e);
              choose(e);
              showLab(false);
            }}
            open={open}
            archive={() => setPage(2)}
          />
          {!mobile && (
            <div className="mapExtras">
              <button onClick={() => setPage(2)}>查技术档案 →</button>
              <button onClick={() => setPage(3)}>比较模型成绩 →</button>
            </div>
          )}
          <div className="feature">
            <div>
              <small>动手实验　 /　 01</small>
              <h2>关掉一个注意力头，会怎样？</h2>
              <p>用 Daily-LLM 训练的迷你 GPT 接一句「熊猫住在」，观察八个注意力头的分工。</p>
            </div>
            <div className="sentence">
              <Pixel index={0} />
              熊猫住在 <mark>?</mark>
            </div>
            <button className="ink" onClick={() => open(finds("Transformer"))}>
              拆开模型 →
            </button>
          </div>
          <div className="feature">
            <div>
              <small>动手实验　 /　 02</small>
              <h2>一张图，怎样变成一圈轮廓？</h2>
            </div>
            <button onClick={() => open(finds("AlexNet"))}>试试卷积 →</button>
          </div>
        </div>
        {page === 1 && (
          <>
            <div className="crumb">
              <button onClick={() => setPage(0)}>← 地图</button>
              <select
                aria-label="切换技术节点"
                value={item.name}
                onChange={(e) => pick(finds(e.target.value))}
              >
                {events.map((e) => (
                  <option key={e.name} value={e.name}>
                    {e.year} · {e.name}
                  </option>
                ))}
              </select>
              {!mobile && <button onClick={() => setPage(4)}>编辑图卡</button>}
              <button className="ink" onClick={() => capture(gpt(item) ? "lab" : item)}>
                截图 ↗
              </button>
            </div>
            <div className="summary">
              <Sprite name={item.name} />
              <div>
                {item.date && (
                  <small>
                    {item.date}　/　{item.vendor} · 官方发布
                  </small>
                )}
                <h2>{item.name}</h2>
                <p>
                  {item.story}{" "}
                  {item.url && (
                    <a href={item.url} target="_blank" rel="noreferrer">
                      资料 ↗
                    </a>
                  )}
                </p>
              </div>
            </div>
            {gpt(item) ? (
              <>
                <div className="caption">
                  原理实验　/　迷你 GPT · 27,520 参数 · 本地推理 · 展示解码器结构，未加载{" "}
                  {item.name} 原模型
                </div>
                <Experiment state={lab} />
                <button className="ink" onClick={() => capture("lab")}>
                  截图分享实验结果 ↗
                </button>
              </>
            ) : ["AlexNet", "ResNet"].includes(item.name) ? (
              <ImageLesson />
            ) : (
              <div className="lesson">
                <small>{tracks[item.track]}　 /　 同领域时间线</small>
                <h2>放回历史中看</h2>
                <div className="neighbors">
                  {related.map((e) => (
                    <button key={e.name} aria-pressed={item === e} onClick={() => pick(e)}>
                      <Sprite name={e.name} />
                      {e.year} · {e.name}
                    </button>
                  ))}
                </div>
                <p>
                  本页为历史条目。可动手操作的结构图解见{" "}
                  <button onClick={() => open(finds("Transformer"))}>迷你 GPT</button> 和{" "}
                  <button onClick={() => open(finds("AlexNet"))}>卷积实验</button>。
                </p>
              </div>
            )}
          </>
        )}
        {page === 2 && (
          <>
            <div className="headline">
              <div>
                <small>TECH ARCHIVE　 /　 历史回放</small>
                <h1>技术档案</h1>
                <p>按领域查看收录密度。数字只表示精选条目数量，不能反映全行业的热度。</p>
              </div>
              <button
                onClick={() => {
                  filter(-1);
                  period(-1);
                }}
              >
                重置筛选
              </button>
            </div>
            <div className="archive">
              <div>
                <div className="heat">
                  <span />
                  {ranges.map(([a, b], i) => (
                    <button
                      key={a}
                      aria-pressed={range === i}
                      onClick={() => period(range === i ? -1 : i)}
                    >
                      {a}
                      <br />–{b}
                    </button>
                  ))}
                </div>
                {tracks.map((name, t) => (
                  <div className="heat" key={name}>
                    <button aria-pressed={track === t} onClick={() => filter(track === t ? -1 : t)}>
                      {name}
                    </button>
                    {ranges.map(([a, b], r) => {
                      const count = events.filter(
                        (e) => e.track === t && e.year >= a && e.year <= b,
                      ).length;
                      return (
                        <button
                          disabled={!count}
                          key={a}
                          style={{
                            backgroundColor:
                              "color-mix(in srgb,var(--pine) " +
                              Math.min(85, 17 * count) +
                              "%,var(--cream))",
                          }}
                          aria-pressed={range === r && track === t}
                          onClick={() => {
                            filter(t);
                            period(r);
                          }}
                        >
                          {count || "·"}
                        </button>
                      );
                    })}
                  </div>
                ))}
              </div>
              <div>
                <small>由新到旧　 /　 {list.length} 个节点</small>
                {!list.length && <p>该时期没有收录此领域的条目，请调整筛选。</p>}
                {[...list].reverse().map((e) => (
                  <button className="entry" key={e.name} onClick={() => open(e)}>
                    <time>{e.year}</time>
                    <b>{e.name}</b>
                    <span>{tracks[e.track]} ↗</span>
                  </button>
                ))}
              </div>
            </div>
          </>
        )}
        {page === 3 && (
          <>
            <div className="headline">
              <div>
                <small>BENCHMARKS　 /　 模拟数据</small>
                <h1>新一代一定更强吗？</h1>
              </div>
            </div>
            <div className="archive">
              <Scores />
              <div>
                <h2>试试换一道题</h2>
                <p>在数学推理中，M6 超过前五代。切到代码生成，看看它的排名如何变化。</p>
                <p>这里只用虚构模型演示比较方式。正式版需要统一测评版本、工具权限和推理预算。</p>
              </div>
            </div>
          </>
        )}
        {page === 4 && (
          <div className="edit">
            {sheet}
            <div>
              <small>SHARE　 /　 X</small>
              <h2>带走一页图鉴</h2>
              <div className="filters">
                <button aria-pressed={experiment} onClick={() => showLab(true)}>
                  迷你 GPT 实验
                </button>
                <button aria-pressed={!experiment} onClick={() => showLab(false)}>
                  历史节点
                </button>
              </div>
              {experiment ? (
                <p>
                  保留最近一次实验的输入、预测和注意力分布。
                  <button onClick={() => open(finds("Transformer"))}>调整实验 →</button>
                </p>
              ) : (
                <select
                  aria-label="分享节点"
                  value={item.name}
                  onChange={(e) => choose(finds(e.target.value))}
                >
                  {events.map((e) => (
                    <option key={e.name}>{e.name}</option>
                  ))}
                </select>
              )}
              <p>4:5 适合信息流，9:16 用于点开大图预览。下载仅保存在本机。</p>
              <button className="ink" onClick={openX}>
                X 点开大图 ↗
              </button>
            </div>
          </div>
        )}
      </div>
    </>
  );
}
