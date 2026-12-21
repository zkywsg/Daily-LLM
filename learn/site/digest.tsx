import { events, tracks, releases, type Milestone } from "./events";
import { Sprite } from "./landscape";

const stories = [
  {
    date: "2026-12-16",
    title: "投资人为何批评 Dario？",
    story:
      "据 Axios 报道，部分风投人士担心 Anthropic 首席执行官 Dario Amodei 推动的 AI 监管会给初创公司增加成本。",
    context:
      "如果模型上线前要做更多安全测试，小团队能否承担同样的成本？这正是投资人对开源项目和初创公司处境的担忧。",
    source: "Axios",
    url: "https://www.axios.com/2026/12/16/dario-amodei-venture-capitalists",
  },
  {
    date: "2026-02-26",
    title: "军方使用 Claude，边界在哪？",
    story:
      "Anthropic 公布与美国国防部门的谈判立场，要求保留对大规模国内监控和完全自主武器的使用限制。",
    context:
      "Dario 在声明中说，Claude 已用于情报分析和模拟推演。他认为，现有模型的可靠性还不足以让武器在无人监督时自行决定攻击目标。",
    source: "Anthropic 声明",
    url: "https://www.anthropic.com/news/statement-department-of-war",
  },
];

export type Story = (typeof stories)[number];
const issues = [...stories, ...releases].sort((a, b) => b.date!.localeCompare(a.date!));

export function Digest({
  open,
  capture,
  mobile,
}: {
  mobile: boolean;
  capture: (entry: Story | Milestone) => void;
  open: (item: Milestone) => void;
}) {
  return (
    <section className="digest">
      {!mobile && (
        <div className="digestTitle">
          <div>
            <small>DAILY LLM　/　{issues[0].date?.slice(0, 4)}</small>
            <h1>科技大事记</h1>
          </div>
          <Sprite name="JPEG" />
        </div>
      )}
      {issues.map((entry) => {
        const news = "title" in entry;
        const title = news ? entry.title : entry.name;
        return (
          <article key={title} className={news ? "dispatch" : ""}>
            <small>
              <time dateTime={entry.date}>
                {mobile
                  ? entry.date?.replaceAll("-", ".")
                  : entry.date?.slice(5).replace("-", " / ")}
              </time>
              <b>{news ? "行业事件" : "模型发布"}</b>
              {news ? entry.source : entry.vendor}
            </small>
            <h2>{title}</h2>
            <p>{entry.story}</p>
            <div className="digestActions">
              {mobile ? (
                <details>
                  <summary>详情</summary>
                  <div>
                    {news ? (
                      <p>{entry.context}</p>
                    ) : (
                      <>
                        <small>{tracks[entry.track]} · 相关节点</small>
                        <p>
                          {events
                            .slice(0, events.indexOf(entry))
                            .filter((e) => e.track === entry.track)
                            .slice(-2)
                            .map((e) => e.year + " " + e.name)
                            .join(" · ")}
                        </p>
                      </>
                    )}
                    <a href={entry.url} target="_blank" rel="noreferrer">
                      {news ? "阅读全文" : "官方公告"} ↗
                    </a>
                  </div>
                </details>
              ) : (
                <>
                  {news ? (
                    <details>
                      <summary>读背景</summary>
                      <p>{entry.context}</p>
                    </details>
                  ) : (
                    <button onClick={() => open(entry)}>查看技术脉络 →</button>
                  )}
                  <a href={entry.url} target="_blank" rel="noreferrer">
                    {news ? "阅读原文" : "官方公告"} ↗
                  </a>
                </>
              )}
              <button
                className="capture"
                aria-label={"截图分享 · " + title}
                onClick={() => capture(entry)}
              >
                截图
              </button>
            </div>
          </article>
        );
      })}
    </section>
  );
}
