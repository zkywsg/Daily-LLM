<div align="center">

[![Daily LLM · 在线交互式 AI 演进图鉴](.github/assets/atlas.svg)](https://zkywsg.github.io/Daily-LLM/)

**简体中文** · [English](README_EN.md)

<br>

[![在线网页 · 点击直接进入 zkywsg.github.io/Daily-LLM](.github/assets/open-webapp-zh.svg)](https://zkywsg.github.io/Daily-LLM/)

**无需安装，浏览器点开即用** · 支持桌面与手机 · 内置 `中 / EN` 切换

[🗺️ 演进地图](https://zkywsg.github.io/Daily-LLM/#map)　·　[🔥 行业大事件](https://zkywsg.github.io/Daily-LLM/#event)　·　[🧪 迷你 GPT 实验](https://zkywsg.github.io/Daily-LLM/#model)　·　[🖼️ X 图卡导出](https://zkywsg.github.io/Daily-LLM/#share)

<br>

[![点击立即打开在线网页：桌面端左演进地图 + 右竖版流双向联动](.github/assets/preview-desktop.png)](https://zkywsg.github.io/Daily-LLM/)

<sub>👆 **点击任意预览图，直接进入在线网页**（桌面端左地图右竖流双向联动 · 1948–2027 共 **357** 条中英双语条目）</sub>

</div>

---

## 一眼看懂这个网页里有什么

<table width="100%">
<tr>
<td width="33%" valign="top" align="center">
<a href="https://zkywsg.github.io/Daily-LLM/#openai-codex-desktop-env-privacy-bug-2027"><img src=".github/assets/preview-mobile.png" alt="手机竖屏直刷" width="100%"></a>
<br><strong>📱 手机竖屏直刷</strong>
<br><sub>极简竖版单列，原地展开指标、引言与关联脉络，零页面跳转。</sub>
<br><a href="https://zkywsg.github.io/Daily-LLM/#event"><strong>直接打开事件流 ↗</strong></a>
</td>
<td width="33%" valign="top" align="center">
<a href="https://zkywsg.github.io/Daily-LLM/#model"><img src=".github/assets/preview-minigpt.png" alt="浏览器本地运行迷你 GPT" width="100%"></a>
<br><strong>🧪 浏览器拆开迷你 GPT</strong>
<br><sub>27,520 参数本地推理、零 API Key，点开 Transformer 就能关掉注意力头。</sub>
<br><a href="https://zkywsg.github.io/Daily-LLM/#model"><strong>直接做实验 ↗</strong></a>
</td>
<td width="33%" valign="top" align="center">
<a href="https://zkywsg.github.io/Daily-LLM/#share"><img src=".github/assets/preview-xcard.png" alt="一键生成双语 X 图卡" width="100%"></a>
<br><strong>🖼️ 一键生成双语 X 图卡</strong>
<br><sub>导出 4:5 / 16:9 / 9:16 PNG，自定义 <code>@handle</code> 与一键复制配文。</sub>
<br><a href="https://zkywsg.github.io/Daily-LLM/#share"><strong>打开图卡编辑器 ↗</strong></a>
</td>
</tr>
</table>

## 试一次，关掉 H3 会怎样？

点击打开 [**迷你 GPT 实验**](https://zkywsg.github.io/Daily-LLM/#model)（自动筛选并展开 `Transformer` 卡片），保留「熊猫住在」这个开头，选中第 2 层的 **H3**，点击「关闭 H3 的输出」。

| 这次实验 | 最可能的下一个字 | 模型给出的概率 |
| --- | --- | ---: |
| 八个头全部开启 | 高 | 99.9% |
| 关闭第 2 层 H3 | 高 | 92.7% |

预测的字没变，概率却下降了 **7.2 个百分点**。换成「小猫」再试，变化还会这么大吗？

这个两层模型用 NumPy 在规则生成的中文句子上训练，共 27,520 个参数。浏览器直接加载权重，不需要 API 密钥。[查看训练代码](learn/3-llm/tf-04-mini-gpt/code/minigpt.py) · [查看浏览器推理实现](learn/3-llm/_shared/minigpt.js)

## 三条主线与 357 条内容覆盖（1948–2027）

| 主线 | 条目 | 直达 | 覆盖重点 |
| --- | ---: | --- | --- |
| **技术变更** | **72 条** | [`#tech`](https://zkywsg.github.io/Daily-LLM/#tech) | 信息论、反向传播、LSTM、Seq2Seq、U-Net、ResNet、Transformer、PPO、LoRA、RoPE、FlashAttention、DPO、ReAct、ControlNet、Flow Matching、MLA、MCP、Muon、RLVR、全双工与空间 3D 生成等。 |
| **模型迭代** | **88 条** | [`#models`](https://zkywsg.github.io/Daily-LLM/#models) | LeNet、AlexNet、BERT、GPT-1~6.3 Astra、AlphaFold 2/3、PaLM、Stable Diffusion、LLaMA 1~4、SAM、LLaVA、Qwen 1~4、Gemma、Claude 2~5.6、Gemini 1~4、DeepSeek V2~V4、o1/o3、FLUX.1、Veo 3、Genie 4 等。 |
| **行业大事件** | **197 条** | [`#event`](https://zkywsg.github.io/Daily-LLM/#event) | **`2022–2026` 全部 60 个月零空月** + `2027-01` 最新动态：巨头结盟、芯片管制、版权诉讼、隐私与安全事故、员工推文、基准饱和与全网名梗（含 **22 条** 原话 `quote`）。 |

- **时间段分布**：`1948–2021` **41 条** · `2022–2025` **207 条**（事件：2022: 16 / 2023: 34 / 2024: 39 / 2025: 31）· `2026–2027` **109 条**（59 条 2026 事件 + 2027 最新披露）
- **演进地图**：[`#map`](https://zkywsg.github.io/Daily-LLM/#map) 共 **93 个节点、94 条演化/对照连线**，滚轮缩放、拖动平移、点击自动联动右侧卡片
- **更多直达**：[`#cnn`](https://zkywsg.github.io/Daily-LLM/#cnn)（3×3 卷积演示）· [`#openai-codex-desktop-env-privacy-bug-2027`](https://zkywsg.github.io/Daily-LLM/#openai-codex-desktop-env-privacy-bug-2027) · [`#gpqa-saturated-arc-agi-2-solved-2026`](https://zkywsg.github.io/Daily-LLM/#gpqa-saturated-arc-agi-2-solved-2026)

## 从手算到训练（21 篇中文教程）

仓库同时收录 [21 篇中文教程](learn/README.md)，按兴趣直接进入：

1. [向量、内积与相似度](learn/0-math/la-01-vectors/) → [手算一次注意力](learn/3-llm/attn-02-hand-calc/)
2. [多头分工与消融](learn/3-llm/attn-05-multihead-deep/) → [从零实现注意力](learn/3-llm/attn-07-from-scratch/)
3. [Transformer 的三种架构](learn/3-llm/tf-03-architectures/) → [从零训练迷你 GPT](learn/3-llm/tf-04-mini-gpt/)

[完整学习大纲](learn/ROADMAP.md)涵盖 6 层、45 个知识块和 191 个规划知识点，已完成与待写项目分别标注。

## 本地运行与数据位置

- **数据正本**：[`learn/data/timeline.json`](learn/data/timeline.json)（357 条）与 [`learn/data/hot-topics.json`](learn/data/hot-topics.json)
- **网站源码**：[`learn/site/`](learn/site/)（`events.ts`、`map.tsx`、`website.tsx`、`post.tsx`）

```bash
npm --prefix learn ci
npm --prefix learn run build
npm --prefix learn run preview
```

打开 [http://127.0.0.1:5173/](http://127.0.0.1:5173/)。推送到 `master` 的 `learn/**` 改动会由 [GitHub Actions](https://github.com/zkywsg/Daily-LLM/actions/workflows/pages.yml) 自动发布到 GitHub Pages。

[贡献指南](CONTRIBUTING.md) · [项目计划](ROADMAP.md) · [更新记录](CHANGELOG.md) · [MIT 许可](LICENSE)
