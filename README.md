[![Daily LLM · 交互式人工智能演进图鉴](.github/assets/atlas.svg)](https://zkywsg.github.io/Daily-LLM/)

<div align="center">

**简体中文** · [English](README_EN.md)

[**探索演进地图**](https://zkywsg.github.io/Daily-LLM/#map)　·　[**拆开迷你 GPT**](https://zkywsg.github.io/Daily-LLM/#model)　·　[**阅读科技大事记**](https://zkywsg.github.io/Daily-LLM/#digest)

</div>

# Daily LLM · 人工智能演进图鉴

**Transformer 怎么从处理文字走到识别图像、控制机器人？** 在地图上点一下 2017 年的 Transformer，沿着分支找到 ViT 和 RT-1。再打开图解，看看一个注意力头怎样影响模型的下一个字。

[![操作演示：从时间线选中 Transformer，放大技术分支，旋转迷你 GPT，再关闭一个注意力头](.github/assets/demo.gif)](https://zkywsg.github.io/Daily-LLM/#map)

## 试一次，关掉 H3 会怎样？

打开 [迷你 GPT 实验](https://zkywsg.github.io/Daily-LLM/#model)，保留「熊猫住在」这个开头，选中第 2 层的 **H3**，点击「关闭 H3 的输出」。

| 这次实验 | 最可能的下一个字 | 模型给出的概率 |
| --- | --- | ---: |
| 八个头全部开启 | 高 | 99.9% |
| 关闭第 2 层 H3 | 高 | 92.7% |

预测的字没变，概率却下降了 **7.2 个百分点**。换成「小猫」再试，变化还会这么大吗？

这个两层模型用 NumPy 在规则生成的中文句子上训练，共 27,520 个参数。浏览器直接加载训练好的权重，不需要 API 密钥。数字只描述这次输入下的预测，不能用来衡量其他模型的能力。[查看训练代码](learn/3-llm/tf-04-mini-gpt/code/minigpt.py) · [查看浏览器推理实现](learn/3-llm/_shared/minigpt.js)

## 还有哪些入口？

| 想做什么 | 从这里开始 |
| --- | --- |
| 看一项技术的来龙去脉 | [演进地图](https://zkywsg.github.io/Daily-LLM/#map)覆盖 1948–2026 年的 32 个精选节点。滚轮缩放，拖动平移，点选领域筛选六条路线。 |
| 按时期和领域查资料 | [技术档案](https://zkywsg.github.io/Daily-LLM/#archive)里的数字代表已收录条目数。地图虚线用于能力对照，不表示架构继承。 |
| 读近期发布和行业事件 | [科技大事记](https://zkywsg.github.io/Daily-LLM/#digest)按日期整理，附原文链接。内容人工选编，手机首页默认打开这里。 |
| 分享一次实验 | 在实验里点「截图分享」，或打开[图卡编辑器](https://zkywsg.github.io/Daily-LLM/#share)，导出 4:5 或 9:16 的 PNG。 |

> [测评页](https://zkywsg.github.io/Daily-LLM/#scores)使用虚构的 M1–M6 演示比较方法。真实模型排名尚未接入。

## 从手算到训练

已有 [21 篇中文教程](learn/README.md)，可以按兴趣直接进入。

1. [向量、内积与相似度](learn/0-math/la-01-vectors/) → [手算一次注意力](learn/3-llm/attn-02-hand-calc/)
2. [多头分工与消融](learn/3-llm/attn-05-multihead-deep/) → [从零实现注意力](learn/3-llm/attn-07-from-scratch/)
3. [Transformer 的三种架构](learn/3-llm/tf-03-architectures/) → [从零训练迷你 GPT](learn/3-llm/tf-04-mini-gpt/)

[完整学习大纲](learn/ROADMAP.md)涵盖 6 层、45 个知识块和 191 个规划知识点。已完成的内容和待写项目分别标注在大纲里。

## 本地运行

需要 Node.js 20.19+、npm 和 Python 3。在仓库根目录运行以下命令。

```bash
npm --prefix learn ci
npm --prefix learn run build
npm --prefix learn run preview
```

打开 [localhost:5173](http://127.0.0.1:5173/)。修改 [网站源码](learn/site/) 后重新构建并刷新。推送到 master 的网站改动由 [GitHub Actions](https://github.com/zkywsg/Daily-LLM/actions/workflows/pages.yml) 发布。

[贡献指南](CONTRIBUTING.md) · [项目计划](ROADMAP.md) · [更新记录](CHANGELOG.md) · [MIT 许可](LICENSE)
