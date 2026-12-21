# 参与 Daily LLM / Contributing

欢迎用中文或英文提交 [Issue](https://github.com/zkywsg/Daily-LLM/issues/new/choose) 或 Pull Request。You can write in Chinese or English.

| 改动 / Change | 位置 / Files |
| --- | --- |
| 技术节点和来源 / Milestones and sources | [events.ts](learn/site/events.ts) |
| 技术关系与对照 / Connections and comparisons | [map.tsx](learn/site/map.tsx) |
| 大事记 / Digest | [digest.tsx](learn/site/digest.tsx) |
| 模型 / Inference | [minigpt.js](learn/3-llm/_shared/minigpt.js) |
| 课程 / Lessons | [学习目录](learn/README.md) |

## 内容核验 / Evidence

- 提供原始论文、项目页或厂商公告，标明日期指论文、发布还是开放使用。Link the original paper, project page or announcement and say what the date represents.
- 区分技术继承与能力对照。Separate architectural relationships from comparisons.
- 标明数据来源和实验条件。Label synthetic data and report the model version, prompt and evaluation settings for measured results.

## 提交前 / Before a pull request

1. 从 master 建分支，限定本次修改范围。Start a focused branch from master.
2. 按 [README](README_EN.md#run-locally) 构建，在桌面和手机宽度检查相关功能。Build locally and verify affected views on desktop and mobile.
3. 修改课程大纲时编辑 `learn/roadmap.json`，再运行 `node learn/build-roadmap.mjs`。Edit the curriculum source and regenerate the outline.
4. 修改横幅时运行 `node learn/build-banner.mjs`，检查生成的 SVG。Regenerate and inspect the banner after editing its script.
5. 说明验证步骤，界面改动附截图。Include test steps and screenshots for UI changes. Leave generated `learn/_site/` and archived lessons out of the change.
