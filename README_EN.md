[![Daily LLM · An interactive atlas of AI](.github/assets/atlas.svg)](https://zkywsg.github.io/Daily-LLM/)

<div align="center">

[简体中文](README.md) · **English**

[**Explore the timeline**](https://zkywsg.github.io/Daily-LLM/#map) · [**Open the tiny GPT**](https://zkywsg.github.io/Daily-LLM/#model) · [**Read the digest**](https://zkywsg.github.io/Daily-LLM/#digest)

</div>

# Daily LLM · An interactive atlas of AI

**How did a model built for language find its way into vision and robotics?** Select Transformer in 2017 and follow the branches to ViT and RT-1. Then open the model diagram to see what happens when you switch off one attention head.

[![Selecting Transformer, zooming in, rotating the model and turning off one attention head](.github/assets/demo.gif)](https://zkywsg.github.io/Daily-LLM/#map)

The site and lessons are in Simplified Chinese. The links and button labels below will get you through the experiment.

## What changes when you silence H3?

Open the [browser experiment](https://zkywsg.github.io/Daily-LLM/#model). Keep the prompt **熊猫住在** (“Pandas live in…”). Select **第 2 层** (layer 2), then **H3**. Click **关闭 H3 的输出** to zero out that head’s contribution.

| Run | Most likely next character | Probability |
| --- | --- | ---: |
| All eight heads enabled | 高 (high) | 99.9% |
| Layer 2, head 3 disabled | 高 (high) | 92.7% |

The top prediction stays the same, but its probability drops by **7.2 percentage points**. Try **小猫** (“kitten”). Does the same head have as much influence?

This two-layer GPT has 27,520 parameters. It was trained in NumPy on Chinese sentences generated from simple rules. Inference runs locally in your browser without an API key. The results describe this model and prompt only. [Training code](learn/3-llm/tf-04-mini-gpt/code/minigpt.py) · [Browser inference](learn/3-llm/_shared/minigpt.js)

## Explore the collection

| Destination | What to try |
| --- | --- |
| [Timeline](https://zkywsg.github.io/Daily-LLM/#map) | Explore 32 selected milestones from 1948 to 2026 across six tracks. Scroll to zoom, drag to pan and select a track to isolate it. |
| [Archive](https://zkywsg.github.io/Daily-LLM/#archive) | Filter events by period and field. Counts reflect this collection. Dashed connections on the map indicate comparisons. |
| [Digest](https://zkywsg.github.io/Daily-LLM/#digest) | Browse handpicked announcements and industry news with links to the original sources. This is the default view on phones. |
| [Share cards](https://zkywsg.github.io/Daily-LLM/#share) | Export a milestone or experiment as a 4:5 or 9:16 PNG. Inside an experiment, use **截图分享** to capture the result. |

> The [benchmark demo](https://zkywsg.github.io/Daily-LLM/#scores) uses fictional models M1–M6 to illustrate comparisons. It does not rank real models.

## From pencil and paper to a trained model

Start with any of the [21 Chinese lessons](learn/README.md). Here is one path through the collection.

1. [Vectors and similarity](learn/0-math/la-01-vectors/) → [Calculate attention by hand](learn/3-llm/attn-02-hand-calc/)
2. [Head ablation](learn/3-llm/attn-05-multihead-deep/) → [Implement attention](learn/3-llm/attn-07-from-scratch/)
3. [Three Transformer architectures](learn/3-llm/tf-03-architectures/) → [Train a tiny GPT](learn/3-llm/tf-04-mini-gpt/)

The [curriculum](learn/ROADMAP.md) tracks completed and planned work across 191 topics in 45 groups and six layers.

## Run locally

Use Node.js 20.19+, npm and Python 3. From the repository root, run

```bash
npm --prefix learn ci
npm --prefix learn run build
npm --prefix learn run preview
```

Open [localhost:5173](http://127.0.0.1:5173/). Rebuild and refresh after editing the [site source](learn/site/). [GitHub Actions](https://github.com/zkywsg/Daily-LLM/actions/workflows/pages.yml) publishes site changes pushed to master.

[Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
