<div align="center">

[![Daily LLM · Live Interactive AI Web Atlas](.github/assets/atlas.svg)](https://zkywsg.github.io/Daily-LLM/)

[简体中文](README.md) · **English**

<br>

[![Live Web App · Click to open zkywsg.github.io/Daily-LLM](.github/assets/open-webapp-en.svg)](https://zkywsg.github.io/Daily-LLM/)

**Nothing to install—just click and explore in your browser** · Desktop & Mobile · Built-in **`中 / EN`** toggle

[🗺️ Evolution Map](https://zkywsg.github.io/Daily-LLM/#map) · [🔥 Industry Events](https://zkywsg.github.io/Daily-LLM/#event) · [🐙 GitHub Projects](https://zkywsg.github.io/Daily-LLM/#oss) · [🧪 Mini-GPT Lab](https://zkywsg.github.io/Daily-LLM/#model) · [🖼️ X Card Studio](https://zkywsg.github.io/Daily-LLM/#share)

<br>

[![Click to open the live web app: desktop evolution map synced with vertical timeline stream](.github/assets/preview-desktop.png)](https://zkywsg.github.io/Daily-LLM/)

<sub>👆 **Click any screenshot to open the live web app** (desktop full-canvas map + click-to-expand reading drawer · **436** bilingual entries, 1943–2027)</sub>

</div>

---

## Inside the Web App

<table width="100%">
<tr>
<td width="33%" valign="top" align="center">
<a href="https://zkywsg.github.io/Daily-LLM/#openai-codex-desktop-env-privacy-bug-2027"><img src=".github/assets/preview-mobile.png" alt="Mobile vertical timeline" width="100%"></a>
<br><strong>📱 Mobile Vertical Feed</strong>
<br><sub>Clean single-column stream. Metrics, quotes & linked threads expand in place—zero page jumps.</sub>
<br><a href="https://zkywsg.github.io/Daily-LLM/#event"><strong>Open event feed ↗</strong></a>
</td>
<td width="33%" valign="top" align="center">
<a href="https://zkywsg.github.io/Daily-LLM/#model"><img src=".github/assets/preview-minigpt.png" alt="In-browser Mini-GPT experiment" width="100%"></a>
<br><strong>🧪 In-Browser Mini GPT</strong>
<br><sub>27,520 params running locally with no API key. Open Transformer to ablate any attention head.</sub>
<br><a href="https://zkywsg.github.io/Daily-LLM/#model"><strong>Launch the lab ↗</strong></a>
</td>
<td width="33%" valign="top" align="center">
<a href="https://zkywsg.github.io/Daily-LLM/#share"><img src=".github/assets/preview-xcard.png" alt="Bilingual X card exporter" width="100%"></a>
<br><strong>🖼️ WeChat / X Card Studio</strong>
<br><sub>Defaults to <strong>16:9 WeChat landscape</strong> & <strong>2.35:1 cover</strong>, plus 4:5 / 9:16, custom <code>@handle</code>, and one-click WeChat copy.</sub>
<br><a href="https://zkywsg.github.io/Daily-LLM/#share"><strong>Open card studio ↗</strong></a>
</td>
</tr>
</table>

> The website includes a built-in **`中 / EN`** switcher in the top bar. The deep-dive course lessons under `learn/` are written in Simplified Chinese.

## What changes when you silence H3?

Click into the [**Mini-GPT lab**](https://zkywsg.github.io/Daily-LLM/#model) (it filters straight to and expands `Transformer`). Keep **熊猫住在** (“Pandas live in…”), pick **第 2 层** (layer 2) → **H3**, and click **关闭 H3 的输出** to zero out that head.

| Run | Most likely next character | Probability |
| --- | --- | ---: |
| All eight heads enabled | 高 (high) | 99.9% |
| Layer 2, head 3 disabled | 高 (high) | 92.7% |

The top prediction stays the same, yet its probability drops **7.2 percentage points**. Try **小猫** (“kitten”) next—does H3 matter as much?

This 2-layer GPT (27,520 parameters) was trained in NumPy on rule-generated Chinese sentences and runs locally in your browser. [Training code](learn/3-llm/tf-04-mini-gpt/code/minigpt.py) · [Browser inference](learn/3-llm/_shared/minigpt.js)

## Three Tracks & 436 Entries (1943–2027)

| Track | Count | Link | Focus |
| --- | ---: | --- | --- |
| **Tech** | **101** | [`#tech`](https://zkywsg.github.io/Daily-LLM/#tech) | McCulloch-Pitts neuron, info theory, Hopfield, backprop, Neocognitron, LSTM, Neural LM, DBN, CUDA, ReLU, Dropout, Transformer, PPO, AdamW, Sparse MoE, FLAN, LoRA, RoPE, FlashAttention, DPO, MLA, MCP, Muon, RLVR, full-duplex audio, Looped Transformers, Gated DeltaNet, RII & arithmetic tensor geometry. |
| **Models** | **107** | [`#models`](https://zkywsg.github.io/Daily-LLM/#models) | LeNet-1/5, DanNet, AlexNet, VGGNet/GoogLeNet, Faster R-CNN/YOLO, WaveNet, GNMT, ELMo, StyleGAN, BERT, MuZero, Switch Transformer, Swin, DALL-E 1, GPT-1 to GPT-6.3 Astra, AlphaFold 2/3, LLaMA 1–4, Qwen 1–4, Claude 2–5.6, Gemini 1–4, DeepSeek V2–V4, o1/o3, FLUX.1, Veo 3, Genie 4 & Grok 5 Beta. |
| **Events** | **228** | [`#event`](https://zkywsg.github.io/Daily-LLM/#event) | Turing Test, Dartmouth Workshop, two AI winters, Deep Blue, ImageNet, DNNresearch auction, FAIR/Google Brain/DeepMind/OpenAI/Anthropic foundings, AlphaGo Move 37, Turing Award, PyTorch vs TensorFlow, plus **60/60 months across `2022–2026`** and breaking **`2027-01`** (xQc × Grok 5 700K stream, NY RAISE Act, Meta token budgets, API sunsets; **25** quotes). |

- **By period**: `1943–2011` **29** · `2012–2016` **35** · `2017–2021` **48** · `2022–2027` **324** (60/60 months covered across 2022–2026 + Jan 2027 breaking stories)
- **Evolution map**: [`#map`](https://zkywsg.github.io/Daily-LLM/#map) covers **108 nodes and 112 edges** in a full-canvas hero view with zoom, pan, track filtering, and a fluid click-to-expand reading drawer
- **Standalone GitHub projects tab (separate from timeline)**: [`#oss`](https://zkywsg.github.io/Daily-LLM/#oss) curates **30** breakout AI repos (OpenClaw, REA, OpenCode, Orca, T3 Code, Matt Pocock Skills, Caveman, llama.cpp, Ollama, vLLM, SGLang, Unsloth, ComfyUI, Dify, n8n, nanochat, and more) across 5 categories
- **Deep links**: [`#cnn`](https://zkywsg.github.io/Daily-LLM/#cnn) (3×3 convolution demo) · [`#openai-codex-desktop-env-privacy-bug-2027`](https://zkywsg.github.io/Daily-LLM/#openai-codex-desktop-env-privacy-bug-2027) · [`#gpqa-saturated-arc-agi-2-solved-2026`](https://zkywsg.github.io/Daily-LLM/#gpqa-saturated-arc-agi-2-solved-2026)

## From pencil and paper to a trained model (21 Chinese lessons)

1. [Vectors and similarity](learn/0-math/la-01-vectors/) → [Calculate attention by hand](learn/3-llm/attn-02-hand-calc/)
2. [Head ablation](learn/3-llm/attn-05-multihead-deep/) → [Implement attention](learn/3-llm/attn-07-from-scratch/)
3. [Three Transformer architectures](learn/3-llm/tf-03-architectures/) → [Train a tiny GPT](learn/3-llm/tf-04-mini-gpt/)

See [all 21 lessons](learn/README.md) and the [full curriculum](learn/ROADMAP.md) (191 topics across 45 groups and six layers).

## Run Locally & Data Layout

- **Data**: [`learn/data/timeline.json`](learn/data/timeline.json) (436 entries), [`learn/data/github-projects.json`](learn/data/github-projects.json) (30 standalone GitHub repos), and [`learn/data/hot-topics.json`](learn/data/hot-topics.json)
- **Source**: [`learn/site/`](learn/site/) (`events.ts`, `map.tsx`, `website.tsx`, `post.tsx`)

```bash
npm --prefix learn ci
npm --prefix learn run build
npm --prefix learn run preview
```

Open [http://127.0.0.1:5173/](http://127.0.0.1:5173/). Changes pushed to `master` under `learn/**` deploy automatically via [GitHub Actions](https://github.com/zkywsg/Daily-LLM/actions/workflows/pages.yml).

[Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
