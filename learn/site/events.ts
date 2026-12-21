export const tracks = ["机器学习", "语言模型", "视觉模型", "物理 AI", "图像编码", "多模态"];
export const colors = tracks.map((_, i) => `var(--track${i})`);
export type Milestone = {
  year: number;
  name: string;
  track: number;
  story: string;
  url?: string;
  date?: string;
  vendor?: string;
};
const rows: [number, string, number, string, string?][] = [
  [1948, "信息论", 4, "香农用熵描述信息量，为分析压缩极限提供了数学工具。"],
  [1958, "感知机", 0, "从样本中调整权重，学习一个线性分类边界。"],
  [1986, "反向传播", 0, "把输出误差逐层传回，让隐藏层的权重也能从样本中学习。"],
  [
    1992,
    "JPEG",
    4,
    "把图像分块并变换到频域，通过量化在文件大小和画质之间取舍。",
    "https://jpeg.org/jpeg/",
  ],
  [1997, "LSTM", 1, "用门控机制选择要记住和忘记的信息，缓解长序列训练的困难。"],
  [2012, "AlexNet", 2, "用 GPU 训练深层卷积网络，让从数据中学习视觉特征成为可行路线。"],
  [2013, "Word2Vec", 1, "从上下文学习词向量，让词义之间的关系可以用距离来比较。"],
  [2014, "Adam", 0, "结合梯度的一阶和二阶矩，为各个参数调整更新步长。"],
  [2014, "GAN", 2, "生成器和判别器相互竞争，让网络从样本中学会生成图像。"],
  [2015, "ResNet", 2, "让网络学习输入与目标的差值，降低训练更深模型的难度。"],
  [2016, "AlphaGo", 0, "将策略网络、价值网络与树搜索结合，用学习来缩小搜索范围。"],
  [2017, "Transformer", 1, "自注意力让序列中的词直接交换信息，训练时可以并行计算多个位置。"],
  [2018, "BERT", 1, "通过预测被遮住的词，同时利用左右两侧的上下文。"],
  [2019, "GPT-2", 1, "扩大语言模型规模，探索用同一个生成目标完成多种文本任务。"],
  [2020, "GPT-3", 1, "在提示中给出示例，让模型无需更新权重就能尝试新任务。"],
  [2020, "Scaling Laws", 0, "用经验曲线描述模型规模、数据量和计算量与损失之间的关系。"],
  [
    2020,
    "ViT",
    2,
    "将图像切成小块，把每块映射为向量，再交给 Transformer 编码器处理。",
    "https://arxiv.org/abs/2010.11929",
  ],
  [
    2021,
    "CLIP",
    5,
    "将图片和文本映射到同一空间，让自然语言可以充当分类标签。",
    "https://arxiv.org/abs/2103.00020",
  ],
  [2021, "LoRA", 0, "冻结原始权重，只训练低秩矩阵，减少适配新任务所需的参数。"],
  [2022, "ChatGPT", 1, "通过指令微调和人类反馈，让语言模型更适合多轮对话。"],
  [
    2022,
    "RT-1",
    3,
    "把视觉观察和任务指令映射成机器人动作，在多种真实任务中共享一个策略。",
    "https://arxiv.org/abs/2212.06817",
  ],
  [2023, "GPT-4", 1, "将图像和文字纳入同一个输入，让模型能围绕图片回答问题。"],
  [
    2023,
    "RT-2",
    3,
    "把机器人动作编码为词元，让视觉语言模型把网络知识迁移到机器人控制。",
    "https://robotics-transformer2.github.io/",
  ],
  [
    2024,
    "GPT-4o",
    5,
    "在同一模型中处理文字、图像和音频，让语音对话也能结合画面。",
    "https://openai.com/index/hello-gpt-4o/",
  ],
  [2024, "MoE", 0, "稀疏路由为每个词元选择部分专家。这里标记的是应用阶段，并非首次提出。"],
  [2024, "o1", 1, "把更多计算放到回答之前，探索用推理时间换取复杂任务的表现。"],
  [
    2024,
    "π₀",
    3,
    "结合视觉语言模型和流匹配，生成连续动作来控制不同机器人。",
    "https://arxiv.org/abs/2410.24164",
  ],
  [2025, "DeepSeek R1", 1, "用强化学习训练多步推理能力，并通过蒸馏把部分能力迁移到小模型。"],
  [
    2025,
    "JPEG AI",
    4,
    "用端到端学习进行图像压缩，同时考虑人眼观看和机器分析。",
    "https://jpeg.org/jpegai/",
  ],
];
export const events: Milestone[] = rows.map(([year, name, track, story, url]) => ({
  year,
  name,
  track,
  story,
  url,
}));

// Official announcements selected for the prototype, oldest first.
export const releases: Milestone[] = [
  {
    year: 2026,
    date: "2026-11-09",
    vendor: "Anthropic",
    name: "Claude Fable 5.2",
    track: 1,
    story: "与 Mythos 5.2 同期公布，面向编程与复杂技术任务。",
    url: "https://www.anthropic.com/claude-fable-and-mythos-5-2",
  },
  {
    year: 2026,
    date: "2026-12-11",
    vendor: "OpenAI",
    name: "GPT-6.3 Astra",
    track: 1,
    story: "在 OpenAI API 发布，面向编程、分析和研究等复杂任务。",
    url: "https://help.openai.com/en/articles/9624314-model-release-notes",
  },
  {
    year: 2026,
    date: "2026-12-16",
    vendor: "Google",
    name: "Gemini Live Duplex 1",
    track: 5,
    story: "与 Gemini Live 1 同期公布。全双工模型可以一边说话，一边听取声音、观察画面。",
    url: "https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/",
  },
];
events.push(...releases);
