---
layout: ../../layouts/DesignIndexLayout.astro
title: 升维与降维设计索引
---

范围 / Scope: foundational work and public papers or implementations through 2026, centered on language models and including direct precedents from vision, retrieval and generation. 编辑取样按机制覆盖、代表性与原始出处筛选；编号是索引，不是影响力排名。每行记录一个可指认的操作，方案可能复用同一机制或论文。

`d` = 通道宽度 / channel width; `L` = 位置数 / sequence length; `r` = rank or rank budget; `H` = head count; `N` = latent slots; `V` = vocabulary size. 箭头按所在支路解释。`↓` can mean fewer stored or queried entries, without shortening the residual stream. Same-shape quantization and attention masks that only alter connectivity are outside the count.

## 01–10 · 通道与骨干 / Channels and backbone

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 01 | [Transformer FFN](https://arxiv.org/abs/1706.03762) | `512 → 2048 → 512`：ReLU 隔开两个投影 / ReLU between the projections. |
| 02 | [SwiGLU](https://arxiv.org/abs/2002.05202) | `d → m → d`：SiLU 门与值逐通道相乘 / Multiply the SiLU gate by its paired value. |
| 03 | [DynaBERT](https://arxiv.org/abs/2004.04037) | 用可变 FFN 宽度、头数和深度导出不同预算的子网 / Extract subnetworks with different FFN widths, head counts, and depths. |
| 04 | [ResNet bottleneck](https://arxiv.org/abs/1512.03385) | 宽 → 窄 → 宽：在窄通道上做 3×3 卷积 / Run the 3×3 convolution at the narrow width. |
| 05 | [MobileNetV2](https://arxiv.org/abs/1801.04381) | 窄 → 宽 → 窄：先扩通道，再深度卷积，最后线性投影 / Expand before depthwise convolution and project back linearly. |
| 06 | [ConvNeXt](https://arxiv.org/abs/2201.03545) | `d → 4d → d`：深度卷积之后做通道混合 / Channel MLP follows the depthwise convolution. |
| 07 | [MobileBERT](https://arxiv.org/abs/2004.02984) | 块间表示 → 窄的块内接口 → 块间宽度 / Narrow internal interface with an output projection. |
| 08 | [ALBERT](https://arxiv.org/abs/1909.11942) | `V → e → d`：拆开词表嵌入和骨干宽度 / Factor token embeddings through a smaller width. |
| 09 | [Squeeze-and-Excitation](https://arxiv.org/abs/1709.01507) | 空间池化后 `d → d/r → d`，只生成通道权重 / Pool spatially and learn a bottlenecked channel gate. |
| 10 | [Mamba](https://arxiv.org/abs/2312.00752) | `d → ed → d`：在扩展通道内做选择性状态空间计算并门控 / Expanded channels host the selective scan and gate. |

## 11–20 · 适配与训练 / Adaptation and training

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 11 | [LoRA](https://arxiv.org/abs/2106.09685) | `d_in → r → d_out`：仅限制并联权重更新的秩 / Low rank applies to the additive weight update. |
| 12 | [Houlsby adapters](https://arxiv.org/abs/1902.00751) | `d → r → d`：瓶颈中有非线性，模块自带跳连 / Nonlinear bottleneck with a skip connection. |
| 13 | [Compacter](https://arxiv.org/abs/2106.04647) | `d → r → d`：适配器投影由结构化 Kronecker 项参数化 / Structure the adapter projections with Kronecker products. |
| 14 | [AdaLoRA](https://arxiv.org/abs/2303.10512) | 全局秩预算按重要性在不同矩阵间重分配 / Redistribute a global rank budget using importance scores. |
| 15 | [DoRA](https://arxiv.org/abs/2402.09353) | 对方向分量学习低秩更新，幅值另行学习 / Adapt direction with low rank and learn magnitude separately. |
| 16 | [VeRA](https://arxiv.org/abs/2310.11454) | 冻结并跨层共享随机低秩因子，训练缩放向量 / Share frozen random factors and train scaling vectors. |
| 17 | [LoRA-FA](https://arxiv.org/abs/2308.03303) | 固定下投影，训练上投影；为更新保留窄激活 / Freeze the down projection and retain narrow activations for the update. |
| 18 | [ReLoRA](https://arxiv.org/abs/2307.05695) | 多次合并并重启低秩增量；累计更新可超过单步秩 / Merge and restart factors so accumulated updates can exceed one round’s rank. |
| 19 | [GaLore](https://arxiv.org/abs/2403.03507) | 梯度 → 低秩坐标 → 权重空间；优化器状态在投影空间 / Project gradients, keep optimizer state there, then map updates back. |
| 20 | [PowerSGD](https://arxiv.org/abs/1905.13727) | 分布式训练中传低秩梯度因子，接收端重构 / Communicate low-rank gradient factors and reconstruct on receipt. |

## 21–30 · 权重分解与结构裁剪 / Weight factorization and structural pruning

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 21 | [ASVD](https://arxiv.org/abs/2312.05821) | `d_in → r → d_out`：校准激活的尺度后近似基础权重 / Account for activation scales when factorizing the base weight. |
| 22 | [SVD-LLM](https://arxiv.org/abs/2403.07378) | 截断前对白化坐标做 SVD，之后更新补偿 / Whitening before truncation, followed by weight compensation. |
| 23 | [SVD-LLM V2](https://arxiv.org/abs/2503.12340) | 各矩阵用不同截断比例，按压缩损失分配预算 / Allocate nonuniform truncation ratios by compression loss. |
| 24 | [AIR](https://arxiv.org/abs/2606.19993) | 用激活与影响度估计分配分解秩 / Choose factorization ranks using activations and influence. |
| 25 | [Optimal Brain Decomposition](https://arxiv.org/abs/2604.00821) | 从全局任务损失的角度选低秩近似 / Use a global task-loss perspective for low-rank approximation. |
| 26 | [SliceGPT](https://arxiv.org/abs/2401.15024) | 旋转表示基底后删除行列，缩小稠密宽度 / Rotate the basis and remove rows and columns. |
| 27 | [LLM-Pruner](https://arxiv.org/abs/2305.11627) | 联动移除相依结构组，再适配剩余网络 / Remove dependent structural groups and adapt the remainder. |
| 28 | [Sheared LLaMA](https://arxiv.org/abs/2310.06694) | 按目标形状裁剪宽度、头和层，并继续训练 / Prune into a target shape, then continue training. |
| 29 | [ShortGPT](https://arxiv.org/abs/2403.03853) | 层数下降：按 Block Influence 删除整层 / Remove entire blocks using Block Influence. |
| 30 | [LayerDrop](https://arxiv.org/abs/1909.11556) | 训练中按层丢弃，推理可取更浅子网 / Train with block dropout and extract a shallower network. |

## 31–40 · 注意力的坐标与中间表示 / Attention coordinates and intermediate representations

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 31 | [Multi-head attention](https://arxiv.org/abs/1706.03762) | `d → d_h` 每头投影，拼接后写回 / Project per head, concatenate, and project back. |
| 32 | [Multi-Query Attention](https://arxiv.org/abs/1911.02150) | `H_kv → 1`：多 query 头共享同一 K/V / Many query heads share one KV head. |
| 33 | [Grouped-Query Attention](https://arxiv.org/abs/2305.13245) | `1 < H_kv < H_q`：在组内共享 K/V / Share keys and values within query groups. |
| 34 | [DeepSeek-V2 MLA](https://arxiv.org/abs/2405.04434) | K/V 联合潜变量压缩，另留位置键分量 / Cache a joint KV latent and a separate positional key component. |
| 35 | [Linformer](https://arxiv.org/abs/2006.04768) | 沿序列轴把 K/V 从 `L` 投影到 `k` / Project keys and values to a shorter sequence axis. |
| 36 | [Performer](https://arxiv.org/abs/2009.14794) | Q/K → 随机特征；以特征统计替代显式 `L × L` 矩阵 / Map queries and keys to random features and aggregate feature statistics. |
| 37 | [Nyströmformer](https://arxiv.org/abs/2102.03902) | `L → m` 地标：用少量地标近似注意力矩阵 / Approximate attention through landmark tokens. |
| 38 | [Talking-Heads Attention](https://arxiv.org/abs/2003.02436) | softmax 两侧沿头维投影，头数可不同 / Mix, and optionally resize, the head axis on both sides of softmax. |
| 39 | [Attention head pruning](https://arxiv.org/abs/1905.09418) | `H ↓`：直接移除部分注意力头 / Remove selected attention heads. |
| 40 | [Tensor Product Attention](https://arxiv.org/abs/2501.06425) | 用上下文相关的低秩张量因子表示 Q/K/V / Represent Q/K/V with contextual low-rank tensor factors. |

## 41–50 · 缓存与查询候选 / Cache and per-query candidates

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 41 | [StreamingLLM](https://arxiv.org/abs/2309.17453) | 无界历史 → 初始 sink 加近期窗口 / Keep initial sinks and a recent window. |
| 42 | [H₂O](https://arxiv.org/abs/2306.14048) | `L → k`：缓存保留高累计注意力项和近期项 / Retain heavy hitters and recent entries. |
| 43 | [SnapKV](https://arxiv.org/abs/2404.14469) | 按 prompt 末端观察窗口选择历史 KV / Use a prompt-end observation window to select historical KV. |
| 44 | [PyramidKV](https://arxiv.org/abs/2406.02069) | 不同层用不同缓存长度预算 / Allocate different cache lengths across layers. |
| 45 | [Quest](https://arxiv.org/abs/2406.10774) | 每个 query 依据页面统计选少量 KV 页，完整缓存另存 / Read a query-dependent subset of pages from a retained cache. |
| 46 | [Palu](https://arxiv.org/abs/2407.21118) | 每个 token 缓存低秩中间量，读取时恢复所需表示 / Cache low-rank intermediates and reconstruct for attention. |
| 47 | [Native Sparse Attention](https://arxiv.org/abs/2502.11089) | 块压缩、块选择和局部窗口并用 / Combine block compression, block selection, and a local window. |
| 48 | [DeepSeek-V3.2 DSA](https://arxiv.org/abs/2512.02556) | 索引器 `L → k` 选每个查询的读集合 / An indexer selects a smaller read set per query. |
| 49 | [DeepSeek-V4 CSA/HCA](https://arxiv.org/abs/2606.19348) | KV 沿序列合并；CSA 再筛选，HCA 读更强压缩的历史 / Merge KV along sequence; CSA further selects, HCA reads a more compressed history. |
| 50 | [MiniMax Sparse Attention 2](https://arxiv.org/abs/2612.07395) | 共享 KV、扩展 query 头与头宽；索引分支按窗口缩小候选 / Share KV, expand query heads and head width, and narrow candidates with window indexing. |

## 51–60 · 潜变量与任务读出 / Latents and task readouts

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 51 | [Perceiver IO](https://arxiv.org/abs/2107.14795) | `L → N → O`：交叉注意力读入潜变量，再按查询读出 / Cross-attend into latents and decode with output queries. |
| 52 | [Perceiver AR](https://arxiv.org/abs/2202.07765) | 长输入 → 较短末端查询序列；用因果掩码 / Carry a shorter suffix of queries with causal access to the longer input. |
| 53 | [Flamingo](https://arxiv.org/abs/2204.14198) | 可变视觉序列 → 64 个视觉潜 token / Resample variable-length visual features to 64 tokens. |
| 54 | [BLIP-2 Q-Former](https://arxiv.org/abs/2301.12597) | 图像 patch → 32 个学习查询的输出 / Distill image patches into 32 learned-query outputs. |
| 55 | [Set Transformer ISAB](https://arxiv.org/abs/1810.00825) | 集合 `L → N → L`：诱导点先汇总，再写回输入位置 / Inducing points summarize the set, then feed information back to its elements. |
| 56 | [Slot Attention](https://arxiv.org/abs/2006.15055) | 输入位置 → 少数竞争式对象槽 / Aggregate input features into competing object slots. |
| 57 | [DETR](https://arxiv.org/abs/2005.12872) | 图像网格 → 固定数量的对象查询和预测槽 / Decode image features into a fixed set of object-query slots. |
| 58 | [TokenLearner](https://arxiv.org/abs/2106.11297) | 空间网格 → 少数自适应池化 token / Learn a small set of adaptively pooled spatial tokens. |
| 59 | [Funnel-Transformer](https://arxiv.org/abs/2006.03236) | 逐级缩短序列；token 级任务可上采样并接早期表示 / Pool progressively; upsample and use an early representation for token-level tasks. |
| 60 | [MEGABYTE](https://arxiv.org/abs/2305.07185) | 字节 → patch 级全局序列 → patch 内字节输出 / Model patches globally and predict bytes locally within each patch. |

## 61–70 · 空间网格与视觉 token / Spatial grids and visual tokens

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 61 | [Vision Transformer](https://arxiv.org/abs/2010.11929) | 像素网格 → patch 序列；每块另作通道投影 / Patchify the pixel grid, then project each flattened patch. |
| 62 | [Swin Transformer](https://arxiv.org/abs/2103.14030) | patch merging：`L → L/4`，拼接后 `4d → 2d` / Concatenate neighboring patches and project the wider vector. |
| 63 | [Qwen2-VL](https://arxiv.org/abs/2409.12191) | 视觉侧把相邻 2×2 token 合成一个再送入语言模型 / Merge a neighboring 2×2 group before the LLM. |
| 64 | [LLaVA-OneVision](https://arxiv.org/abs/2408.03326) | 视频帧视觉网格降采样，限制每帧 token 数 / Downsample the visual grid to limit video tokens per frame. |
| 65 | [MobileVLM](https://arxiv.org/abs/2312.16886) | 轻量投影器用步幅卷积减少空间位置 / Use strided convolution in the projector to reduce spatial positions. |
| 66 | [ToMe](https://arxiv.org/abs/2210.09461) | `L ↓`：匹配并合并相似视觉 token / Match and merge similar tokens. |
| 67 | [LLaVA-PruMerge](https://arxiv.org/abs/2403.15388) | 选显著视觉 token，再把其余特征合并进去 / Select salient visual tokens and merge other features into them. |
| 68 | [FastV](https://arxiv.org/abs/2403.06764) | 语言模型较浅层之后裁去部分视觉 token / Drop some visual tokens after early LLM layers. |
| 69 | [VisionZip](https://arxiv.org/abs/2412.04467) | 视觉端保留显著 token，并从剩余部分提取上下文 token / Keep dominant tokens and derive contextual tokens from the remainder. |
| 70 | [KiToke](https://arxiv.org/abs/2604.03414) | 按分布选择更短的视频视觉 token 序列 / Use distribution-aware compression to shorten video token sequences. |

## 71–80 · 上下文、记忆与分词 / Context, memory, and tokenization

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 71 | [BPE for NMT](https://arxiv.org/abs/1508.07909) | 从字符起合并常见相邻单元，以较大词表换较短序列 / Merge adjacent units, trading a larger vocabulary for fewer positions. |
| 72 | [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) | 字节 → 按熵动态分 patch → 字节；全局计算在 patch 上 / Allocate patch boundaries by entropy and run the global model on patches. |
| 73 | [CANINE](https://arxiv.org/abs/2103.06874) | 字符 → 降采样序列 → 字符级读出 / Downsample characters for encoding and upsample for character outputs. |
| 74 | [Compressive Transformer](https://arxiv.org/abs/1911.05507) | 老记忆按时间降采样；近期保留高分辨率 / Compress older memories along time while keeping recent ones detailed. |
| 75 | [AutoCompressors](https://arxiv.org/abs/2305.14788) | 文本段 → 少量 summary vectors 作软上下文 / Turn segments into summary vectors used as soft context. |
| 76 | [Gist tokens](https://arxiv.org/abs/2304.08467) | 长指令 → 少量可复用的 gist token / Replace a long instruction with a reusable gist representation. |
| 77 | [In-context Autoencoder](https://arxiv.org/abs/2307.06945) | 文本 → 记忆槽 → 解码重构或延续 / Compress text to memory slots for reconstruction or continuation. |
| 78 | [LLMLingua](https://arxiv.org/abs/2310.05736) | `L ↓`：按预算剪掉离散 prompt 中的 token / Prune discrete prompt tokens under a budget. |
| 79 | [Gist Sparse Attention](https://arxiv.org/abs/2604.20920v1) | 块 → gist → 选择性访问原始块 / Route through gists and revisit selected raw chunks. |
| 80 | [Recurrent Memory Transformer](https://arxiv.org/abs/2207.06881) | 长历史 → 分段传递的固定数量记忆 token / Carry a fixed set of memory tokens between segments. |

## 81–90 · 增加工作槽与输出位置 / More work slots and output positions

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 81 | [Pause Training](https://arxiv.org/abs/2310.02226) | `L → L+p`：插入暂停 token，为预测留额外计算位置 / Insert pause tokens to give predictions extra compute positions. |
| 82 | [Filler Tokens](https://arxiv.org/abs/2404.15758) | 答案前加无语义占位 token 作为计算槽 / Use content-free positions as computation slots ahead of an answer. |
| 83 | [Quiet-STaR](https://arxiv.org/abs/2403.09629) | token 位置分叉出多个 rationale 序列再混合预测 / Generate rationale branches at positions and mix predictions. |
| 84 | [Coconut](https://arxiv.org/abs/2412.06769) | 生成若干连续思考位置，复用隐藏态作为下一输入 / Reuse hidden states as inputs for extra latent thought steps. |
| 85 | [Prompt Tuning](https://arxiv.org/abs/2104.08691) | `L → L+p`：输入侧拼接学习到的软提示 / Prepend trainable soft prompt embeddings. |
| 86 | [Prefix-Tuning](https://arxiv.org/abs/2101.00190) | 增加供各层注意力读取的连续前缀槽 / Add continuous prefix slots to the attention context. |
| 87 | [Vision Transformer Registers](https://arxiv.org/abs/2309.16588) | 内部增设 register token，输出时可丢弃 / Add scratch positions to the backbone, omit them from its outputs. |
| 88 | [Non-autoregressive Transformer](https://arxiv.org/abs/1711.02281) | 依预测 fertility 重复源 token，构造目标长度序列 / Use predicted fertility to repeat source tokens to target length. |
| 89 | [U-Net](https://arxiv.org/abs/1505.04597) | 网格先缩后放，高分辨率特征经跳连补回 / Shrink and expand the grid while carrying fine features through skips. |
| 90 | [Masked Autoencoders](https://arxiv.org/abs/2111.06377) | 编码器只看可见 patch；解码器插回被遮挡的位置 / Encode visible patches and restore mask positions in the decoder. |

## 91–100 · 嵌入、生成接口与轴重排 / Embeddings, generation interfaces, and axis rearrangements

| # | 原始出处 / Primary source | 形状与机制 / Shape and mechanism |
| --- | --- | --- |
| 91 | [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) | 同时训练多个维度的前缀，可按预算截断 / Train useful nested embedding prefixes. |
| 92 | [2D Matryoshka Sentence Embeddings](https://arxiv.org/abs/2402.14776) | 可同时减少编码深度和输出维度 / Use fewer encoder layers and fewer embedding dimensions. |
| 93 | [AdANNS](https://arxiv.org/abs/2305.19435) | 短向量初筛，长向量精查；长向量需另可访问 / Use short vectors for coarse search and wider vectors for refinement. |
| 94 | [ColBERT](https://arxiv.org/abs/2004.12832) | 每 token 投影成较窄向量，保留多向量匹配 / Narrow each token vector while retaining late interaction. |
| 95 | [SPLADE](https://arxiv.org/abs/2107.05720) | 隐藏特征 → 词表空间 → 池化为稀疏检索向量 / Expand into vocabulary coordinates and pool into a sparse retrieval vector. |
| 96 | [Adaptive Input Representations](https://arxiv.org/abs/1809.10853) | 罕见词用更窄的嵌入再投到公共宽度 / Embed rare words more narrowly, then project to a shared width. |
| 97 | [Adaptive Softmax](https://arxiv.org/abs/1609.04309) | 低频词簇走窄通道，并只计算所需簇的词表输出 / Use reduced widths for rare clusters and evaluate selected tails. |
| 98 | [GPT-2 language model head](https://github.com/openai/gpt-2/blob/master/src/model.py) | `d → V`：与词嵌入共享权重，输出每个词的 logit / Reuse token embeddings to score every vocabulary entry. |
| 99 | [Sub-pixel convolution](https://arxiv.org/abs/1609.05158) | `H×W×(r²d) → rH×rW×d`：重排通道到空间 / Rearrange channels into spatial positions without dropping entries. |
| 100 | [Latent Diffusion](https://arxiv.org/abs/2112.10752) | 像素网格 → 小潜网格上扩散 → 解码到像素网格 / Run diffusion on a smaller latent grid and decode to pixels. |
