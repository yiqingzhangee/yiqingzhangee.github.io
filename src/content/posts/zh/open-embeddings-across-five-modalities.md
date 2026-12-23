---
title: "开源权重 Embedding 选型：文本、图片、视频、音频与时间序列"
description: "比较五种模态的可下载模型、向量提取方式与公开评测，说明什么时候该换模型、保留局部特征，或给检索加一条独立通道。"
date: 2026-12-23T15:58:13+08:00
lang: zh
translationKey: open-embeddings-across-five-modalities
tags: [Embedding, Representation Learning, Multimodal AI, Retrieval]
---

同一段视频可以有五种有用的检索结果：谈论同一件事的文字、出现同一物体的图片、动作相同的视频、包含相同环境声音的录音，以及具有相似振动轨迹的传感器窗口。它们都能表示成浮点向量，但「相似」指的是五种不同的关系。把五路输出都做成 768 维，也不会让它们自动进入同一个空间。

本文选的是截至 2026 年 12 月可从 Hugging Face 获取权重、可本地生成向量的代表模型。这里的「通用」指冻结模型可以复用到多种任务；不代表覆盖该模态的每个任务。选型同时看模型权重、特征出口、相关评测和运行约束。「开放权重」也不等同于开源许可：下文分别标注免申请、需申请或非商业限制。分数来自公开模型卡或论文，本文未下载全部权重做统一跑分。

## 1. 先确定你要搜索的是哪一种相似

一个 embedding 流程可以拆成四步：预处理输入、编码为 token 或 patch 特征、聚合为向量、按指定度量检索。训练目标决定哪些差异通常会被保留；聚合决定哪些已编码的细节最终能被看到。例如，图像全局向量利于召回同类物体，局部 patch 更适合区分零件位置；音频整段均值可以聚合场景，却可能冲淡短促提示音。

| 要解决的问题 | 第一轮模型 | 必须保留的对照 |
|---|---|---|
| 中文、英文或跨语言文本查找 | 短文本先测 MiniLM；文档检索对照 BGE-M3 与 Qwen3-Embedding-0.6B | BM25；把纯稠密与混合检索分开 |
| 以图找图或用文字搜图 | 以图找图用 DINOv2；文字搜图先测 CLIP，再对照 SigLIP 2 | 把同款、同类和文字语义拆开评估 |
| 按动作找视频，或用文字搜片段 | 先测逐帧编码；研究用 VideoMAE，再按需求对照 V-JEPA 2 或 Qwen3-VL | 相同帧预算的逐帧图像编码 |
| 按声音找音频 | CLAP HTSAT Unfused；语音声学对照 HuBERT 或 wav2vec 2.0 | 固定音频窗口；口述内容另测 ASR 加文本向量 |
| 检索形状或状态相似的数值序列 | MOMENT、Chronos‑2 编码器 | 统计特征、标准化欧氏距离或 DTW |

同模态检索可以给每种输入独立建索引；跨模态检索则需要查询和候选使用同一个模型的配对编码器。也可以各走一条独立通道，再按名次融合。分别归一化只会统一长度，不能校准不同模型的相似度。

**效果接近时优先小模型。** 先在目标任务上定容忍差距，例如把 nDCG@10 的绝对差距上限设为 0.01，再检查关键子集是否退步，以及成对差值的置信区间能否排除超过该上限的退步。区间太宽时先补数据。下表的 M、B 分别指百万、十亿参数，数字取整，优先采用模型卡或 Hugging Face 权重元数据；没有元数据时按模型卡规模或 FP32 权重体积估算。图文、音文模型默认列整套权重，单分支服务的实际开销应另测。

## 2. 文本：先跑稠密检索，再决定是否保留关键词

| 权重 | 向量与许可 | 适合做什么 |
|---|---|---|
| [多语 MiniLM-L12][minilm] · 118M | 384 维；模型卡配置 128 token；Apache-2.0 | 短文本相似度的低成本起点；长文和不对称检索单测 |
| [EmbeddingGemma][gemma] · 303M | 768 维，可用 512/256/128；2048 token；需申请权重并遵守 Gemma 条款 | 短文本和内存预算较紧的设备 |
| [Multilingual E5 Large Instruct][e5] · 560M | 1024 维；512 token；查询加任务指令，对有效 token 均值池化；MIT | 任务明确、内容短的多语检索对照 |
| [BGE-M3][bge] · 约 0.57B | 1024 维稠密向量，另有稀疏权重及 ColBERT 多向量；8192 token；MIT | 比较语义与精确词项检索 |
| [Qwen3-Embedding-0.6B][qwen] · 596M | 1024 维，支持 32–1024 维截短；32K 上下文；Apache-2.0 | 多语言及带任务提示的检索；需要时再测同族 4B/8B |

在 Qwen 模型卡引用的 **2025 年 5 月多语言 MTEB**对照中，Qwen3-Embedding-0.6B 和 BGE-M3 的 Mean(Task) 分别为 64.33 和 59.56，Retrieval 子项为 64.64 和 54.60；双语句对挖掘子项反而是 72.22 和 79.11。Qwen 的 4B/8B 在同表 Retrieval 子项为 69.60/70.88。这个横切面说明模型综合排名、文本对齐和召回排序并非同一个目标；它不是当前实时排名，也不包含 BGE-M3 另建稀疏索引的收益。

公平对照先固定切块与候选库。Qwen 查询端使用模型卡的任务提示；文档端按原约定编码。BGE-M3 第一轮只取 `dense_vecs`，第二轮再融合 `lexical_weights` 或加入多向量检索。举个示例：查询「错误码 E1142 的回滚条件」，语义模型可能找到一篇很相关的通用回滚手册，关键词分支却能找回真正包含 `E1142` 的版本说明。如果查询多是短编号，应分别报告精确词项和语义改写两个子集，否则平均数会掩盖混合检索值不值得做。

下面是按模型卡接口整理的最小 Qwen 示例。正式实验应固定权重 revision 和 `sentence-transformers` 版本，并把查询模板一起保存。

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
queries = model.encode(
    ["怎样撤回刚发布的版本？"], prompt_name="query",
    normalize_embeddings=True,
)
docs = model.encode(
    ["当发布失败时，在部署页选择上一个稳定版本。", "如何新增部署环境。"],
    normalize_embeddings=True,
)
scores = queries @ docs.T
```

## 3. 图片：视觉邻居和文字邻居分开测

| 权重 | 提取方式 | 优先场景与限制 |
|---|---|---|
| [DINOv2 Base][dino] · 87M，Apache-2.0 | 全局用最后层 CLS（768 维）；局部用 patch token | 同款、近邻或冻结特征分类；没有原生文本查询空间 |
| [DINOv3 ViT-B/16][dino3] · 86M，需申请，自定义许可 | 分别保留 CLS 和空间 patch 特征 | 同体量的视觉编码对照；先核对许可 |
| [CLIP ViT-B/32][clip] · 约 151M，OpenAI 项目为 [MIT][clip-license] | 图文投影均为 512 维 | 文搜图的较小基线；中文、局部细节和小字单测 |
| [SigLIP 2 Base Patch16 224][siglip] · 375M，Apache-2.0 | 按处理器预处理，使用配套图像与文本特征出口 | 文搜图、开放词表分类；对 CLIP 未覆盖的需求再测增益 |

DINO 的自监督路线和 SigLIP 2 的图文训练路线暴露出很实用的差别：如果目标是找同一件物品，两个外观相似但序列号不同的产品可能是难负例；如果目标是「有反光条的背包」，两件不同产品可能都是正例。[SigLIP 2 论文][siglip-paper]同时评估图文检索、分类和密集视觉任务，但这些结果不能替代你的实例检索测试。用 Oxford/Paris revisited 之类的实例检索集看 mAP，可以再用 COCO 或 Flickr30k 方向明确的图文 Recall@K 看跨模态；两张成绩表各自回答一个问题。

实务上从默认裁剪和全局向量开始，对带边缘标记、小字或小目标的子集再跑保留长宽比、局部裁剪或多向量。原图近邻建议独立保留 pHash 一类的便宜基线。需要文字内容时也可跑 OCR → 文本索引；它与直接读取画面的模型适用范围不一样。

## 4. 视频：先证明时间信息真的有用

| 权重或方案 | 特征出口 | 怎么比 |
|---|---|---|
| 逐帧 SigLIP 2 或 DINOv2 | 帧向量均值，或每帧单独入库 | 同一组帧下的低成本基线；均值对帧重排不敏感 |
| [VideoMAE Base][videomae] · 94M（含预训练头），CC BY-NC 4.0 | 从编码器取 16 帧时空 token；统一池化 | 研究用途的较小原生视频基线；没有配套文字空间 |
| [V-JEPA 2 ViT-L 64 帧][vj] · 326M，MIT | 用视频处理器及 `get_vision_features` 取时空 token；片段检索可先均值池化 | 适合冻结视频表征；动作分类或同模态检索；没有配套的文字编码出口 |
| [Qwen3-VL-Embedding-2B][qvl] · 约 2.13B，Apache-2.0 | 官方 `Qwen3VLEmbedder.process`；文本、图像和视频可进同一空间；最高 2048 维 | 文字搜片段、图文视频统一候选；先和逐帧图文基线比 |

同一批画面中，「拿出零件」和「放入零件」可以含有非常相似的静态帧。若任务关心动作方向，应加顺序相反或竞争动作的难例。V-JEPA 2 的[论文][vj-paper]提供视频理解和动作评估的证据，但带训练探针的准确率不能当作裸均值向量检索成绩。Qwen3-VL 模型卡的 MMEB‑V2 表中，2B 和 8B 的 Video RET 分别为 53.9 和 58.7，Video MRET 为 53.3 和 56.1；这是同表内可用的体量对照，不能拿来和 V-JEPA 2 的动作分类直接比高低。

短片分类可用 Something-Something V2 的动作标签做冻结线性探针。文字搜视频可在 MSR-VTT 上固定常用测试划分和查询方向，再在实际视频中标注时间段，单独报告片段级 Recall@K 或时间交并比。长视频先切成有时间码的小段并分段入库，查询返回时间定位。保留一个相同帧数但不同时间覆盖的对照：固定帧数并不等于看到同样长的事件。解码、抽帧、前向和检索延迟也应分开计时。视频的声音需求用下一节的独立音频通道来测。

## 5. 音频：声学、词义和音乐是不同任务

| 权重 | 向量与许可 | 优先任务 |
|---|---|---|
| [LAION CLAP HTSAT Unfused][clap-small] · 约 154M | 音频与文字共享 512 维空间；Apache-2.0 | 文字搜声音先试这个版本 |
| [LAION Larger CLAP General][clap] · 约 194M | 同样是 512 维；Apache-2.0 | 对照更大的通用版；只有实测有收益才换 |
| [wav2vec 2.0 Base][w2v] · 约 95M / [HuBERT Base][hubert] · 约 94M | 16 kHz 输入；隐藏时序可按有效位置池化；Apache-2.0 | 语音声学特征和冻结探针；不能替代音文对齐 |
| [MERT-v1-95M][mert] · 约 95M | 使用处理器和逐层时间特征；CC BY-NC 4.0 | 研究用音乐特征，按曲风、音色等任务在验证集选层 |

CLAP 按模型处理器要求准备 48 kHz 音频，分别调用 `get_audio_features` 和 `get_text_features`，先检查所用 Transformers 版本返回的对象，再取投影向量。口述「正在下雨」和实际的雨声可能服务于不同查询；如果系统要查说过什么，先用公开 ASR（例如 [Whisper Small][whisper]）转写，再用第二节的文本模型生成 embedding。反过来，转写没有词义线索的警铃，检索应靠音频向量。音乐也别把听起来相似、同曲不同录制、同流派混成一种标签。

可用 AudioCaps 或 Clotho 做文字搜音频的双向召回，ESC-50 做按原划分的环境声音分类，口述内容则按转写文本的检索相关性评估。对长音频应另测短声事件：把固定长度、带重叠的窗口入库，比较整段均值和窗口最高分。有相同原始录音拆出的片段时，应按原始录音分组划分，避免同来源片段同时落到训练和测试集。

## 6. 序列：预测能力不等于检索能力

这里的序列指规则采样或能合理对齐的**数值时间序列**。优先定义相似是指形状、绝对幅值、相位、趋势，还是对未来的影响。同形状但差十倍的振动，对形态匹配可能是正例，对设备状态诊断却可能是负例。

| 权重 | 提取方式 | 评估重点 |
|---|---|---|
| [MOMENT-1-base][moment] · 113M，MIT | `MOMENTPipeline` 设 `task_name='embedding'`，传有效位置 mask；默认聚合通道和 patch，可从实现中保留未池化特征 | 适合作为固定窗口基线；跨通道平均可能丢掉传感器身份 |
| [Chronos‑2][chronos] · 119M，Apache-2.0 | 官方 `Chronos2Pipeline.embed` 返回逐变量、逐 patch 表征与缩放信息；定义有效历史 patch 聚合，排除注册 token 和被遮挡的输出 patch | 参数量接近 MOMENT；选谁取决于目标任务和多变量建模需求 |
| 非神经基线 | 均值、方差、斜率、自相关等统计；标准化窗口加欧氏或 DTW | 检查尺度不变性、相位错位和可解释成本 |

[Chronos‑2 论文][chronos-paper]的预测基准和 [MOMENT 论文][moment-paper]覆盖的下游任务，适合解释训练先验；从中不能读出某个池化向量的样本近邻质量。在 UCR/UEA 等公共数据上可按官方划分跑最近邻分类或线性探针，再用有相似事件判断的本地样本测检索。按实体与时间分组，防止重叠窗口、同一设备邻近时刻泄漏。对缺采样、量程变更和短序列单列成绩。若数值大小本身重要，按训练集定标的幅值统计可以作为独立特征。

点击、交易、操作日志等离散事件序列不属于上表承诺的适用域。先用事件 n-gram、转移计数、时间间隔和频数建立基线；再和冻结文本编码器对人可读事件序列的表示做对照。序列化是数据接口的一部分，需要检查次序、时间间隔和稀有事件是否被保留。若这些因素决定标签，专门训练处理事件类型和时间差的编码器，往往比直接换更大的文本模型更有针对性。

## 7. 怎样把文章里的候选名单变成实验

1. **登记向量合同。** 记录权重与代码 revision、许可、输入单位、切片和步长、输出层、聚合、归一化、向量维数及索引度量。一旦查询提示或切片策略变化，把它当作新实验。
2. **用同样的数据问题做第一轮。** 每种模态选一个公共任务确认提取链路，再用小规模真实标注定义相关性。固定切分和候选池，先用精确向量搜索；如果直接用 ANN，召回的损失会同时混进模型和索引两个因素。
3. **报告质量与成本。** 检索报告 Recall@10 和 nDCG@10，按任务要求补 mAP 或片段定位指标；冻结线性探针用独立表。成本同时记录解码、模型推理、索引体积和端到端 p95；比较不同维度时让各模型使用明确的同一指标和相同的量化口径。
4. **把重要错误留在表里。** 给中文术语、图像局部标记、相反动作、短音效、时间序列缺值和尺度变化分别设子集。区分输入阶段漏掉证据、模型特征未保留证据，以及索引没有找回证据。小测试集还应给按查询或来源分组的置信区间。

以一百万条 float32 向量为例，1024 维总计约占 4.10 GB，256 维约占 1.02 GB，未包含索引图、元数据和副本。文本侧支持 Matryoshka 截短的模型适合单独测这个质量与存储取舍；对普通输出随意截前 256 维，未必能保留同样多的信息。视频和音频还有另一笔账：切片一旦从一条变成几十条，向量数量可能比维数更决定索引体积。

第一轮选型的产物应是每个任务一张小表：模型版本、特征提取方式、容易错在哪里、改好一次要花多少算力。等这些结果稳定，再决定哪些模态值得共用一个空间，哪些应该保持独立。

## 8. 公开资料

- 文本：[MTEB 基准说明][mteb]、[Qwen3-Embedding 模型卡][qwen]、[BGE-M3 模型卡][bge]、[EmbeddingGemma 技术报告][gemma-paper]。
- 图片：[DINOv2 论文][dino-paper]、[SigLIP 2 论文][siglip-paper]、[DINOv3 权重与许可入口][dino3]。
- 视频：[V-JEPA 2 论文][vj-paper]、[Transformers 的 V-JEPA 2 特征接口][vj-doc]、[Qwen3-VL-Embedding 技术报告][qvl-paper]及[评测表][qvl]。
- 音频：[CLAP 权重与特征示例][clap]、[wav2vec 2.0 论文][w2v-paper]、[MERT 权重与许可][mert]。
- 时间序列：[MOMENT 论文][moment-paper]与[编码实现][moment-code]、[Chronos‑2 论文][chronos-paper]与[提取接口源码][chronos-code]。

[qwen]: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
[bge]: https://huggingface.co/BAAI/bge-m3
[minilm]: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
[e5]: https://huggingface.co/intfloat/multilingual-e5-large-instruct
[gemma]: https://huggingface.co/google/embeddinggemma-300m
[gemma-paper]: https://arxiv.org/abs/2509.20354
[mteb]: https://arxiv.org/abs/2210.07316
[dino]: https://huggingface.co/facebook/dinov2-base
[dino-paper]: https://arxiv.org/abs/2304.07193
[siglip]: https://huggingface.co/google/siglip2-base-patch16-224
[clip]: https://huggingface.co/openai/clip-vit-base-patch32
[clip-license]: https://github.com/openai/CLIP/blob/main/LICENSE
[siglip-paper]: https://arxiv.org/abs/2502.14786
[dino3]: https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m
[vj]: https://huggingface.co/facebook/vjepa2-vitl-fpc64-256
[videomae]: https://huggingface.co/MCG-NJU/videomae-base
[vj-paper]: https://arxiv.org/abs/2506.09985
[vj-doc]: https://huggingface.co/docs/transformers/model_doc/vjepa2
[qvl]: https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B
[qvl-paper]: https://arxiv.org/abs/2601.04720
[clap]: https://huggingface.co/laion/larger_clap_general
[clap-small]: https://huggingface.co/laion/clap-htsat-unfused
[hubert]: https://huggingface.co/facebook/hubert-base-ls960
[w2v]: https://huggingface.co/facebook/wav2vec2-base
[w2v-paper]: https://arxiv.org/abs/2006.11477
[mert]: https://huggingface.co/m-a-p/MERT-v1-95M
[whisper]: https://huggingface.co/openai/whisper-small
[moment]: https://huggingface.co/AutonLab/MOMENT-1-base
[moment-paper]: https://arxiv.org/abs/2402.03885
[moment-code]: https://github.com/moment-timeseries-foundation-model/moment/blob/main/momentfm/models/moment.py
[chronos]: https://huggingface.co/amazon/chronos-2
[chronos-paper]: https://arxiv.org/abs/2510.15821
[chronos-code]: https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos2/pipeline.py
