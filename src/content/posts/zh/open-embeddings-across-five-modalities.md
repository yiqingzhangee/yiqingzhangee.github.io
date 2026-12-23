---
title: "开源权重 Embedding 选型：文本、图片、视频、音频与时间序列"
description: "比较文本、图像、视频、音频和序列的开放权重模型；区分数值时间序列与离散事件序列，给出参数量、提取方式及检索评测建议。"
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
| 查找行为路径或流程相似的事件序列 | 转移计数、冻结 MiniLM；时间是关键时试 FIM-PP 或小型 GRU | 打乱顺序、去掉时间差，并固定观察窗口 |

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

## 6. 数值时间序列：预测能力不等于检索能力

这里的序列指规则采样或能合理对齐的**数值时间序列**。优先定义相似是指形状、绝对幅值、相位、趋势，还是对未来的影响。同形状但差十倍的振动，对形态匹配可能是正例，对设备状态诊断却可能是负例。

| 权重 | 提取方式 | 评估重点 |
|---|---|---|
| [MOMENT-1-base][moment] · 113M，MIT | `MOMENTPipeline` 设 `task_name='embedding'`，传有效位置 mask；默认聚合通道和 patch，可从实现中保留未池化特征 | 适合作为固定窗口基线；跨通道平均可能丢掉传感器身份 |
| [Chronos‑2][chronos] · 119M，Apache-2.0 | 官方 `Chronos2Pipeline.embed` 返回逐变量、逐 patch 表征与缩放信息；定义有效历史 patch 聚合，排除注册 token 和被遮挡的输出 patch | 参数量接近 MOMENT；选谁取决于目标任务和多变量建模需求 |
| 非神经基线 | 均值、方差、斜率、自相关等统计；标准化窗口加欧氏或 DTW | 检查尺度不变性、相位错位和可解释成本 |

[Chronos‑2 论文][chronos-paper]的预测基准和 [MOMENT 论文][moment-paper]覆盖的下游任务，适合解释训练先验；从中不能读出某个池化向量的样本近邻质量。在 UCR/UEA 等公共数据上可按官方划分跑最近邻分类或线性探针，再用有相似事件判断的本地样本测检索。按实体与时间分组，防止重叠窗口、同一设备邻近时刻泄漏。对缺采样、量程变更和短序列单列成绩。若数值大小本身重要，按训练集定标的幅值统计可以作为独立特征。

## 7. 事件序列：分别保留事件类型、顺序和间隔

点击流、订单和流程日志记录的是「什么时候发生了什么」，不一定等间隔。可把一条事件写成 `(事件类型, 距前一事件的时间, 可选属性)`。例如，「浏览 → 加购 → 下单」和「浏览 → 下单 → 加购」的事件计数一样，流程却不同；两条路径即使顺序相同，从加购到下单间隔十秒或三天，也可能需要排在不同的近邻里。把事件 ID 当成连续数值交给时间序列模型，会平白引入 ID 之间的大小关系。

| 路线 | 权重、规模与许可 | 怎样得到向量 |
|---|---|---|
| 计数与转移特征 | 无神经参数 | 拼接事件频率、有向相邻事件对和按事件类型分组的间隔桶；先测余弦相似度 |
| [多语 MiniLM-L12][minilm] | 118M，Apache-2.0，可直接下载 | 把类型及间隔按固定词表序列化成短文本，取 384 维。超过默认 128 token 时按窗口编码，别无声截掉关键事件 |
| [Qwen3-Embedding-0.6B][qwen] / [BGE-M3][bge] | 596M / 约 570M；Apache-2.0 / MIT；均可下载 | 同一份事件文本分别编码，默认均为 1024 维；Qwen 可给自然语言查询加任务指令，BGE-M3 可补稀疏词项 |
| [FIM-PP][fim] | 约 16.1M（Hub 权重元数据），MIT，可直接下载；该权重最多 22 种事件标记 | 原生输出是条件强度，不是现成的会话向量。用同一支持集、事件字典、时间单位和未来时间网格，把各事件类型的预测强度摊平，作为衍生向量 |
| 小型 GRU，或 [RecBole SASRec][sasrec] | 需要训练，参数量随事件词表和隐藏维数变化；RecBole 实现为 MIT | GRU 可把事件和时间桶的嵌入相加，取最后有效状态。SASRec 适合以物品 ID 为主的下一项预测，取最后有效位置向量；标准实现用位置，不直接编码真实时间差 |

FIM-PP 的 16.1M 比 MiniLM 小，但两者编码的东西不同：前者的强度向量表达「接下来多久可能发生哪些事件」，后者更适合跨名称或描述比较语义。强度向量的维数是事件类型数乘以采样时间点数；若用余弦距离，建议同时保留总强度并单测，因为归一化可能把「形状一样、总体更活跃」的两条序列变得近似。训练和评测应固定支持集，且不使用查询截止点之后的信息。模型卡的加载流程需要运行自定义代码，复现时应固定权重 revision 并先查看实现。

已有评测也划出了边界。[FIM-PP 论文][fim-paper]研究跨过程推断条件强度；[FEP 预印本][fep]在 50 个留出的日志数据集上评估下一事件类别和时间，报告 FEP 在所比较的基础模型中领先；其 FIM-PP 对照将超过 22 类的长尾活动并入「其他」。这些是事件预测结果，不能据此对事件序列检索做排名。若数据主要由不透明 ID 构成，建议先测统计特征，再试小型 GRU。例如 512 个事件类型、16 个时间桶、输入和隐藏维均为 64，使用加法融合和单层带偏置的 PyTorch GRU，编码器约 **5.9 万参数**，不含预测头。这是配置估算，不是预训练模型或实测成绩。

检索评测可以从公开流程日志出发，例如 [BPI Challenge 2012][bpi]。以某个时点之前的前缀为查询，按任务定义相关性：是同一条流程分支、相似的处理节奏，还是相同的后续结果？同一案例的不同前缀不得跨训练和测试；按案例和时间切分后，在固定候选池报告 Recall@10、nDCG@10，并分别跑「重排事件但不改频数」「保持顺序但改间隔」的对照。若轻量方法在关键子集和成本上已经达标，就没有必要换更大的模型。

### 调用方案一：只有事件名称，如何接入 Qwen3-Embedding-0.6B

输入是已经按发生顺序排列的 `list[str]`。统一同义事件名后，一行写一个事件名；不加入时间戳、间隔、次数或序号。如果原始列表含重复事件，照原样保留每次出现的位置，不去重，也不另算频次。下面前两条会话只交换了「加购」与「下单」的位置，可用来检查模型对顺序是否敏感。代码依赖 `sentence-transformers` 5.x；按 [Qwen 模型卡][qwen]选择 `transformers` 版本。

```python
from sentence_transformers import SentenceTransformer

def serialize(events):
    return "\n".join(events)

sessions = [
    ["浏览商品", "加购", "下单"],
    ["浏览商品", "下单", "加购"],
    ["浏览商品", "加入收藏", "离开页面"],
]
docs = [serialize(session) for session in sessions]

qwen = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
index = qwen.encode(docs, prompt="", normalize_embeddings=True)

# 线上收到一条新序列：复用索引端的序列化与提示。
incoming = ["加购", "下单"]
similar_query = qwen.encode(
    [serialize(incoming)], prompt="", normalize_embeddings=True,
)
similar = similar_query @ index.T

# 自然语言 → 会话：只给查询加任务指令，复用同一个索引。
task = "Retrieve sessions that match the event names and order described in the query."
query = qwen.encode(
    ["找出先加购再下单的会话"],
    prompt=f"Instruct: {task}\nQuery: ",
    normalize_embeddings=True,
)
search = query @ index.T
```

**接入方式：** 离线按批次编码历史会话，将向量和 `session_id` 一起存入索引，原始事件列表可用于复核。线上搜索相似会话时，按相同格式编码新列表，用点积取前 K 条；向量已归一化，所以点积等于余弦相似度。如果查询已在库内，按 `session_id` 排除自身。固定事件字典、模型版本与窗口策略；先用 1024 维，如果试 `truncate_dim=256`，查询端和索引端一起改。过长会话在事件边界切窗，避免把关键事件截断。

模型可能给顺序相反的会话打出相近分数；若「先加购再下单」是硬条件，用原始列表检查是否存在满足顺序的一对事件。「一分钟内」没有对应的输入信息，无法从只有事件名的列表恢复。

### 调用方案二和三：MiniLM 与 BGE-M3

复用上面的 `docs`。**短会话先跑 118M 的 MiniLM**，达标即可；需要检索更长的事件文本，或靠型号、错误码等精确词项召回时，再对照 Qwen 或 BGE-M3。BGE-M3 的示例另需安装 `FlagEmbedding`。

```python
from FlagEmbedding import BGEM3FlagModel

mini = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
mini_index = mini.encode(docs, normalize_embeddings=True)  # [会话数, 384]
mini_similar = mini_index[0] @ mini_index[1:].T

bge = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False)
bge_index = bge.encode(docs, max_length=512)["dense_vecs"]  # [会话数, 1024]
bge_similar = bge_index[0] @ bge_index[1:].T
```

BGE-M3 稠密基线不加 Qwen 的查询模板。需要精确词项时，再单测 `return_sparse=True` 返回的 `lexical_weights`，并把混合检索和稠密检索分开报告。三种模型比较时，先固定同一事件窗口并检查各自分词后的长度；需要切窗口时，约定按事件完整切分，并固定「最相近窗口」或其他聚合口径。时间单位、事件字典和分段策略改了，就当作一项新实验。

## 8. 怎样把文章里的候选名单变成实验

1. **登记向量合同。** 记录权重与代码 revision、许可、输入单位、切片和步长、输出层、聚合、归一化、向量维数及索引度量。一旦查询提示或切片策略变化，把它当作新实验。
2. **用同样的数据问题做第一轮。** 每种模态选一个公共任务确认提取链路，再用小规模真实标注定义相关性。固定切分和候选池，先用精确向量搜索；如果直接用 ANN，召回的损失会同时混进模型和索引两个因素。
3. **报告质量与成本。** 检索报告 Recall@10 和 nDCG@10，按任务要求补 mAP 或片段定位指标；冻结线性探针用独立表。成本同时记录解码、模型推理、索引体积和端到端 p95；比较不同维度时让各模型使用明确的同一指标和相同的量化口径。
4. **把重要错误留在表里。** 给中文术语、图像局部标记、相反动作、短音效、时间序列缺值和尺度变化分别设子集。区分输入阶段漏掉证据、模型特征未保留证据，以及索引没有找回证据。小测试集还应给按查询或来源分组的置信区间。

以一百万条 float32 向量为例，1024 维总计约占 4.10 GB，256 维约占 1.02 GB，未包含索引图、元数据和副本。文本侧支持 Matryoshka 截短的模型适合单独测这个质量与存储取舍；对普通输出随意截前 256 维，未必能保留同样多的信息。视频和音频还有另一笔账：切片一旦从一条变成几十条，向量数量可能比维数更决定索引体积。

第一轮选型的产物应是每个任务一张小表：模型版本、特征提取方式、容易错在哪里、改好一次要花多少算力。等这些结果稳定，再决定哪些模态值得共用一个空间，哪些应该保持独立。

## 9. 公开资料

- 文本：[MTEB 基准说明][mteb]、[Qwen3-Embedding 模型卡][qwen]、[BGE-M3 模型卡][bge]、[EmbeddingGemma 技术报告][gemma-paper]。
- 图片：[DINOv2 论文][dino-paper]、[SigLIP 2 论文][siglip-paper]、[DINOv3 权重与许可入口][dino3]。
- 视频：[V-JEPA 2 论文][vj-paper]、[Transformers 的 V-JEPA 2 特征接口][vj-doc]、[Qwen3-VL-Embedding 技术报告][qvl-paper]及[评测表][qvl]。
- 音频：[CLAP 权重与特征示例][clap]、[wav2vec 2.0 论文][w2v-paper]、[MERT 权重与许可][mert]。
- 时间序列：[MOMENT 论文][moment-paper]与[编码实现][moment-code]、[Chronos‑2 论文][chronos-paper]与[提取接口源码][chronos-code]。
- 事件序列：[FIM-PP 权重][fim]与[论文][fim-paper]、[FEP 跨日志评测][fep]、[RecBole SASRec][sasrec]、[BPI Challenge 2012 日志][bpi]。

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
[fim]: https://huggingface.co/FIM4Science/fim-pp
[fim-paper]: https://openreview.net/forum?id=h9HwUAODFP
[fep]: https://arxiv.org/abs/2610.17503
[sasrec]: https://recbole.io/docs/recbole/recbole.model.sequential_recommender.sasrec.html
[bpi]: https://doi.org/10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f
