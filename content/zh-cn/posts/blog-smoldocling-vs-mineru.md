---
title: "Docling、SmolDocling 与 MinerU 3.x：文档解析架构、速度与生产选型"
date: 2026-07-22
draft: false
tags: ["Docling", "SmolDocling", "MinerU", "OCR", "文档解析"]
categories: ["技术分析"]
summary: "从架构层级、单页延迟、批量吞吐到生产部署，对比 Docling、SmolDocling 与 MinerU 3.x 在文档解析中的定位与适用场景。"
translationKey: "blog-smoldocling-vs-mineru"
ShowToc: true
TocOpen: true
---

# Docling、SmolDocling 与 MinerU 3.x：文档解析架构、速度与生产选型

> 本文基于截至 2026 年 7 月的公开架构信息与实际部署经验，重点讨论单页延迟、批量吞吐、CPU/GPU 适配和生产选型。

在文档智能领域，Docling、SmolDocling 和 MinerU 经常被放在一起讨论，但它们并不处于同一个抽象层级。

- **Docling** 是模块化文档转换工具链，既可以走传统 PDF/OCR/版面/表格流水线，也可以接入 VLM。
- **SmolDocling** 是面向文档理解的轻量生成式 VLM，可作为 Docling 的 VLM Pipeline 后端之一。
- **MinerU** 是完整的文档解析系统，提供 pipeline、VLM 以及组合式处理路线。

因此，本文不是简单比较三个“模型”，而是比较三种不同的数据路径：专用模型流水线、整页生成式 VLM，以及支持多后端调度的解析系统。

SmolDocling 只有约 256M 参数，强调小模型和低显存；MinerU 的 VLM 路线可能使用更大的模型。直觉上，256M 模型似乎应该显著更快，但真实文档解析并没有这么简单。

决定速度的，不只是参数量，还包括视觉编码方式、输出 token 数、是否使用原生 PDF 文本、能否批处理，以及使用 Transformers、ONNX 还是 vLLM 等推理后端。

## 先认识三个对象

### Docling：模块化文档转换工具链

Docling 是一个面向 PDF、Office 文档和图片等输入的开源文档转换工具链。它提供统一的 `DocumentConverter` 入口，并把解析过程拆成可替换的 backend、pipeline 和 model。

标准 PDF Pipeline 通常可以组合以下能力：

- 从数字原生 PDF 读取文字层、坐标和页面对象；
- 运行版面分析，识别标题、正文、图片和列表等区域；
- 对扫描件或缺失文字层的区域执行 OCR；
- 使用 TableFormer 等专用模型恢复表格结构；
- 整理阅读顺序并构建统一的 `DoclingDocument`；
- 导出 Markdown、JSON、HTML 或 DocTags 等格式。

Docling 的核心优势不是“某一个模型最准”，而是提供统一的数据结构和可组合的解析流水线。它更像一个可嵌入 Python 应用、RAG ingestion 或批处理任务的 SDK。

### SmolDocling：Docling 生态中的整页 VLM 路线

SmolDocling 是面向文档转换的轻量视觉语言模型。当前讨论的 256M 版本采用 Idefics3 条件生成架构，把整页图片转换为 DocTags，再由 Docling 还原成 `DoclingDocument` 和 Markdown。

它不只是做 OCR，还会生成段落、表格、公式、阅读顺序和位置等结构标记。优点是模型体积小、任务接口统一，并且可以处理没有可靠文字层的视觉文档；缺点是整页结构必须通过自回归 token 串行生成，输出越长，延迟越高。

需要特别注意：SmolDocling 不是 Docling 的同义词。标准 Docling Pipeline 可以完全不运行 SmolDocling；只有选择 VLM Pipeline 或显式配置该模型时，才会进入生成式路径。

### MinerU：面向完整解析任务的多后端系统

MinerU 3.x 是一套文档解析系统，而不是单一 VLM。根据版本和部署方式，它可以提供或组合以下路线：

- **Pipeline**：组合 PDF 文本提取、版面检测、OCR、表格识别和公式识别等专用模块。
- **VLM**：通过视觉语言模型理解页面布局和内容。
- **组合式路线**：根据页面和区域类型，结合原生 PDF 信息、专用模型或 VLM。

MinerU 更偏向一套可直接用于 PDF 解析和服务化部署的系统，通常还会提供 Markdown、内容列表或 JSON 等中间结果。它的优势在于完整流程、多后端和工程化能力，而不是仅靠一个模型完成所有任务。

因此，“Docling、SmolDocling 和 MinerU 哪个更快”必须先明确比较对象和执行后端。

如果比较纯 VLM，可以近似理解为：

```text
SmolDocling-256M
vs.
MinerU VLM 约 1.2B
```

如果比较完整 PDF 解析系统，则应该把标准 Docling Pipeline 与 MinerU pipeline/组合式路线放在一起比较。它们都能绕过大量自回归生成，结论会和纯 VLM 对比完全不同。

## 三种核心处理架构

### Docling 标准 Pipeline：优先提取，再调用专用模型

Docling 标准 PDF 路线可以简化为：

```text
PDF backend / 原生文字层
→ 版面分析
→ 按需 OCR
→ 表格结构识别
→ 阅读顺序整理
→ DoclingDocument
```

它不会默认让语言模型重新生成整页文本。对于带可靠文字层的数字原生 PDF，大量字符可以直接提取；只有扫描区域、表格或特殊结构才需要额外模型计算。

这种架构的特点是：

- 数字 PDF 通常更快，也更容易保持原文；
- OCR、版面和表格模型可以分别优化；
- 输出结构统一，便于下游继续处理；
- 流水线步骤较多，扫描件质量会受到 OCR 和区域检测误差影响；
- 跨区域语义理解能力通常不如整页 VLM 直接。

### SmolDocling：整页一次理解、一次生成

SmolDocling 的处理过程可以简化为：

```text
整页图片
→ 视觉编码
→ 语言模型
→ 自回归生成整页 DocTags
```

DocTags 不只包含 OCR 文字，还可能包含段落、表格、公式、阅读顺序和位置坐标，例如：

```text
<paragraph>
<loc_123><loc_456><loc_789><loc_900>
<table>
<row_1_col_1>
```

这种方式的接口简单，通常只需要一次视觉编码和一次生成调用。对于输出较短的普通页面、单请求和低并发场景，小模型可能获得较低的 VLM 推理延迟。

但它也有明显瓶颈：整页结果必须通过一条自回归序列输出。如果一个复杂页面需要生成 3000 个 token，模型就必须串行执行大约 3000 次解码。

### MinerU Pipeline / VLM：按后端组织计算

MinerU 的具体执行路径取决于所选后端。Pipeline 路线组合原生文本、布局、OCR、表格和公式等模块；VLM 路线则可通过整页理解或区域化识别完成转换。部分 VLM 方案可以概括为粗到细处理：

```text
阶段一：低分辨率整页布局分析
阶段二：裁剪文字、表格、公式等区域并分别识别
```

这类路线不必把整张高分辨率页面统一转换成一条超长输出，而是先理解页面结构，再处理重要区域。

这种方式的优势是：

- 对密集小字和复杂表格更友好；
- 避免在空白区域浪费高分辨率视觉计算；
- 不同内容区域可以批处理；
- 高并发时更容易提高 GPU 利用率。

代价则是：

- 至少包含两个推理阶段；
- 一页可能触发多次模型调用；
- 存在裁剪、排序和结果合并开销；
- 单页低并发时，多阶段调度可能增加延迟。

## 三者的直接比较

标准 Docling 与 MinerU 都是完整工具链；SmolDocling 则是一条可接入 Docling 的 VLM 路线。放在同一张表中，可以更清楚地看到它们的数据路径差异。

| 维度 | Docling 标准 Pipeline | SmolDocling VLM Pipeline | MinerU Pipeline / VLM / 组合式路线 |
|---|---|---|---|
| 产品定位 | 可嵌入应用的文档转换工具链 | Docling 生态中的轻量整页生成模型 | 面向完整解析与服务化的系统 |
| 主要数据路径 | 原生 PDF + 专用模型流水线 | 页面图片 → DocTags 自回归生成 | 按后端使用原生文本、专用模型或 VLM |
| 原生 PDF 文字层 | 优先利用 | 页面渲染后重新识别 | Pipeline/组合式路线可利用 |
| OCR | 可选 OCR 引擎 | 由视觉生成过程隐式完成 | 专用 OCR 或 VLM |
| 表格 | TableFormer 等专用模型 | 生成表格 DocTags | 表格模型或 VLM，取决于后端 |
| 统一结构 | `DoclingDocument` | DocTags 转为 `DoclingDocument` | Markdown 与 JSON/内容列表等结果 |
| CPU 特性 | 数字原生 PDF 通常有优势 | 长序列生成较慢 | Pipeline 路线通常比纯 VLM 合适 |
| GPU 特性 | 部分模型可加速 | GPU 能显著降低生成延迟 | VLM 和批处理后端更能利用 GPU |
| 工程集成 | Python SDK、RAG 和应用内嵌 | 适合自建推理端点或本地 VLM | 更偏完整 CLI、应用或解析服务 |

### 数字原生 PDF

标准 Docling 和 MinerU Pipeline 都可以直接利用 PDF 文字层，避免让 VLM 重新“看图抄写”全文。这类页面的主要差异通常来自版面模型、表格模块、阅读顺序规则和最终数据结构，而不是大语言模型参数量。

如果下游需要稳定的 Python 对象、元素层级和多格式导出，`DoclingDocument` 是 Docling 的明显优势。如果更关注一套开箱即用的解析服务、多后端选择和批量处理，MinerU 的系统化能力更有吸引力。

### 扫描件和图片文档

扫描件没有可直接使用的文字层。Docling 标准 Pipeline 需要依赖 OCR、版面分析和表格模型；MinerU Pipeline 也会面临类似过程。此时，两者的结果更依赖 OCR 引擎、图片分辨率、语言配置和区域检测质量。

SmolDocling 或 MinerU VLM 可以减少手工拼接模块的复杂度，并利用整页视觉上下文理解阅读顺序，但会引入自回归延迟、输出截断和生成错误风险。

### 表格、公式和复杂视觉页面

Docling 倾向于用 TableFormer 等专用模型处理表格，再统一进入 `DoclingDocument`；MinerU 可以按后端使用表格、公式专用模型或 VLM。专用模型通常更可控，VLM 则更擅长利用页面上下文，但二者都不能省略业务侧校验。

对于甘特图、路线图、流程图和高度视觉化的仪表盘，两套系统都不应简单当作普通表格处理。更稳妥的做法是先分类，再路由到图表理解、视觉问答或定制后处理流程。

## 本项目中的 Docling 与 SmolDocling 实测

本项目还对同一份 3 页 PDF 做过多条解析链路测试。以下数据不是 Docling 与 MinerU 的官方基准，也不能直接推导 MinerU 的速度，但可以说明“标准 Pipeline”和“整页 VLM”之间的实际差异。

| 解析链路 | 耗时 | Markdown 字符数 | 观察 |
|---|---:|---:|---|
| 标准 Docling | 12.84 秒 | 4,330 | 速度最快，优先保留原生正文，但视觉区域覆盖较少 |
| Docling + RapidOCR | 21.37 秒 | 7,641 | OCR 增加内容覆盖，同时带来额外时间和噪声 |
| SmolDocling 本地 CPU | 448.06 秒 | 7,646 | 内容覆盖增加，但 CPU 自回归生成非常慢 |
| SmolDocling SageMaker GPU | Endpoint 96.89 秒；端到端约 98 秒 | 7,921 | 比本地 CPU 快约 4.62 倍，但复杂页长输出仍占主要时间 |

详细测试边界和逐页结果记录在 [PDF 解析方案对比报告](pdf-parsing-comparison-report.md)。这组数据至少说明三点：

1. 256M 参数并不等于 CPU 上的低延迟，长序列解码仍可能主导总耗时；
2. 标准 Docling 能利用原生 PDF 数据时，不需要为每个字符支付生成式解码成本；
3. 输出字符更多不自动代表结构更准确，正文、表格、阅读顺序和视觉图表应分别评估。

## 参数量为什么不能直接代表速度？

MinerU VLM 的参数量大约是 SmolDocling 的 4.7 倍，但端到端时间并不一定也是 4.7 倍。

SmolDocling 的耗时可以近似表示为：

```text
视觉编码时间
+ Prompt Prefill 时间
+ 整页输出 token 数 × 单 token 解码时间
```

MinerU VLM 的耗时更接近：

```text
低分辨率布局分析
+ 所有裁剪区域的视觉编码
+ 所有区域的生成时间
+ 结果合并时间
```

SmolDocling 每次前向计算更便宜，但可能需要生成一条很长的整页序列。MinerU 每次前向计算更贵，却可以把页面拆成多个较短任务，并通过批处理和并发提高吞吐。

因此，速度取决于下面几个变量：

1. 页面最终生成了多少 token；
2. 输入图片产生了多少视觉 token；
3. 是否存在 PDF 原生文本；
4. 区域能否并行或批处理；
5. 推理后端是否支持连续批处理；
6. 当前关注的是单页延迟还是 pages/min。

## 单页低并发：SmolDocling 更容易胜出

对于以下页面：

- 普通 A4 文档；
- 单栏正文；
- 表格和公式较少；
- 输出不超过 1000～2000 tokens；
- 并发为 1；

SmolDocling 通常更可能获得较低的单页延迟。

原因很直接：

- 模型只有约 256M 参数；
- 冷启动和权重加载更快；
- 只需要一次整页处理；
- 不需要多阶段裁剪和调度；
- 显存和内存压力更小。

这使它适合交互式文档预览、单页 OCR、低成本 GPU 端点和边缘设备等场景。

## 复杂页面：MinerU 的架构可能更有优势

当页面包含以下内容时，情况会发生变化：

- 高分辨率扫描件；
- 多栏密集小字；
- 大型复杂表格；
- 公式和代码混排；
- 大量布局坐标和结构标签。

SmolDocling 可能需要生成非常长的 DocTags。如果 `max_new_tokens` 设置为 4096，模型可能真的执行几千次串行解码。

MinerU 的粗到细方式可以先定位区域，再对局部图片进行识别。虽然它使用更大的模型并增加了调度步骤，但能够减少无效视觉计算，并把长序列拆成多个较短任务。

因此在复杂页面上，更现实的判断是：

```text
SmolDocling 不一定比 MinerU VLM 快很多，
MinerU 甚至可能在吞吐或完整性上更有优势。
```

## CPU 场景：标准 Pipeline 与 VLM 是两种结论

### 数字原生 PDF

如果 PDF 自带文字层，Docling 标准 Pipeline 和 MinerU Pipeline 都可以直接读取或利用：

- 字符；
- 字体；
- 坐标；
- 页面对象；
- 阅读顺序线索。

这意味着它不需要使用 VLM 重新生成全文。

在这种场景中，标准 Docling 或 MinerU Pipeline 通常都会比 CPU 上运行 SmolDocling 更快，尤其是几十页或几百页的批量 PDF。

两者的选择不应只看速度：Docling 更强调统一的 `DoclingDocument`、Python 集成和可组合 Pipeline；MinerU 更强调完整解析系统、多后端与服务化工作流。

### 扫描件和图片

扫描 PDF 没有文字层。Docling 和 MinerU 的 Pipeline 路线都需要调用 OCR、布局、表格或公式模型，直接提取原生文字的优势会缩小。

但这些专用模型通常更容易使用 ONNX Runtime、INT8 和区域批处理，也不需要生成数千个结构化 token。因此纯 CPU 场景下，pipeline 仍可能比通用 VLM 的 Transformers `generate()` 更有效率。

### 纯 VLM 对比

如果限定为相同 CPU Runtime 下的纯 VLM：

```text
SmolDocling 更可能比 MinerU 1.2B VLM 快。
```

但两种 VLM 都不是理想的 CPU 低延迟方案。SmolDocling 虽然参数较少，仍然需要执行视觉编码和长序列自回归生成。如果文档可以被标准 Docling 或 MinerU Pipeline 正确解析，应优先避免让所有页面进入 VLM。

## GPU 单页延迟与批量吞吐

### 单页、并发为 1

普通页面更可能是 SmolDocling 占优，因为模型更小、处理链路更短。

但对于密集复杂页面，SmolDocling 的长序列解码可能逐渐抵消参数量优势。

### 高并发批处理

如果比较的是：

```text
SmolDocling
+ Transformers
+ batch=1
+ 逐页 model.generate()
```

和：

```text
MinerU
+ vLLM
+ 异步调度
+ 动态批处理
+ 区域批处理
```

MinerU 很可能获得更高的 pages/min。

但这并不是单纯的架构胜负，而是模型架构、推理引擎和批处理策略共同产生的结果。

在当前 SageMaker SmolDocling handler 中，`instances` 是逐个循环处理的，并没有组成真正的模型 batch。因此一次请求传入多张图片时，总延迟基本仍然是逐页累加。

## AWS 部署中的实际选择

### Serverless Inference

Serverless 适合：

- 请求量低；
- 可以接受冷启动；
- 希望按调用付费；
- CPU 延迟不是核心指标。

但 Serverless 不提供 GPU。SmolDocling 在 4 vCPU、FP32 和长输出条件下仍可能很慢。

### GPU 实时端点

如果关注单页延迟，SmolDocling 更适合部署到 GPU 实时端点，例如 G5 或所在 Region 支持的 G6 实例。

GPU 路径可以使用 FP16 或 BF16，并显著加速矩阵计算和长序列解码。但实时端点会持续计费，需要在延迟、并发和成本之间权衡。

### 批量 PDF 服务

如果业务是大量 PDF 离线解析，应优先考虑：

- 数字原生 PDF 优先使用标准 Docling 或 MinerU Pipeline；
- 需要统一 Python 数据模型和 RAG 集成时，优先评估 Docling；
- 需要多后端解析服务和大规模任务调度时，优先评估 MinerU；
- 扫描件使用 OCR Pipeline，必要时再进入 VLM；
- 复杂视觉页面按需路由到 SmolDocling 或 MinerU VLM；
- GPU 服务使用 vLLM 或其他动态批处理后端。

这通常比让所有页面统一进入一个 VLM 更经济。

## 场景化选型建议

| 场景 | 建议优先评估 |
|---|---|
| 单页普通图片、GPU、并发 1 | SmolDocling |
| 输出低于 1024～2048 tokens | SmolDocling |
| 冷启动与低显存部署 | SmolDocling |
| 端侧或低成本部署 | SmolDocling |
| 相同 CPU Runtime 下的纯 VLM | SmolDocling |
| 数字原生 PDF、Python/RAG ingestion | Docling 标准 Pipeline |
| 扫描件、OCR 和结构化表格 | Docling + OCR/TableFormer，或 MinerU Pipeline |
| 需要统一文档对象和多格式导出 | Docling |
| 大量混合类型 PDF 与服务化解析 | MinerU Pipeline/组合式路线 |
| 高分辨率密集小字 | MinerU VLM 可能更稳定 |
| 多栏、复杂布局和大型表格 | MinerU VLM 可能更有优势 |
| GPU 高并发和动态批处理 | MinerU + vLLM 工程方案 |
| 甘特图、路线图和仪表盘 | 专项分类与定制路由，不依赖单一方案 |

## 如何做一场公平测试？

不要直接拿 SmolDocling 的 Transformers 单请求延迟，与 MinerU 的 vLLM 吞吐数据比较；也不要把标准 Docling 的整份 PDF 处理时间，和只计算模型 `generate()` 的时间放在同一列。

更合理的方法是在同一硬件上准备至少四类页面：

1. 普通正文；
2. 多栏文档；
3. 表格和公式；
4. 扫描件和低质量图片。

每类准备 20～50 页，并记录：

```text
冷启动时间
预热后的 p50 / p95 延迟
实际生成 token 数
首 token 时间
每秒生成 token 数
GPU 利用率
峰值显存
并发 1 / 4 / 8 的 pages/min
输出截断率
解析完整率
表格和阅读顺序准确率
```

还需要确保：

- VLM 路线使用相同或明确记录的图片分辨率；
- `max_new_tokens` 足够，不以截断换速度；
- 所有模型都完成预热；
- 分开记录 PDF 渲染、OCR、模型推理和 Markdown 导出时间；
- 数字 PDF 与扫描 PDF 分组统计；
- 分别比较单页延迟和批量吞吐；
- 将模型差异与推理引擎差异分开记录。

## 最终结论

Docling、SmolDocling 和 MinerU 解决的是相邻但不同的问题，不能只用模型参数量排出一个绝对名次。

从数字原生 PDF、Python 集成和结构化数据消费看，标准 Docling Pipeline 很有竞争力。它能优先使用原生文字层，通过专用模型补足版面、OCR 和表格能力，并将结果统一为 `DoclingDocument`。

从纯模型规模和单页低并发看，SmolDocling 更可能具有 VLM 推理优势。它的约 256M 参数和较低内存占用适合普通视觉页面、交互式解析和低成本 GPU 部署，但长 DocTags 自回归生成仍可能让复杂页面变慢。

从复杂文档的计算组织看，MinerU 的多后端和区域化处理思路更灵活。在使用相应 VLM 路线时，它可以先分析布局，再识别局部内容，因此对高分辨率小字、复杂表格和多栏页面可能更友好；实际结果仍取决于版本、后端、硬件和参数配置。

从批量 PDF 的生产吞吐、多后端调度和解析服务建设看，MinerU 更有系统级吸引力。Pipeline 路线可以利用 PDF 原生信息，VLM 路线可处理复杂视觉页面，工程层则可以根据任务类型选择后端。

所以真正需要回答的问题不是：

```text
Docling、256M SmolDocling 和 MinerU 哪个更快？
```

而是：

```text
页面需要生成多少 token？
PDF 是否有原生文字层？
下游需要 DoclingDocument，还是 Markdown/JSON 服务结果？
复杂区域能否裁剪和批处理？
业务关注单页延迟还是批量吞吐？
推理后端是否支持动态批处理？
```

如果业务以本地 Python、RAG ingestion 和可编程文档结构为中心，可以先从标准 Docling 开始；如果页面主要是图片或扫描视觉内容，并且 GPU 资源有限，可以评估 SmolDocling；如果目标是建设覆盖多类 PDF 的完整解析服务，则应重点评估 MinerU 的多后端能力。

在文档解析系统中，参数量只是速度的一部分。是否利用原生 PDF、输出长度、任务拆分、统一数据结构和推理引擎，往往比模型大小更能决定最终性能与工程成本。
