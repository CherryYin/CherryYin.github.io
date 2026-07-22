---
title: "Docling, SmolDocling, and MinerU 3.x: Architecture, Performance, and Production Trade-offs in Document Parsing"
date: 2026-07-22
draft: false
tags: ["Docling", "SmolDocling", "MinerU", "OCR", "Document Parsing"]
categories: ["Technical Analysis"]
summary: "A practical comparison of Docling, SmolDocling, and MinerU 3.x across architecture, single-page latency, throughput, CPU/GPU fit, and production deployment trade-offs."
translationKey: "blog-smoldocling-vs-mineru"
ShowToc: true
TocOpen: true
---

# Docling, SmolDocling, and MinerU 3.x: Architecture, Performance, and Production Trade-offs in Document Parsing

> This article is based on public architectural information and real deployment experience available up to July 2026, with a focus on single-page latency, batch throughput, CPU/GPU fit, and production choices.

In document intelligence, Docling, SmolDocling, and MinerU are often discussed together, but they do not live at the same abstraction layer.

- **Docling** is a modular document conversion toolkit that can use traditional PDF/OCR/layout/table pipelines or plug into VLM-based processing.
- **SmolDocling** is a lightweight generative VLM for document understanding, and can serve as one backend for Docling's VLM pipeline.
- **MinerU** is a full document parsing system that provides pipeline-based, VLM-based, and hybrid processing routes.

So this is not really a comparison of three “models.” It is a comparison of three different data paths: specialized model pipelines, whole-page generative VLM parsing, and a parsing system that can orchestrate multiple backends.

SmolDocling has only about 256M parameters and emphasizes small-model efficiency and low memory requirements. MinerU's VLM route may use substantially larger models. Intuitively, a 256M model sounds like it should be much faster, but real-world document parsing is not that simple.

Performance is shaped not only by parameter count, but also by visual encoding strategy, output token length, whether native PDF text is available, whether batching is possible, and whether inference runs through Transformers, ONNX, or vLLM.

## First, understand the three objects

### Docling: a modular document conversion toolkit

Docling is an open-source document conversion toolkit for PDFs, Office files, images, and related inputs. It provides a unified `DocumentConverter` entry point and decomposes parsing into replaceable backends, pipelines, and models.

A standard PDF pipeline in Docling can usually combine the following capabilities:

- extract text layers, coordinates, and page objects from native digital PDFs;
- run layout analysis to detect titles, paragraphs, figures, and lists;
- apply OCR to scanned regions or regions without a usable text layer;
- use specialized models such as TableFormer to recover table structure;
- reconstruct reading order and build a unified `DoclingDocument`;
- export Markdown, JSON, HTML, or DocTags.

Docling's core advantage is not that “one specific model is the most accurate.” Its real strength is a unified data structure and a composable parsing pipeline. It behaves more like an SDK that can be embedded into Python applications, RAG ingestion pipelines, or batch processing jobs.

### SmolDocling: the whole-page VLM route in the Docling ecosystem

SmolDocling is a lightweight vision-language model designed for document conversion. The 256M variant commonly discussed today uses an Idefics3-style conditional generation architecture: it converts a whole page image into DocTags, and Docling then reconstructs a `DoclingDocument` and Markdown from that output.

It does more than OCR. It can generate structural markers for paragraphs, tables, formulas, reading order, and locations. The upside is a small model size, a unified task interface, and the ability to work on visually rendered documents without a reliable text layer. The downside is that whole-page structure must be produced through autoregressive token generation: the longer the output, the higher the latency.

One point matters a lot: SmolDocling is not synonymous with Docling. A standard Docling pipeline does not need to run SmolDocling at all. Only when you select the VLM pipeline or explicitly configure that model do you enter the generative path.

### MinerU: a multi-backend system for end-to-end parsing tasks

MinerU 3.x is a document parsing system, not a single VLM. Depending on version and deployment mode, it can provide or combine the following routes:

- **Pipeline**: combinations of PDF text extraction, layout detection, OCR, table recognition, formula recognition, and other specialized modules.
- **VLM**: page understanding through a vision-language model.
- **Hybrid routes**: combinations of native PDF information, specialized models, and VLM components depending on page or region type.

MinerU is better understood as a directly deployable PDF parsing and service system. It often exposes Markdown, content lists, or JSON-like intermediate results. Its advantage lies in complete workflows, multiple backends, and engineering maturity—not just in asking one model to do everything.

That is why the question “Which is faster: Docling, SmolDocling, or MinerU?” only makes sense after the comparison target and execution backend are clearly defined.

If you compare pure VLM routes, the comparison is roughly:

```text
SmolDocling-256M
vs.
MinerU VLM around 1.2B
```

If you compare complete PDF parsing systems, then a standard Docling pipeline should be compared with MinerU's pipeline or hybrid routes. Both can bypass large amounts of autoregressive generation, and the conclusion can be very different from a pure VLM comparison.

## Three core processing architectures

### Standard Docling pipeline: extract first, then invoke specialized models

A simplified view of the standard Docling PDF path is:

```text
PDF backend / native text layer
→ layout analysis
→ OCR when needed
→ table structure recognition
→ reading order reconstruction
→ DoclingDocument
```

It does not, by default, ask a language model to regenerate the full page text. For native digital PDFs with a reliable text layer, many characters can be extracted directly; only scanned regions, tables, or special structures require extra model computation.

This architecture has several characteristics:

- native digital PDFs are usually faster and easier to preserve faithfully;
- OCR, layout, and table modules can be optimized separately;
- the output structure is unified and convenient for downstream processing;
- the pipeline has more moving parts, and scanned-document quality can be affected by OCR and region detection errors;
- cross-region semantic understanding is usually weaker than in a whole-page generative model.

### SmolDocling VLM path: render the whole page, then generate structure autoregressively

A simplified SmolDocling route looks like this:

```text
page image
→ visual encoder
→ autoregressive DocTags generation
→ Docling parser
→ DoclingDocument / Markdown
```

This route treats the page as a visual sequence understanding task. The model does not need the pipeline to explicitly hand off OCR, reading order, and region structure as separate modules. Instead, it learns to emit them in one generated sequence.

The benefits are clear:

- the interface is simpler;
- it works naturally on scanned pages and image-heavy inputs;
- the whole-page context can help with reading order and some layout understanding.

But the trade-offs are equally real:

- generation latency grows with output length;
- decoding is inherently serial;
- CPU inference becomes very slow on long outputs;
- truncation or structural generation errors can damage downstream quality.

This is exactly why a 256M model can still feel slow in practice: not because each forward pass is massive, but because the system may need to generate a long structured sequence token by token.

### MinerU pipeline / VLM / hybrid routes: route work based on document characteristics

MinerU's architecture is better viewed as a routing system than as a single data path.

A simplified version is:

```text
PDF / image input
→ classify or inspect page / region type
→ choose native text extraction, OCR, specialized models, or VLM
→ merge intermediate outputs
→ produce Markdown / JSON / content list
```

This design makes it easier to tune for different document types. For example:

- native digital text can avoid needless generative decoding;
- tables and formulas can be delegated to specialized modules;
- difficult visual regions can be sent to a VLM;
- service-side batching and orchestration can improve throughput.

The cost is system complexity. More routing logic and more intermediate forms also mean more engineering decisions and more places where consistency can drift.

## Why the comparison is often misleading

A lot of confusion comes from comparing unlike things.

### Mistake 1: comparing a toolkit, a model, and a system as if they were peers

Docling is mainly a toolkit and unified document representation layer.
SmolDocling is mainly a lightweight document VLM.
MinerU is mainly an end-to-end parsing system.

These are related, but not equivalent.

### Mistake 2: assuming parameter count directly determines end-to-end speed

In language-model discussions, smaller often means faster. In document parsing, that only tells part of the story.

A smaller model can still be slow if:

- the page requires very long structured output;
- the inference backend decodes serially with low efficiency;
- the model is forced to re-recognize content that a native PDF parser could have extracted directly;
- the workload is dominated by page rendering, image preprocessing, or OCR-like visual decoding.

A larger system can still be competitive or faster if:

- it reuses native PDF text;
- it splits the page into smaller subproblems;
- it batches regions or pages efficiently on GPU;
- it avoids generating large amounts of unnecessary text.

## A practical comparison by scenario

### Native digital PDFs

Both standard Docling and MinerU's pipeline can directly use the PDF text layer, avoiding the need for a VLM to “look at the page and copy it back out.” On these pages, the main differences usually come from layout models, table modules, reading-order rules, and the final data structure—not from language-model parameter count.

If downstream applications need stable Python objects, hierarchical elements, and multi-format export, `DoclingDocument` is a clear advantage for Docling. If the priority is a more turnkey parsing service with multi-backend choices and stronger batch-oriented system behavior, MinerU's system-level design can be more attractive.

### Scanned documents and image-only pages

Scanned pages do not offer a directly usable text layer. A standard Docling pipeline then depends on OCR, layout analysis, and table models; MinerU's pipeline faces a similar process. In this setting, the result quality depends heavily on the OCR engine, image resolution, language configuration, and region detection quality.

SmolDocling or MinerU's VLM route can reduce the need to manually stitch modules together, and they can use whole-page visual context to infer reading order. But they also introduce autoregressive latency, truncation risk, and generation errors.

### Tables, formulas, and highly visual pages

Docling tends to use specialized models such as TableFormer for tables and then normalize everything into `DoclingDocument`; MinerU can use table models, formula modules, or a VLM depending on backend choice. Specialized models are usually more controllable, while VLMs can be better at using page context—but neither removes the need for application-side validation.

For Gantt charts, roadmaps, flowcharts, and highly visual dashboards, neither system should be treated as if the input were “just another table.” A more robust approach is to classify first, then route to chart understanding, visual question answering, or custom post-processing.

## Docling and SmolDocling measurements from this project

This project also tested multiple parsing routes on the same 3-page PDF. These numbers are not official Docling-vs-MinerU benchmarks, and they do not directly predict MinerU's performance, but they do illustrate the practical gap between a “standard pipeline” and a “whole-page generative VLM” path.

| Parsing Route | Time | Markdown Characters | Observation |
|---|---:|---:|---|
| Standard Docling | 12.84 s | 4,330 | Fastest route; preserves native body text well, but covers fewer visual regions |
| Docling + RapidOCR | 21.37 s | 7,641 | OCR increases content coverage, but adds time and noise |
| SmolDocling local CPU | 448.06 s | 7,646 | Better coverage, but autoregressive generation on CPU is extremely slow |
| SmolDocling SageMaker GPU | Endpoint 96.89 s; end-to-end about 98 s | 7,921 | Roughly 4.62× faster than local CPU, but long outputs on complex pages still dominate |

Detailed evaluation boundaries and page-level notes are recorded in [PDF Parsing Comparison Report](pdf-parsing-comparison-report.md). At minimum, these measurements show three things:

1. 256M parameters do not automatically mean low latency on CPU; long-sequence decoding can still dominate total runtime.
2. When standard Docling can exploit native PDF data, it does not need to pay generative decoding cost for every character.
3. More output characters do not automatically mean more accurate structure; body text, tables, reading order, and visual graphics should be evaluated separately.

## Why parameter count does not directly predict speed

MinerU's VLM may have roughly 4.7× the parameter count of SmolDocling, but end-to-end runtime is not necessarily 4.7× slower.

SmolDocling's latency can be approximated as:

```text
visual encoding time
+ prompt prefill time
+ page output token count × per-token decode time
```

MinerU VLM latency is closer to:

```text
low-resolution layout analysis
+ visual encoding for all cropped regions
+ generation time for all regions
+ output merging time
```

Each forward pass in SmolDocling may be cheaper, but it may also need to generate one very long page sequence. MinerU may spend more per forward pass, yet break the page into several shorter tasks and recover throughput through batching and concurrency.

So speed depends on variables such as:

1. how many output tokens the page ultimately requires;
2. how many visual tokens the image produces;
3. whether native PDF text exists;
4. whether regions can be parallelized or batched;
5. whether the inference backend supports continuous batching;
6. whether you care about single-page latency or pages per minute.

## Low-concurrency, single-page workloads: SmolDocling can win more easily

For pages such as:

- standard A4 documents;
- single-column text-heavy layouts;
- few tables or formulas;
- outputs below roughly 1,000–2,000 tokens;
- concurrency of 1;

SmolDocling is often more likely to achieve lower single-page latency.

The reasons are straightforward:

- the model is only about 256M parameters;
- cold start and weight loading are faster;
- only one whole-page pass is required;
- there is no need for multi-stage cropping and scheduling;
- memory and VRAM pressure are lower.

That makes it a good fit for interactive document previews, single-page OCR, low-cost GPU endpoints, and edge-like deployment scenarios.

## Complex pages: MinerU's architecture may have the advantage

When pages contain the following characteristics, the picture changes:

- high-resolution scans;
- dense multi-column small text;
- large and complicated tables;
- formulas mixed with code;
- many layout coordinates and structure tags.

SmolDocling may need to generate a very long DocTags sequence. If `max_new_tokens` is set to 4096, the model may really execute thousands of serial decode steps.

MinerU's coarse-to-fine strategy can first localize regions, then recognize cropped sub-images. Although it introduces larger models and more orchestration steps, it can reduce wasted visual computation and break one long sequence into multiple shorter tasks.

So on complex pages, a more realistic conclusion is:

```text
SmolDocling is not guaranteed to be much faster than MinerU VLM,
and may even be slower in some cases.
```

## Throughput is a separate dimension from single-page latency

A second common confusion is mixing up latency and throughput.

- **Latency** asks: how long does one page take to finish?
- **Throughput** asks: how many pages can the system finish per unit time?

SmolDocling may look attractive in single-page interactive scenarios, especially with a small model and simple deployment path. But MinerU can be stronger in production services if it has:

- better page routing;
- stronger batch scheduling;
- more flexible backend composition;
- better GPU utilization across many pages or regions.

A system that is slightly slower on one page can still be much faster on a large batch.

## Production choices: how to decide in practice

### Choose standard Docling when...

- you frequently process native digital PDFs;
- you want stable structured objects such as `DoclingDocument`;
- you need a Python SDK embedded in an application or ingestion flow;
- you prefer specialized modules over whole-page generation;
- you care about controllability and downstream structural consistency.

### Choose SmolDocling when...

- you need a lightweight VLM for document understanding;
- pages are relatively simple and low-concurrency latency matters;
- you want one generative interface instead of many specialized modules;
- you are comfortable with VLM decoding trade-offs;
- you plan to deploy on a relatively small GPU budget.

### Choose MinerU when...

- you want a more complete parsing system rather than only a model or SDK;
- documents vary widely in type and complexity;
- batch throughput and service orchestration matter a lot;
- you want flexibility to combine pipelines, OCR, specialized models, and VLM routes;
- your team is optimizing for production parsing operations, not only local experimentation.

## Final takeaway

The key conclusion is simple:

- **Docling** is best understood as a modular conversion toolkit and structured document layer.
- **SmolDocling** is a lightweight generative VLM path inside that ecosystem.
- **MinerU** is a more end-to-end parsing system with multiple backend strategies.

So “Which one is faster?” has no single universal answer.

If the workload is a native digital PDF with usable text, standard Docling or MinerU pipeline routes may outperform a pure VLM path by avoiding unnecessary generation.

If the workload is a simple visual page under low concurrency, SmolDocling may achieve very attractive latency thanks to its small parameter count and simple full-page processing route.

If the workload is a large-scale production parsing service with heterogeneous pages, MinerU's routing and multi-backend design may produce better overall throughput and operational efficiency.

In other words, parameter count is only one variable. In document parsing, the real performance story is determined by the full system path.
