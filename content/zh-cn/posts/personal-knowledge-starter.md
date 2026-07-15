---
title: "我为自己做了一个 AI 私人知识和日常管家"
date: 2026-07-14
draft: false
tags: ["AI", "知识管理", "个人项目"]
categories: ["项目记录"]
summary: "一个长期项目起点：做一个能记录、理解我并主动成为上下文的 AI 私人知识和日常管家。"
translationKey: "personal-knowledge-starter"
ShowToc: true
TocOpen: true
---

今天想开始记录一个长期项目：我正在为自己做一个 AI 私人知识和日常管家。

这不是一个单纯的笔记软件，也不是一个普通的聊天机器人。它更像是一个长期陪伴我的个人系统：帮我记录每天发生了什么、我读了什么、我在想什么、我完成了什么；同时，它也会逐渐理解我的偏好、目标、知识结构和做事方式。当我需要提问、写东西、复盘、找资料、发现新论文和好代码仓库时，它应该能成为一个真正懂我的助手。

今天是第一篇进度记录，也算是给这个项目立一个起点。

## 为什么要做这个项目

我越来越明显地感觉到，信息不是问题，问题是信息和自己之间缺少一个稳定的连接层。

每天会产生很多东西：

- 和 AI 的对话
- 临时想法
- 项目决策
- 读过的文章和论文
- 收藏的 GitHub repo
- 日历里的待办
- 已经完成的事情
- 对自己偏好和状态的观察

这些内容如果只是散落在笔记、聊天记录、浏览器收藏夹和本地文件里，很快就会变成新的负担。真正有价值的不是“存下来”，而是系统能不能在未来合适的时候重新调用它们。

所以我想做的是一个 personal knowledge steward：一个个人知识管家。它不只是保存内容，还要帮我理解内容之间的关系，并在需要的时候主动成为上下文。

## 我现在给它设定的目标

这个系统的远期目标可以概括成四件事：

1. **记录我**：记录日常、知识、想法、任务、完成事项和生成文档。
2. **理解我**：总结我的长期兴趣、偏好、工作方式、知识水平和阶段性目标。
3. **帮我发现新东西**：持续发现有价值的论文、代码仓库、RSS 内容和网页资料。
4. **随时回答我**：当我有问题时，结合我的个人记忆、稳定知识库、原始资料和实时信息来回答。

这个目标听起来有点大，所以我最近做的事情不是继续堆功能，而是先把系统变清楚。

## 最近完成了什么

今天之前，这个项目已经有很多模块：Sources、Notes、Wiki、Memory、Digest、Calendar、Documents、GitHub/arXiv connector、Review、User Profile 等等。

问题是：功能越来越多，结构也越来越重。很多页面的职责有点混在一起，比如 Wiki 里曾经也放着 Review 和 Documents 的入口，Discover 还只是一个壳，Memory 和知识系统之间的边界也不够清楚。

所以我先做了一轮 Phase A：信息架构清理。

现在系统被重新整理成几个更清楚的区域：

- **Home**：今天的知识管家桌面
- **Chat**：随时提问和生成内容
- **Knowledge**：Sources、Notes、Documents、Wiki
- **Intelligence**：Memory、Discover、Review、Profile
- **Life**：Calendar、Completed、Dashboard
- **System**：Settings、Skills、Agents、Workspace

这一步看起来只是 UI 整理，但对项目很重要。因为如果概念边界不清楚，后面加再多智能能力都会变乱。

## Knowledge 和 Memory 的关系

今天我也重新梳理了这个系统里最核心的一组关系：知识系统和 Memory 系统。

我的理解是：

```text
知识系统保存“我收集和整理了什么”；
Memory 系统建模“系统从这些内容里理解了我和我的知识世界什么”。
```

知识系统包括：

- **Sources**：原始证据，比如 PDF、网页、GitHub repo、arXiv paper、RSS article。
- **Notes**：笔记、摘要、digest、中间理解。
- **Documents**：AI 帮我生成并保存下来的报告、方案、文章。
- **Wiki**：稳定、可维护、可引用的长期知识页。

Memory 则不是简单保存全文，而是系统从这些内容中抽象出来的长期上下文。

比如一篇论文是 Source，一篇总结是 Note，一篇整理后的主题页是 Wiki，而 Memory 可能是：

> 用户长期关注 Agentic RAG、个人知识管理、AI coding，并倾向先做信息架构清理，再进入智能能力建设。

这个 Memory 不一定适合直接展示给人读，但它非常适合在 Chat、Profile、Wiki 更新、Discover 推荐时作为系统上下文使用。

## 今天推进到了 Phase B

完成信息架构清理之后，我开始设计 Phase B：让 Memory 成为系统中心。

Phase B 的目标不是再加一个页面，而是让 Memory 真正被系统使用起来。

我为它写了一个简洁设计文档，核心思路是：

```text
Sources / Notes / Chat / Todos / Documents
  -> reviewed or inferred memories
  -> memory retrieval
  -> profile, chat, wiki, review, discovery
```

也就是说，Memory 应该成为以下功能的共同底座：

- User Profile 生成时参考 Memory Tree
- Chat 回答问题前自动检索相关 Memory
- Wiki draft/recompile 使用 topic memory 作为线索
- kept digest 和 saved documents 可以生成 memory
- conversation memory 进入 Review，而不是直接变成永久事实

这一步之后，系统就不再只是“资料库 + 聊天窗口”，而是开始拥有长期上下文。

## 今天的一个重要产品判断

我今天最重要的判断是：不要急着做更炫的功能，先把“什么东西属于哪里”想清楚。

比如：

- Review 负责所有待确认内容。
- Documents 负责 AI 生成的长文档。
- Wiki 负责稳定知识页。
- Memory 负责系统内部理解和长期上下文。
- Discover 未来负责个性化发现，而不是简单搜索入口。

这些边界一旦明确，系统就会轻很多。用户不用思考“这个功能到底在哪里”，开发时也不容易把不同层次的东西混到一起。

## 接下来想做什么

接下来我会继续推进 Phase B，把 Memory 系统做成一个真正可用的闭环。

短期目标是：

1. 做一个统一的 memory retriever。
2. 让 Chat 默认能检索相关 memory。
3. 让 User Profile 基于整个 Memory Tree 生成。
4. 让 kept digest 和 saved document 自动贡献 memory。
5. 让 conversation memory 进入 Review Center，避免系统擅自把不确定判断当成事实。

更远一点，我希望它可以每天帮我做一件事：

> 告诉我今天我推进了什么、沉淀了什么、应该记住什么、下一步最好做什么。

## 第一天的感受

做这个项目有一种很特别的感觉：它既是一个软件系统，也是一个关于“如何和 AI 一起管理自己”的实验。

我不是想做一个万能助手，而是想做一个逐渐理解我的系统。它需要能保存证据，也需要能形成记忆；需要能帮我发现世界的新东西，也需要能回到我的个人上下文里；需要能生成内容，也需要能提醒我哪些内容还没有经过确认。

今天是第一篇记录。现在这个系统还远没有完成，但它的形状已经开始清楚了。

我为自己做了一个 AI 私人知识和日常管家。接下来，我会每天记录它是怎么一点点长出来的。
