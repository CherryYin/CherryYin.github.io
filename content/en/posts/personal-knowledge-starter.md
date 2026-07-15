---
title: "I Built Myself an AI Personal Knowledge and Daily Steward"
date: 2026-07-14
draft: false
tags: ["AI", "Knowledge Management", "Personal Project"]
categories: ["Project Log"]
summary: "The starting point of a long-term project: an AI personal knowledge and daily steward that records, understands me, and proactively becomes context."
translationKey: "personal-knowledge-starter"
ShowToc: true
TocOpen: true
---

Today I want to start documenting a long-term project: I am building myself an AI personal knowledge and daily steward.

It is not a simple note-taking app, nor an ordinary chatbot. It is more like a personal system that stays with me long-term: helping me record what happened each day, what I read, what I am thinking about, what I accomplished; while also gradually understanding my preferences, goals, knowledge structure, and way of working. When I need to ask a question, write something, review, find materials, or discover new papers and good code repositories, it should become an assistant that truly understands me.

This is the first progress entry, and it also marks a starting point for the project.

## Why Build This Project

I feel more and more clearly that information is not the problem — the problem is the missing stable connection layer between information and myself.

Every day a lot of things are produced:

- Conversations with AI
- Fleeting thoughts
- Project decisions
- Articles and papers read
- Bookmarked GitHub repos
- To-dos in the calendar
- Things already accomplished
- Observations about my own preferences and state

If these things are just scattered across notes, chat logs, browser bookmarks, and local files, they quickly become a new burden. What is truly valuable is not "saving them," but whether the system can recall them at the right moment in the future.

So what I want to build is a personal knowledge steward. It does not merely save content; it also helps me understand the relationships between content and proactively becomes context when needed.

## The Goals I Set for It

The long-term goals of this system can be summarized as four things:

1. **Record me**: record daily life, knowledge, thoughts, tasks, accomplishments, and generated documents.
2. **Understand me**: summarize my long-term interests, preferences, working style, knowledge level, and阶段性 goals.
3. **Help me discover new things**: continuously discover valuable papers, code repositories, RSS content, and web materials.
4. **Answer me anytime**: when I have a question, combine my personal memory, stable knowledge base, raw materials, and real-time information to answer.

These goals sound a bit ambitious, so what I have been doing lately is not piling on more features, but first making the system clear.

## What Was Done Recently

Before today, this project already had many modules: Sources, Notes, Wiki, Memory, Digest, Calendar, Documents, GitHub/arXiv connector, Review, User Profile, and so on.

The problem was: more and more features meant an increasingly heavy structure. Many pages had mixed-up responsibilities — for example, Wiki once also hosted entry points for Review and Documents, Discover was just a shell, and the boundary between Memory and the knowledge system was unclear.

So I first did a round of Phase A: information architecture cleanup.

Now the system has been reorganized into several clearer areas:

- **Home**: today's knowledge steward dashboard
- **Chat**: ask questions and generate content anytime
- **Knowledge**: Sources, Notes, Documents, Wiki
- **Intelligence**: Memory, Discover, Review, Profile
- **Life**: Calendar, Completed, Dashboard
- **System**: Settings, Skills, Agents, Workspace

This step looks like just UI reorganization, but it is important for the project. Because if the conceptual boundaries are unclear, adding more intelligent capabilities later will only create chaos.

## The Relationship Between Knowledge and Memory

Today I also re-examined the most central set of relationships in this system: the knowledge system and the Memory system.

My understanding is:

```text
The knowledge system stores "what I have collected and organized";
The Memory system models "what the system has understood about me and my knowledge world from this content".
```

The knowledge system includes:

- **Sources**: raw evidence, such as PDFs, web pages, GitHub repos, arXiv papers, RSS articles.
- **Notes**: notes, summaries, digests, intermediate understanding.
- **Documents**: reports, proposals, and articles that AI helped me generate and save.
- **Wiki**: stable, maintainable, citable long-term knowledge pages.

Memory is not simply saving full text, but the long-term context abstracted by the system from this content.

For example, a paper is a Source, a summary is a Note, an organized topic page is a Wiki, and a Memory might be:

> The user has a long-term focus on Agentic RAG, personal knowledge management, and AI coding, and tends to do information architecture cleanup first before moving into intelligent capability building.

This Memory is not necessarily suitable for showing directly to a person, but it is very well suited as system context in Chat, Profile, Wiki updates, and Discover recommendations.

## Today We Moved to Phase B

After finishing the information architecture cleanup, I started designing Phase B: making Memory the center of the system.

The goal of Phase B is not to add another page, but to make Memory genuinely used by the system.

I wrote a concise design document for it, with the core idea being:

```text
Sources / Notes / Chat / Todos / Documents
  -> reviewed or inferred memories
  -> memory retrieval
  -> profile, chat, wiki, review, discovery
```

That is, Memory should become the common foundation for the following capabilities:

- User Profile generation references the Memory Tree
- Chat retrieves relevant Memory before answering
- Wiki draft/recompile uses topic memory as a clue
- kept digests and saved documents can generate memory
- conversation memory enters Review rather than directly becoming permanent fact

After this step, the system is no longer just "a document repository + a chat window," but begins to possess long-term context.

## An Important Product Judgment Today

My most important judgment today is: do not rush to build flashier features; first think clearly about "what belongs where."

For example:

- Review is responsible for all content pending confirmation.
- Documents is responsible for long AI-generated documents.
- Wiki is responsible for stable knowledge pages.
- Memory is responsible for the system's internal understanding and long-term context.
- Discover will be responsible for personalized discovery in the future, not a simple search entry point.

Once these boundaries are clear, the system becomes much lighter. Users do not have to think about "where does this feature actually live," and during development it is harder to mix things from different layers together.

## What I Want to Do Next

Next I will continue pushing Phase B, turning the Memory system into a truly usable closed loop.

Short-term goals are:

1. Build a unified memory retriever.
2. Let Chat retrieve relevant memory by default.
3. Let User Profile be generated based on the entire Memory Tree.
4. Let kept digests and saved documents automatically contribute memory.
5. Let conversation memory enter the Review Center, so the system does not arbitrarily turn uncertain judgments into facts.

Looking further ahead, I hope it can do one thing for me every day:

> Tell me what I pushed forward today, what I crystallized, what I should remember, and what is the best next step.

## Feelings on Day One

Working on this project gives a very special feeling: it is both a software system and an experiment about "how to manage myself alongside AI."

I am not trying to build an omnipotent assistant, but a system that gradually understands me. It needs to be able to save evidence and also form memory; it needs to help me discover new things in the world and also return to my personal context; it needs to generate content and also remind me which content has not yet been confirmed.

This is the first entry. The system is far from finished now, but its shape has already started to become clear.

I built myself an AI personal knowledge and daily steward. Next, I will record how it grows little by little each day.
