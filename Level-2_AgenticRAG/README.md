# Level 2: Agentic RAG with Relevance Grading & Web Search Fallback

A stateful, self-correcting RAG (Retrieval-Augmented Generation) pipeline built using **LangGraph** and **LangChain**. Unlike standard RAG systems that blindly trust retrieved documents, this system evaluates context relevance dynamically and triggers query rewrites or web search fallbacks whenever local knowledge is insufficient.

---

## 🎯 Purpose

Standard RAG architectures frequently fail when:
- The retrieved context contains noise or irrelevant information.
- The user's query is poorly phrased for vector search matching.
- The local document pool does not contain the required information.

This project solves these limitations by introducing **Agentic AI capabilities**:
* **Quality Assurance**: Grades retrieved documents before passing them to the LLM.
* **Self-Correction**: Rewrites user queries if initial document retrieval fails.
* **Fallback Mechanisms**: Seamlessly transitions to web search engines (DuckDuckGo / Tavily) when internal context is missing.

---

## 📐 Architecture & Workflow

```mermaid
graph TD
    A[START] --> B[Retrieve Node]
    B --> C[Grade Documents Node]
    C -->|Relevant Docs Found| D[Generate Answer Node]
    C -->|All Docs Irrelevant| E[Transform Query Node]
    E --> F[Web Search Node]
    F --> D
    D --> G[END]
```
---

## Flow Breakdown

* **`Retrieve Node`**: Receives the user query and performs semantic similarity search over a custom document pool (`MemoryVectorStore` + `OpenAIEmbeddings`).
* **`Grade Documents Node`**: Evaluates each retrieved document against the user's question using Pydantic structured output (`score: 'yes' | 'no'`).
* **`Conditional Edge (decide_to_generate)`**:
  * **If relevant documents exist** $\rightarrow$ Proceeds directly to **`Generate Answer Node`**.
  * **If all documents are irrelevant** $\rightarrow$ Sets `web_search = True` and routes to **`Transform Query Node`**.
* **`Transform Query Node`**: Uses an LLM to analyze and rewrite the original question into an optimized web search query.
* **`Web Search Node`**: Queries live search results (via DuckDuckGo) to retrieve up-to-date context.
* **`Generate Answer Node`**: Synthesizes the final answer strictly using the validated local or web context.
