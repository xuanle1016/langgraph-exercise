# Level 1: Self-Correcting Python Code Generation Agent

An agentic self-correction pipeline built using **LangGraph** and **LangChain**. Instead of relying on passive LLM output generation, this system automatically executes LLM-generated Python code inside a dynamic execution environment (`exec`), captures runtime errors, and feeds error tracebacks back into the LLM to auto-debug and self-correct up to a maximum retry threshold.

---

## 🎯 Purpose

Standard LLM code generation often fails due to:
- Syntax errors or bad imports.
- Edge-case runtime exceptions (`ZeroDivisionError`, `TypeError`, etc.).
- Passive output generation without execution verification.

This project introduces an **Autonomous Code-Refine Loop**:
* **Automated Code Execution**: Dynamically runs generated code in a isolated global execution space.
* **Self-Debugging**: Captures Python exceptions and passes the error traceback back to the LLM for corrections.
* **Termination Safeguards**: Implements a maximum retry budget (`MAX_RETRIES = 3`) to prevent infinite repair loops.

---

## 📐 Architecture & Workflow

```mermaid
graph TD
    A[START] --> B[Generate Code Node]
    B --> C[Execute Code Node]
    C --> D{Decide Next Step}
    D -->|Success / Error Free| E[END]
    D -->|Error & Retries < 3| B
    D -->|Error & Retries >= 3| E
```

--- 
### Flow Breakdown

* **`Generate Code Node`**: Accepts the initial user prompt or the previous faulty code snippet alongside its execution error message, prompting the LLM (`gpt-4o-mini`) to generate or fix the Python script.
* **`Execute Code Node`**: Executes the newly generated code snippet dynamically using Python's `exec()`. If an exception occurs, it intercepts the error message string and logs it in the graph state.
* **`Conditional Edge (decide_next_step)`**:
  * **If execution succeeds (`error == ""`)** $\rightarrow$ Routes to **`END`**.
  * **If execution fails (`error != ""`) AND `iterations < 3`** $\rightarrow$ Routes back to **`Generate Code Node`** together with the error message for self-correction.
  * **If max retries reached (`iterations >= 3`)** $\rightarrow$ Routes to **`END`** to prevent infinite execution loops.
