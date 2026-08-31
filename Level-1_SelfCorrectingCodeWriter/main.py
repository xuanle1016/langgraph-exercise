from typing import TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

class CodeAgentState(TypedDict):
    prompt: str # Initial user prompt for the code generation task
    code: str   #  Generated code by A
    error: str  # Error message, if any
    iterations: int  # Number of iterations taken to generate the code


llm = ChatOpenAI(model='gpt-4o-mini', temperature=0)

def generate_code_node(state: CodeAgentState) -> dict:
    prompt = state['prompt']
    error = state.get("error", "")
    code = state.get("code", "")
    iterations = state.get("iterations", 0) + 1

    sys_prompt = "You are a Python expert. Please write clean, executed Python code, and only return the code itself."

    if error:
        user_prompt = f"""
        Your previous code is wrong. Please fix it.

        Initial request: {prompt}
        Error code: {code}
        Error message: {error}

        Please provide the corrected code.
        """

    else: 
        user_prompt =f"""
        Please write Python code for the following request: {prompt}
        """

    response = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
    new_code = response.content.strip()

    return {
        "code": new_code,
        "iterations": iterations
    }


# Execute code to run the generated code and capture any errors
def execute_code_node(state: CodeAgentState) -> dict:
    code = state["code"]

    try:
        exec(code, {})
        print("Code executed successfully.")
        return {"error": ""}
    except Exception as e:
        print(f"Error during code execution: {e}")
        return {"error": str(e)}


# Condition to check if the code generation process should continue
MAX_RETRIES = 3

def decide_next_step(state: CodeAgentState) -> str:
    # If no error or maximum iterations reached, end the process
    if not state["error"] or state["iterations"] >= MAX_RETRIES:
        return "end"

    # Else retry code generation
    return "retry"


## StateGraph to link the State, Nodes and Conditional Edge
# Initialize the StateGraph with the CodeAgentState 
graph = StateGraph(CodeAgentState)

# Define the nodes
graph.add_node("generate_code", generate_code_node)
graph.add_node("execute_code", execute_code_node)

# Add edges
graph.add_edge(START, "generate_code")
graph.add_edge("generate_code", "execute_code")

graph.add_conditional_edges(
    "execute_code",
    decide_next_step,
    {
        "end": END,
        "retry": "generate_code"
    }
)

app = graph.compile()


# Example usage
if __name__ == "__main__":
    initial_state = {
        "prompt": "Write a Python function that calculates the factorial of a number.",
        "code": "",
        "error": "",
        "iterations": 0
    }

    final_state = app.invoke(initial_state)
    print("Final State:", final_state)

    print("\n" + "=" * 50)
    print(f"Final iterations: {final_state['iterations']}")
    print(f"Final process state: {'Success' if not final_state['error'] else 'Failed'}")
    print("\nGenerated Code:\n", final_state["code"])


