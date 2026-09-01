from typing import List, TypedDict
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_community.tools import DuckDuckGoSearchResults

import os 
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ.get("OPENAI_API_KEY")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# State Schema
class AgenticRAGState(TypedDict):
    question: str               # User's current query
    document_pool: List[str]    # Pass all the raw documents
    documents: List[str]        # Retrieved documents 
    generation: str             # Final generated answer
    web_search: bool            # Check if need to trigger web search


# Define structured output for LLM
class GradeDocuments(BaseModel):
    """A binary score checking whether a retrieved document is relevant to the user's question"""

    score: str = Field(
        description="Check if the document is relevant to the question; only 'yes' or 'no' may be entered."
    )


# Retrive documents
def retrieve_node(state: AgenticRAGState) -> dict:
    question = state["question"]
    doc_pool = state['document_pool']

    print(f"[Retrieval Node] is choosing relevant docs from {len(doc_pool)} raw docs.")

    # 1. Store the text in vector storage
    vectorstore = InMemoryVectorStore.from_texts(
        texts=doc_pool,
        embedding=embeddings
    )

    # 2. Search top 2 relevant 
    retriever = vectorstore.as_retriever(search_kwargs={"k":2})
    matched_docs = retriever.invoke(question)

    # 3. Get the content from docs
    retrieved_texts = [doc.page_content for doc in matched_docs]

    print(f"[Retrieval Node] Succesfully search {len(retrieved_texts)} candidate docs.")

    return{"documents": retrieved_texts}


# Grade documents node
def grade_documents_node(state: AgenticRAGState) -> dict:
    question = state["question"]
    documents = state['documents']

    structured_llm_grader = llm.with_structured_output(GradeDocuments)

    filtered_docs = []
    web_search = False

    for doc in documents:
        prompt = f"""
        You are a helpful assistant that checks whether a retrieved document is relevant to the user's question.

        User's question: {question}
        Retrieved document: {doc}

        Please answer with 'yes' if the document is relevant, or 'no' if it is not.
        """

        result = structured_llm_grader.invoke(prompt)

        if result.score.lower() == "yes":
            print(f"Evaluation Result: The document is relevant and is being retained.")
            filtered_docs.append(doc)
        else: 
            print(f"Evaluation Resuilt: The documment is irrelevant and is being filtered.")

        # If there is no relevant docs, rewrite the query and enable web search
        if not filtered_docs:
            web_search = True

        # Update the state
        return {
            "documents": filtered_docs,
            "web_search": web_search
        }


# If all the documents are irrelevant, then enter the transform query node.
def transform_query_node(state: AgenticRAGState) -> dict:
    question = state['question']

    sys_prompt = """
    You are a helper specifically designed to optimize search queries.
    Your task is to analyze user's original question and rewrite it into 
    a new question with clearer semantics, better suited for finding answer 
    in vector database. 
    """
    user_prompt = f"""
    Original question: {question}
    Please directly output the rewritten question.
    """

    response = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])
    better_question = response.content.strip()

    print(f"Original question: {question}")
    print(f"New question: {better_question}")

    # Update the question in state
    return {"question": better_question}


# 1. Initialize DuckDuckGo tool
web_search_tool = DuckDuckGoSearchResults(num_results=3)

# 2. Update the Web Search Node
def web_search_node(state: AgenticRAGState) -> dict:
    question = state["question"]
    documents = state.get("documents", [])
    
    print(f"\n[Web Search] Querying DuckDuckGo for: '{question}'...")
    
    # Execute search
    results = web_search_tool.invoke(question)
    
    # DuckDuckGo returns a structured string/list of snippets directly
    documents.append(results)
    print(documents)
    
    return {"documents": documents}


# When there is relevant docs, merge the question and docs together to output an answer. 
def generate_node(state: AgenticRAGState) -> dict:
    question = state['question']
    documents = state['documents']

    context = "\n\n".join(documents)

    sys_prompt = """
    You are a Q&A assistant. 
    Please answer the user question strictly based on the provided context. 
    If the answer is not mentioned in the context, please explicitly state 
    that the question cannot be answered.
    """

    user_prompt = f"""
    Context: {context}
    Question: {question}
    Answer:
    """

    response = llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)])

    # Update the state with generated answer
    return {"generation": response.content}

                    
# Conditional edge 
def decide_to_generate(state: AgenticRAGState) -> str:
    if state['web_search']:
        print("\n--> Routing decision: No relevant document found; redirecting to the [Rewrite Question] node.")
        return "transform_query"
    else:
        print("\n--> Routing decision: Relevant documents found; proceed to the [Generate Answer] node")
        return "generate"


# Construct a StateGraph
graph = StateGraph(AgenticRAGState)

graph.add_node("retrieve", retrieve_node)
graph.add_node("grade_documents", grade_documents_node)
graph.add_node("transform_query", transform_query_node)
graph.add_node("web_search", web_search_node)
graph.add_node("generate", generate_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "grade_documents")

graph.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate"
    }
)

graph.add_edge("transform_query", "web_search")
graph.add_edge("web_search", "generate")
graph.add_edge("generate", END)

app = graph.compile()



# TEST CASE 1: Ask a question that is present in my local docs
# Define custom document pool
my_custom_docs = [
    "LangGraph is a Python library developed by the LangChain team for building complex, stateful Agents.",
    "Python is a widely used high-level programming language known for its simplicity and readability.",
    "RAG (Retrieval-Augmented Generation) combines the benefits of retrieval systems and large language models to answer questions based on real-time or private knowledge.",
    "LangChain provides many modules to simplify the workflow of building LLM applications."
]

inputs = {
    "question": "What is LangGraph used for?",
    "document_pool": my_custom_docs,  
    "documents": [],
    "generation": "",
    "web_search": False
}

# Run the Graph
result = app.invoke(inputs)

print("\n================ Final Response ================")
print(result["generation"])


# Test Case 2: Ask a question NOT present in my local docs (forcing Web Search fallback)
inputs = {
    "question": "What is the latest score of the NBA finals?", # Test case 3: What is the color of apple? 
    "document_pool": my_custom_docs,
    "documents": [],
    "generation": "",
    "web_search": False
}

result = app.invoke(inputs)

print("\n================ FINAL RESPONSE ================")
print(result["generation"])


