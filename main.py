
import os
import sys
from typing import TypedDict
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from company_router import load_company_mapping, identify_companies
from retrival import load_databases, retrieve
from schemas import RAGResponse, TokenUsage
from prompts import SYSTEM_prompt, build_user_question
from query_rewrite import rewrite_query
import httpx


load_dotenv()

llm = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"
)


def load_cloud_sha1s():
    url = os.environ["QDRANT_URL"].rstrip("/")
    response = httpx.post(
        f"{url}/collections/financial_reports/facet",
        headers = {"api-key": os.environ["QDRANT_API_KEY"]},
        json={"key": "sha1", "limit": 100, "exact": True},
        timeout=30.0,
    )
    response.raise_for_status()
    return {hit["value"] for hit in response.json()["result"]["hits"]}


company_mapping = load_company_mapping()
databases = load_cloud_sha1s()


# 1. State
class RAGState(TypedDict, total=False):
    question: str
    rewritten_query: str
    company_query_list: list[dict]
    selected_chunks: dict
    final_answer: str
    status: str
    message: str | None
    rewrite_usage: TokenUsage
    generation_usage: TokenUsage


def query_rewritting_node(state: RAGState):
    question = state["question"]
    company_query_list = state["company_query_list"]
    
    rewritten_query, usage = rewrite_query(question, company_query_list, llm)
    
    return {
        "company_query_list": company_query_list,
        "rewritten_query": rewritten_query,
        "rewrite_usage": usage   
    }


# 2. Retrieval Node
def retrieval_node(state: RAGState):
    return {
        "selected_chunks": retrieve(
                    query=state["rewritten_query"],
                    company_query_list=state["company_query_list"],
                    top_k=5
                )

    }


# 3. Generation Node
def generation_node(state: RAGState):
    selected_chunks = state["selected_chunks"]

    if not any(selected_chunks.values()):  # Check if all values in selected_chunks are empty
        return {
            "final_answer": None,
            "status": "NoRelevantChunks",
            "message": "No relevant chunks were found."
        }

    # Call DeepSeek
    response = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": SYSTEM_prompt
            },
            {
                "role": "user",
                "content": build_user_question(state["question"], selected_chunks)
            }
        ],
        temperature=0
    )

    final_answer = response.choices[0].message.content
    usage = TokenUsage.from_api(response.usage)
    if (final_answer is None 
        or final_answer.strip().lower() in {"none", "not found", ""}
        ):
        return {
            "status": "NoAnswerFound",
            "message": "Answer not found in retrieved context.",
            "final_answer": None,
            "generation_usage": usage
        }

    return {
        "status": "Success",
        "message": None,
        "final_answer": final_answer,
        "generation_usage": usage
    }

# 4. Build LangGraph
# ——————————————————————————————————————————————————————————————
builder = StateGraph(RAGState)

builder.add_node("query_rewrite", query_rewritting_node)
builder.add_node("retrieval", retrieval_node)
builder.add_node("generation", generation_node)

builder.add_edge(START, "query_rewrite")
builder.add_edge("query_rewrite", "retrieval")
builder.add_edge("retrieval", "generation")
builder.add_edge("generation", END)

app = builder.compile()


# ————————————————————————————————————————————————————————————————
def run_rag(question):
    companies = identify_companies(question, company_mapping)

    if not companies:
        return RAGResponse(
            status="CompanyNotFound",
            rewritten_query=None,
            message="No matching company was identified.",
        )

    missing = [company for company in companies if company["sha1"] not in databases ]

    indexed = []
    missing = []

    for company in companies:
        if company["sha1"] in databases:
            indexed.append(company)
        else:
            missing.append(company)

    index_message = None
    if missing:
        names = ", ".join(company["company_name"] for company in missing)
        index_message = f"No report index loaded for routing matches: {names}."

    if not indexed:
        return RAGResponse(
            status="MissingIndex",
            rewritten_query=None,
            company_query_list=companies,
            message=index_message,
        )
    
    result = app.invoke({
        "question": question,
        "company_query_list": indexed
    })

    message = " ".join(
        part for part in [result.get("message"), index_message] if part
    ) or None

    return RAGResponse(
        final_answer=result.get("final_answer"),
        rewritten_query=result.get("rewritten_query"),
        company_query_list=companies,
        selected_chunks=result.get("selected_chunks", {}),
        status=result["status"],
        message=message,
        rewrite_usage=result.get("rewrite_usage", TokenUsage()),
        generation_usage=result.get("generation_usage", TokenUsage()),
    )


#  Test
if __name__ == "__main__":
    question = " ".join(sys.argv[1:])

    if not question:
        question = "What was TSX_Y' revenue in 2022?"

    result = run_rag(question)

    print("\nMatched companies:")
    print(result.company_query_list) # result 是一个 Pydantic Model 对象

    print("\nRetrieved chunks:")
    for company, chunks in result.selected_chunks.items():
        for chunk in chunks:
            print(
                f"{company} | Page {chunk.page} | "
                f"Score {chunk.score:.4f}"
            )
            print(chunk.text[:300])
            print("-" * 50)

    print("\nFinal Answer:")
    print(result.final_answer)
