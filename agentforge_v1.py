from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command
from langgraph.checkpoint.memory import MemorySaver
from typing import Annotated, Literal, TypedDict
from langgraph.graph import add_messages
from langchain.chat_models import init_chat_model
from pydantic import BaseModel
from tools import web_search, calculator  # Cap 4
from rag_tool import rag_search            # Cap 8

load_dotenv()

llm = init_chat_model("gpt-4.1", temperature=0)


# === STATE: contrato entre todos os workers ===
class AgentForgeState(TypedDict):
    messages: Annotated[list, add_messages]  # Acumula (reducer)
    research_data: str     # Override — researcher escreve
    analysis_result: str   # Override — analyst escreve
    iteration_count: int   # Controle de loops

# === WORKER 1: Research Agent ===
researcher_tools = [web_search, rag_search]
researcher_llm = llm.bind_tools(researcher_tools)

def researcher_agent(state: AgentForgeState):
    system = "Você é um pesquisador. Busque informações usando suas tools."
    msgs = [{"role": "system", "content": system}] + state["messages"]
    response = researcher_llm.invoke(msgs)
    if response.tool_calls:
        return {"messages": [response]}
    return {"messages": [response], "research_data": response.content}

# === WORKER 2: Analysis Agent ===
analyst_tools = [calculator]
analyst_llm = llm.bind_tools(analyst_tools)

def analyst_agent(state: AgentForgeState):
    system = f"Analise os dados: {state.get('research_data', 'sem dados')}"
    msgs = [{"role": "system", "content": system}] + state["messages"]
    response = analyst_llm.invoke(msgs)
    if response.tool_calls:
        return {"messages": [response]}
    return {"messages": [response], "analysis_result": response.content}

# === WORKER 3: Writer Agent ===
def writer_agent(state: AgentForgeState):
    system = f"""Produza um relatório claro baseado em:
Pesquisa: {state.get('research_data', '')}
Análise: {state.get('analysis_result', '')}"""
    msgs = [{"role": "system", "content": system}] + state["messages"]
    response = llm.invoke(msgs)
    return {"messages": [response]}

# === SUPERVISOR com error recovery e routing inteligente ===

class Router(BaseModel):
    next: Literal["researcher", "analyst", "writer", "FINISH"]

SUPERVISOR_PROMPT = "Você é o supervisor. EQUIPE: researcher, analyst, writer."
MAX_ITERATIONS = 8


def supervisor_node(state: AgentForgeState) -> Command:
    count = state.get("iteration_count", 0)
    if count >= MAX_ITERATIONS:
        return Command(goto="writer", update={"iteration_count": count + 1})
    
    # Routing inteligente: se já tem dados + análise, pula direto pro writer
    if state.get("research_data") and state.get("analysis_result"):
        return Command(goto="writer", update={"iteration_count": count + 1})
    
    try:
        response = llm.with_structured_output(Router).invoke(
            [{"role": "system", "content": SUPERVISOR_PROMPT}] + state["messages"]
        )
        next_step = response.next if response.next != "FINISH" else END
        return Command(goto=next_step, update={"iteration_count": count + 1})
    except Exception as e:
        # Error recovery: log + fallback para writer (Ruff BLE001)
        print(f"⚠️ Supervisor routing error: {e}. Fallback → writer")
        return Command(goto="writer", update={"iteration_count": count + 1})

# === MONTA O GRAFO ===
graph = StateGraph(AgentForgeState)
graph.add_node("supervisor", supervisor_node)
graph.add_node("researcher", researcher_agent)
graph.add_node("researcher_tools", ToolNode(researcher_tools))
graph.add_node("analyst", analyst_agent)
graph.add_node("analyst_tools", ToolNode(analyst_tools))
graph.add_node("writer", writer_agent)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("researcher", tools_condition, {
    "tools": "researcher_tools", END: "supervisor"})
graph.add_edge("researcher_tools", "researcher")
graph.add_conditional_edges("analyst", tools_condition, {
    "tools": "analyst_tools", END: "supervisor"})
graph.add_edge("analyst_tools", "analyst")
graph.add_edge("writer", END)

agentforge = graph.compile(checkpointer=MemorySaver())