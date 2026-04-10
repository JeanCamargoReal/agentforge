from dotenv import load_dotenv
from typing import Literal
from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.types import Command
from tools import web_search  # Cap 4

load_dotenv()

llm = init_chat_model("gpt-4.1", temperature=0)

# --- Workers (funções simples para demonstração) ---

def researcher_node(state: MessagesState):
    """Worker que pesquisa."""
    response = llm.invoke(
        [{"role": "system", "content": "Pesquise brevemente o tema."}]
        + state["messages"]
    )
    return {"messages": [response]}


def writer_node(state: MessagesState):
    """Worker que escreve."""
    response = llm.invoke(
        [{"role": "system", "content": "Escreva um resumo executivo."}]
        + state["messages"]
    )
    return {"messages": [response]}


# --- Supervisor: decide para quem delegar ---

class Router(BaseModel):
    next: Literal["researcher", "writer", "FINISH"]


def supervisor_node(state: MessagesState):
    response = llm.with_structured_output(Router).invoke(state["messages"])
    goto = END if response.next == "FINISH" else response.next
    return Command(goto=goto)


# --- Grafo: Supervisor é o HUB central ---
graph_sup = StateGraph(MessagesState)
graph_sup.add_node("supervisor", supervisor_node)
graph_sup.add_node("researcher", researcher_node)
graph_sup.add_node("writer", writer_node)
graph_sup.add_edge(START, "supervisor")
graph_sup.add_edge("researcher", "supervisor")  # Volta ao supervisor
graph_sup.add_edge("writer", "supervisor")      # Volta ao supervisor

app_supervisor = graph_sup.compile()

# =============================================================================

# HANDOFF: agentes passam controle DIRETAMENTE entre si.
# Fluxo: user → researcher → writer → END (sem supervisor)
# Reutiliza llm, web_search, writer_node do bloco acima.

llm_with_tools = llm.bind_tools([web_search])


def researcher_with_handoff(state: MessagesState):
    """Pesquisa e decide SOZINHO para quem passar — sem supervisor."""
    response = llm_with_tools.invoke(state["messages"])

    # Se chamou tool, ainda está pesquisando
    if response.tool_calls:
        return {"messages": [response]}

    # Se não chamou tool, terminou → handoff direto para writer
    return Command(
        goto="writer",
        update={"messages": [response]},
    )


# --- Grafo: SEM supervisor — agentes conectam direto ---
graph_hand = StateGraph(MessagesState)
graph_hand.add_node("researcher", researcher_with_handoff)
graph_hand.add_node("writer", writer_node)  # Mesmo writer do bloco acima
graph_hand.add_edge(START, "researcher")
graph_hand.add_edge("writer", END)

app_handoff = graph_hand.compile()

# Comparação: ambos produzem o mesmo resultado, mas
# Supervisor: user→supervisor→researcher→supervisor→writer→supervisor→END
# Handoff:    user→researcher→writer→END (menos hops, mais rápido)