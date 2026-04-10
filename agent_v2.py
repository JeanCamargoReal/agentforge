from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain.chat_models import init_chat_model
from tools import web_search, calculator, get_current_datetime

load_dotenv()

# Reutiliza tools e agente do cap 5, agora COM memória
tools = [web_search, calculator, get_current_datetime]
llm = init_chat_model("gpt-4.1", temperature=0)
llm_with_tools = llm.bind_tools(tools)


def agent_node(state: MessagesState):
    """O LLM decide: responder ou chamar uma tool."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# Monta o grafo (idêntico ao cap 5)
graph = StateGraph(MessagesState)
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")

# === NOVIDADE: Compila COM checkpointer para memória ===
# MemorySaver salva o state em RAM (dev)
# Em produção: PostgresSaver, SqliteSaver, etc.
checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

# thread_id identifica a conversa - como um "chat ID"
config = {"configurable": {"thread_id": "user-jean-session-1"}}

# Primeira interação
result = app.invoke(
    {"messages": [{"role": "user", 
    "content": "Meu nome é Jean, sou de São José dos Campos/SP"}]},
    config=config,
)

# Segunda interação — MESMO thread_id, o agente LEMBRA!
result = app.invoke(
    {"messages": [{"role": "user", "content": "Qual meu nome e de onde sou?"}]},
    config=config,
)

print(result["messages"][-1].content)
# "Seu nome é Jean e você é de São Paulo."
# O checkpointer salvou o state da primeira interação!