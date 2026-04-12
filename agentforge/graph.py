from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from agentforge.state import AgentForgeState
from agentforge.workers import researcher_node, analyst_node, writer_node
from agentforge.supervisor import supervisor_node

load_dotenv()

graph = StateGraph(AgentForgeState)
graph.add_node("supervisor", supervisor_node)
graph.add_node("researcher", researcher_node)
graph.add_node("analyst", analyst_node)
graph.add_node("writer", writer_node)

graph.add_edge(START, "supervisor")
graph.add_edge("researcher", "supervisor")  # volta ao supervisor
graph.add_edge("analyst", "supervisor")
graph.add_edge("writer", "supervisor")

app = graph.compile(checkpointer=MemorySaver())

# ===== RODA! =====
result = app.invoke(
    {"messages": [{"role": "user", "content": "Analise o mercado de Agentic AI"}],
     "iteration_count": 0},
    config={"configurable": {"thread_id": "demo-1"}}
)
# Trace: Supervisor→researcher→Supervisor→analyst→Supervisor→writer→FINISH
print(result["draft"])