from typing import Literal
from pydantic import BaseModel
from langgraph.types import Command
from agentforge.state import AgentForgeState
from agentforge.workers import llm  # Reutiliza o LLM


class Router(BaseModel):
    reasoning: str
    next: Literal["researcher", "analyst", "writer", "FINISH"]


SUPERVISOR_PROMPT = """Você é o supervisor do AgentForge.
EQUIPE: researcher (busca), analyst (calcula), writer (redige)
REGRAS:
1. Query nova → researcher primeiro
2. Tem research_data mas não analysis → analyst
3. Tem pesquisa + análise → writer
4. Writer produziu draft → FINISH"""

MAX_ITERATIONS = 5

def supervisor_node(state: AgentForgeState) -> Command:
    count = state.get("iteration_count", 0)

    if count >= MAX_ITERATIONS:
        return Command(goto="__end__", update={"iteration_count": count + 1})
    
    response = llm.with_structured_output(Router).invoke(
        [{"role": "system", "content": SUPERVISOR_PROMPT}] + state["messages"]
    )

    print(f"  🧭 Supervisor → {response.next} ({response.reasoning})")
    
    goto = "__end__" if response.next == "FINISH" else response.next
    
    return Command(goto=goto, update={"iteration_count": count + 1})