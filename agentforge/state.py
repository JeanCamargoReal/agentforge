from typing import Annotated, TypedDict, Literal
from langgraph.graph import add_messages
from langchain_core.messages import AnyMessage


class AgentForgeState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages] # acumula
    research_data: str      # resarcher escreve (override)
    analysis_result: str    # analyst escreve (override)
    draft: str              # writer escreve (override)
    iteration_count: int    # controle de loops