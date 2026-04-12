from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from tools import web_search, calculator # Cap 4
from rag_tool import rag_search
from agentforge.state import AgentForgeState

load_dotenv

llm = init_chat_model("gpt-4.1", temperature=0)

# ===== RESEARCH AGENT =====
def researcher_node(state: AgentForgeState):
    """Pesquisa informações relevantes."""
    system = """Você é um pesquisador. Busque dados factuais.
    Use web_search para informações atuais e rag_search para docs internos."""
    response = llm.bind_tools([web_search, rag_search]).invoke(
        [{"role": "system", "content": system}] + state["messages"]
    )

    return {"messages": [response], "research_data": response.content}

# ===== ANALYSIS AGENT =====
def analyst_node(state: AgentForgeState):
    """Analisa os dados coletados pelo researcher."""
    system = f"""Você é um analista. Baseado nos dados abaixo,
identifique insights e calcule métricas.
DADOS: {state.get('research_data', 'Nenhum dado')}"""
    response = llm.bind_tools([calculator]).invoke(
        [{"role": "system", "content": system}] + state["messages"]
    )
    return {"messages": [response], "analysis_result": response.content}

# ===== WRITER AGENT =====
def writer_node(state: AgentForgeState):
    """Produz o relatório final."""
    system = f"""Você é um redator técnico. Produza um relatório claro.
PESQUISA: {state.get('research_data', '')}
ANÁLISE: {state.get('analysis_result', '')}
Formato: Resumo + Detalhes + Conclusão."""
    response = llm.invoke(
        [{"role": "system", "content": system}] + state["messages"]
    )
    return {"messages": [response], "draft": response.content}