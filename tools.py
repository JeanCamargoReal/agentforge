from langchain_core.tools import tool
from datetime import datetime
import asyncio


# @tool transforma um função Python numa tool que o LLM pode chamar.
# A docstring vira uma DESCRIÇÃO que o LLM usa para decidir quando usá-la.
# Por isso, a docstring precisa ser clara e decritiva!

@tool
def web_search(query: str) -> str:
    """Busca informações atualizadas na internet.
    Use quando precisar de dados recentes ou informações que
    podem ter mudado desde o treinamento do modelo.

    Args:
        query: A consulta de busca em linguagem natural.
    """
    # Em produção: usaria Tavily, Serper, ou outro search API
    # Por enquanto, simlamos:
    return f"Resultados para '{query}': [simulado para desenvolvimento]"

@tool
def calculator(expression: str) -> str:
    """Calcula expressões matemáticas.
    Use para qualquer cálculo numérico: aritmética, porcentagens,
    conversões, etc.
    
    Args:
        expression: A expressão matemática (ex: "150 * 1.15")
    """
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Erro no cálculo: {e}"

@tool
def get_current_datetime() -> str:
    """Retorna a data e hora atuais.
    Use quando o usuário perguntar sobre datas, horários,
    ou quando precisar de timestamp para contexto.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Lista de tools que serão passadas ao LLM
tools = [web_search, calculator, get_current_datetime]

# Cada tool automaticamente gera um JSON Schema que o LLM recebe:
# {"name": "web_search", "description": "Busca informações...", 
#  "parameters": {"query": {"type": "string"}}}