from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv


# Importa as tools que criamos no capítulo 4!
# Reutilizamos — não reescrevemos.
from tools import web_search, calculator, get_current_datetime

load_dotenv() 

tools = [web_search, calculator, get_current_datetime]

# 1. Inicializa o LLM e conecta as tools
llm = init_chat_model("gpt-4.1", temperature=0)
llm_with_tools = llm.bind_tools(tools)  # tools do capítulo 4

# 2. Define o node principal: chama o LLM
def agent_node(state: MessagesState):
    """O LLM recebe as mensagens e decide: responder ou chamar uma tool."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# 3. Constrói o grafo
graph = StateGraph(MessagesState)

# Adiciona nodes
graph.add_node("agent", agent_node)            # O LLM raciocina
graph.add_node("tools", ToolNode(tools))       # Executa tools chamadas

# Adiciona edges
graph.add_edge(START, "agent")                # Começa pelo agent
graph.add_conditional_edges(
    "agent",
    tools_condition,   # Se o LLM chamou tool → "tools", senão → END
)
graph.add_edge("tools", "agent")              # Após tool, volta ao agent (loop!)

# 4. Compila o grafo — agora é executável
app = graph.compile()

# 5. Executa!
result = app.invoke({
    "messages": [{"role": "user", "content": "Qual a raiz quadrada de 144?"}]
})

# O agente: 1) recebe a query → 2) decide chamar calculator("144**0.5")
# → 3) ToolNode executa → 4) agent recebe "12.0" → 5) formula resposta
print(result["messages"][-1].content)
# "A raiz quadrada de 144 é 12."

# LangGraph gera visualização Mermaid do grafo
# Essencial para debug: ver os nodes, edges e fluxos visualmente

print(app.get_graph().draw_mermaid())
# Output:
# %%{init: {'flowchart': {'curve': 'linear'}}}%%
# graph TD;
#   __start__ --> agent;
#   agent -.-> tools;
#   agent -.-> __end__;
#   tools --> agent;

# Ou salve como PNG (requer graphviz instalado):
# app.get_graph().draw_mermaid_png(output_file_path="graph.png")

# Em Jupyter notebooks, o grafo renderiza inline:
# from IPython.display import Image
# Image(app.get_graph().draw_mermaid_png())