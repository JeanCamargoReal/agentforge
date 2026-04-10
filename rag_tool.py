from langchain_core.tools import tool

# vector criado no pipeline acima (persiste no disco)
from rag_pipeline import vectorstore

@tool
def rag_search(query: str) -> str:
    """Busca informações nos documentos internos da AgentForge.
    Use quando a pergunta é sobre dados internos, documentação,
    relatórios ou conhecimento específico da organização
    
    Args:
        query: A pergunta em linguagem natural.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(query)

    if not docs:
        return "Nenhum documento relevante encontrado."
    
    # Retorna os chunks mais relevantes como texto
    context = "\n--\n".join([doc.page_content for doc in docs])
    return f"Documentos encontrados ({len(docs)}): \n{context}"

# Agora o researcher_agent do cap 9 usa:
# researcher_tools = [web_search, rag_search]
# O LLM decide: preciso de dados internos? → rag_search
#                preciso de dados atuais?  → web_search