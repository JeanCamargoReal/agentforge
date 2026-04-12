from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

# === INDEXAÇÃO (feita 1 vez) ===

# 1. Carrega documentos
docs = WebBaseLoader("https://blog.dsacademy.com.br/langgraph-para-construcao-de-agentes-de-ia-arquitetura-orquestracao-e-casos-de-uso/").load()

# 2. Divide em chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,       # ~500 tokens por chunk
    chunk_overlap=50,     # 50 tokens de overlap entre chunks
)
chunks = splitter.split_documents(docs)

# 3. Cria embeddings e armazena no ChromaDB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory="./chroma_db"
)

# === RETRIEVAL (a cada query) ===

# 4. Busca os chunks mais relevantes para a query
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
relevant_chunks = retriever.invoke("Como funciona LangGraph?")

# 5. Monta o prompt com os chunks como contexto
context = "\n\n".join([doc.page_content for doc in relevant_chunks])
prompt = f"""Baseado no contexto abaixo, responda a pergunta.

Contexto:
{context}

Pergunta: Como funciona LangGraph?"""

# 6. Gera a resposta com o LLM
llm = init_chat_model("gpt-4.1", temperature=0)
response = llm.invoke(prompt)

# print(response)