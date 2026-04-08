from dotenv import load_dotenv
load_dotenv()

import os

# Verifica API keys
assert os.getenv("OPENAI_API_KEY"), "❌ OPENAI_API_KEY não encontrada no .env"
print("✅ OPENAI_API_KEY configurada")

# Verifica pacotes
import openai, langchain, langgraph, pydantic\

print(f"✅ openai {openai.__version__}")
print(f"✅ langchain {langchain.__version__}")
# print(f"✅ langgraph {langgraph.version}")
print(f"✅ pydantic {pydantic.__version__}")

# Testa chamada real à API
from openai import OpenAI
client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4.1-mini",  # Mini é mais barato para teste
    messages=[{"role": "user", "content": "Diga apenas: setup ok"}],
    max_tokens=10,
)
print(f"✅ API funcionando: {response.choices[0].message.content}")
print(f"\n🚀 Tudo pronto! Pode começar o Capítulo 1.")