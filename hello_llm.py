# SEMPRE as primeiras 2 linhas de todo arquivo .py do projeto:
from dotenv import load_dotenv
load_dotenv()  # Carrega OPENAI_API_KEY do arquivo .env

from openai import OpenAI

# Cria o client. A API key vem da variável de ambiente OPENAI_API_KEY.
# Nunca coloque a key direto no código!
client = OpenAI()

# Faz a chamada ao LLM.
# - model: qual LLM usar (GPT-4.1 é o mais capaz da OpenAI em 2025-26)
# - messages: o contexto completo que o LLM vai "ver"
# - temperature: 0 para agentes (determinístico)
response = client.chat.completions.create(
    model="gpt-4.1",
    temperature=0,
    messages=[
        {"role": "system", "content": "Você é um assistente de pesquisa conciso."},
        {"role": "user", "content": "O que é Agentic AI em 2 frases?"}
    ]
)

# O resultado está em response.choices[0].message.content
print(response.choices[0].message.content)

# Vamos ver quanto custou:
usage = response.usage
print(f"Input: {usage.prompt_tokens} tokens")
print(f"Output: {usage.completion_tokens} tokens")