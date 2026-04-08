from dotenv import load_dotenv
from openai import OpenAI
import json

load_dotenv()

client = OpenAI()
tools_available = {
    "calcular": lambda expr: str(eval(expr)),
    "buscar": lambda q: f"Resultado simulado para: {q}",
}

def agent_loop(query: str, max_steps: int = 5) -> str:
    """O loop ReAct: Thought → Action → Observation → repete."""
    
    system = """Você é um agente. Para cada pergunta:
1. THOUGHT: raciocine sobre o que precisa fazer
2. ACTION: escolha uma tool (calcular ou buscar) com formato JSON:
   {"tool": "nome", "input": "argumento"}
3. Se já tiver informação suficiente, responda diretamente sem ACTION.

Tools disponíveis: calcular(expressão), buscar(query)"""
    
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": query},
    ]
    
    for step in range(max_steps):
        # O LLM raciocina e decide
        response = client.chat.completions.create(
            model="gpt-4.1", temperature=0, messages=messages
        )
        answer = response.choices[0].message.content
        messages.append({"role": "assistant", "content": answer})
        
        print(f"Step {step+1}: {answer[:100]}...")
        
        # Tenta extrair uma ACTION do texto
        if '{"tool"' in answer:
            try:
                # Parseia o JSON da action
                start = answer.index("{")
                end = answer.index("}") + 1
                action = json.loads(answer[start:end])
                
                # Executa a tool
                tool_fn = tools_available[action["tool"]]
                observation = tool_fn(action["input"])
                
                # Retorna o resultado ao LLM como "observação"
                messages.append({
                    "role": "user",
                    "content": f"OBSERVATION: {observation}"
                })
                print(f"  → Tool: {action['tool']}({action['input']}) = {observation}")
            except:
                return answer  # Se parsing falha, é a resposta final
        else:
            return answer  # Sem action = resposta final
    
    return "Limite de steps atingido."

# Roda o agente!
result = agent_loop("Quanto é 15% de 3500? E busque notícias sobre IA em 2025.")
print(f"\nResposta final: {result}")

# Output esperado:
# Step 1: THOUGHT: Preciso calcular 15% de 3500...
#   → Tool: calcular(3500 * 0.15) = 525.0
# Step 2: THOUGHT: Agora preciso buscar notícias...
#   → Tool: buscar(notícias IA 2025) = Resultado simulado...
# Step 3: 15% de 3500 é R$525. Sobre IA em 2025...