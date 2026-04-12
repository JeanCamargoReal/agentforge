import asyncio
from langgraph.graph import END
from langgraph.types import Command

# 1. Max iterations — evita loops infinitos
MAX_ITERATIONS = 10

def check_iteration_limit(state) -> Command | None:
    """Retorna Command(goto=END) se atingiu o limite, None se ok."""
    if state.get("iteration_count", 0) >= MAX_ITERATIONS:
        return Command(goto=END)
    return None

# 2. Timeout por request

async def invoke_with_timeout(app, input_data, config, timeout=30):
    try:
        return await asyncio.wait_for(
            app.ainvoke(input, config),
            timeout=timeout
        )
    except asyncio.TimeoutError:
        return {"error": "Timeout: agente demorou demais"}

# 3. Budget limit por sessão
MAX_TOKENS_PER_SESSION = 50_000
# Verificado no checkpointer: se total_tokens > MAX, encerra