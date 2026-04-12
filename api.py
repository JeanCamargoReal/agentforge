from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json

# Importa o grafo REAL do AgentForge (cap 9 + 15 + 16)
from agentforge_final import build_agentforge


load_dotenv()


app = FastAPI(title="AgentForge API")
agent_graph = (
    build_agentforge()
)  # O grafo completo: guards + supervisor + workers + reflection


class QueryRequest(BaseModel):
    message: str
    thread_id: str = "default"


# Endpoint com streaming — respostas parciais em tempo real
@app.post("/query")
async def query_agent(req: QueryRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    input_msg = {
        "messages": [{"role": "user", "content": req.message}],
        "iteration_count": 0,
    }

    async def stream_response():
        async for event in agent_graph.astream_events(input_msg, config, version="v2"):
            if event["event"] == "on_chat_model_stream":
                token = event["data"]["chunk"].content
                if token:
                    yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream_response(), media_type="text/event-stream")


# Health check — essencial para monitoramento
@app.get("/health")
async def health():
    return {"status": "ok"}
