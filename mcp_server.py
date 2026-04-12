from mcp.server.fastmcp import FastMCP
import sqlite3

# Cria o MCP Server
mcp = FastMCP("AgentForge Database")

# Expõe uma tool via MCP - qualquer agente MCP-compliant pode usá-la
@mcp.tool()
def query_tasks(status: str = "all") -> str:
    """Consulta tarefas no banco de dados do AgentForge.
    
    Args:
        status: Filtro de status ('pending', 'completed', 'all')
    """
    conn = sqlite3.connect("agentforge.db")

    if status == "all":
        rows = conn.execute("SELECT * FROM tasks").fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM tasks WHERE status = ?", (status,)
        ).fetchall()
    
    conn.close()

    return f"Found {len(rows)} tasks: {rows[:5]}"

# Expõe um Resource (dados para contexto, não ação)
@mcp.resource("tasks://schema")
def get_schema() -> str:
    """Retorna o schema do banco de dados."""
    return "tasks(id, title, status, priority, created_at)"

# Roda o server
if __name__ == "__main__":
    mcp.run()