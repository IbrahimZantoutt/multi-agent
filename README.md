# Multi Agent

A multi-agent software development system that coordinates 10 specialist AI agents to handle complex development tasks. You describe what you want to build, the orchestrator asks clarifying questions, generates an execution plan, gets your approval, then dispatches the right agents — sequentially or in parallel — and synthesizes a final report.

Runs locally using [Ollama](https://ollama.com).

---

## How It Works

```
You describe a task
        ↓
Orchestrator asks clarifying questions (Discovery)
        ↓
Orchestrator generates a structured execution plan (Planning)
        ↓
You review and approve the plan (Approval)
        ↓
Specialist agents execute their tasks (Execution)
        ↓
Orchestrator synthesizes all outputs into a final report (Synthesis)
```

---

## The 10 Specialist Agents

| Agent | Responsibilities |
|---|---|
| **Architect** | System design, architecture diagrams (Mermaid), API contracts |
| **Backend** | Server code, databases, APIs, business logic |
| **Frontend** | UI components, responsive design, state management |
| **Code Analyst** | Code review, refactoring suggestions, quality checks |
| **UI Designer** | UI/UX design specs, component definitions, design system |
| **DevOps** | CI/CD pipelines, Docker, deployment, infrastructure |
| **QA Testing** | Test plans, automation scripts, edge case analysis |
| **Security** | Security review, auth design, OWASP checks, encryption |
| **Integration** | Third-party APIs, webhooks, data sync |
| **Legacy Analyst** | Modernization strategy, backwards compatibility |

Each agent has its own focused system prompt and a specialized set of tools.

---

## Supported Task Types

`greenfield` `feature_addition` `bug_fix` `ui_modernization` `legacy_modernization` `api_development` `database_migration` `performance_optimization` `security_audit` `cicd_setup` `third_party_integration` `data_pipeline` `cli_tool` `query`

---

## Shared Tool Library

Agents share a set of tools for analysis and generation:

- Architecture diagram templates (Mermaid)
- CSS analyzer (specificity issues, unused variables)
- Accessibility checker (WCAG 2.1)
- Database schema designer
- API spec generator
- Test template generator
- Security audit checklist
- File tree builder

---

## Tech Stack

- **LLM:** Ollama (local)
- **Backend:** Python, FastAPI
- **Frontend:** HTML + vanilla JS, Server-Sent Events (SSE) for real-time streaming
- **Design Integration:** Pencil MCP (UI Designer agent)

---

## Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed and running

```bash
ollama pull qwen2.5-coder:7b
```

### Setup

```bash
git clone https://github.com/IbrahimZantoutt/multi-agent.git
cd multi-agent
pip install -r requirements.txt
```

### Run

```bash
python ui.py
```

Open [http://localhost:8000](http://localhost:8000), describe your task, and follow the orchestrator through the planning and execution flow.

---

## Project Structure

```
├── orchestrator.py      # Main orchestration logic (discovery → plan → execute → synthesize)
├── llm.py               # Ollama wrapper
├── context.py           # ProjectContext — shared state across all agents
├── tools.py             # Shared tool implementations
├── ui.py                # FastAPI server and streaming frontend
└── agents/
    ├── architect.py
    ├── backend.py
    ├── frontend.py
    ├── code_analyst.py
    ├── ui_designer.py
    ├── devops.py
    ├── qa_testing.py
    ├── security.py
    ├── integration.py
    └── legacy_analyst.py
```
