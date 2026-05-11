"""
UI Designer Agent — generates prompts for Claude Code to create Pencil designs
and collects the thorough design specification via a UI textarea.

HOW IT WORKS
────────────
1. Orchestrator calls generate_design_preview() before showing the plan.
2. This module writes design_request.json (the brief) and checks if design.pen exists.
3. It builds a prompt for the user to paste into Claude Code:
   - If .pen exists  → prompt tells Claude Code to open it and write a thorough spec
   - If .pen missing → prompt tells Claude Code to read design_request.json, create
     the Pencil design, AND write a thorough spec
4. The prompt + a textarea are shown in the web UI via SSE events.
5. The user pastes Claude Code's spec output into the textarea and submits.
6. The orchestrator receives the spec text and attaches it to the plan.
7. After approval, export_design_spec() saves it as design_spec.md for agents.

NO IPC polling, NO Anthropic SDK calls, NO screenshots.

RETURN SHAPE  (generate_design_preview)
───────────────────────────────────────
{
    "type":        "pending_input" | "spec",
    "file_path":   str | None,      # path to .pen if it exists
    "pen_exists":  bool,
    "spec":        str | None,       # filled after user submits textarea
    "spec_path":   str | None,       # set after export_design_spec()
    "description": str,
    "prompt":      str,              # the prompt to paste into Claude Code
    "request_file": str,             # path to design_request.json
}
"""
import json
import os

# ── Output directory (relative to project cwd, created on demand) ─────────────
_DESIGN_SUBDIR = os.path.join("project_context", "ui_design")

# ── The thorough spec requirements included in every prompt ───────────────────
_SPEC_REQUIREMENTS = """\
After completing the design (or after analyzing the existing design), output a
THOROUGH and COMPLETE design specification as text. This spec must be detailed
enough that a frontend developer can implement the entire UI without seeing the
.pen file. Include ALL of the following:

1. DESIGN OVERVIEW — visual identity, mood, key design principles
2. COLOR PALETTE — every color used with hex values, organized as:
   - Primary, secondary, accent colors
   - Neutral scale (backgrounds, surfaces, borders, text)
   - Semantic colors (success, warning, error, info)
   - CSS custom properties in a :root block
3. TYPOGRAPHY — font families with fallbacks, complete type scale:
   - For each level (h1-h6, body-lg, body, body-sm, caption):
     font-size, font-weight, line-height, letter-spacing
4. SPACING & LAYOUT — base unit, spacing scale, grid system,
   breakpoints, max container width
5. SCREEN-BY-SCREEN LAYOUTS — for EACH screen/page:
   - Screen name and purpose
   - Full component hierarchy as nested list with:
     component name, dimensions, colors, padding, margin, gap,
     flex/grid direction, border-radius, shadows
   - Content descriptions for text, icons, images
6. COMPONENT SPECIFICATIONS — for each reusable component:
   - Default, hover, active, disabled, focus, error states
   - Colors, padding, border-radius, font styles, shadows per state
   - Size variants if applicable (sm, md, lg)
7. RESPONSIVE BEHAVIOR — what changes at each breakpoint,
   mobile-first approach, touch target sizes
8. SHADOWS & EFFECTS — shadow scale, border-radius scale,
   transitions/animations with duration and easing
9. CSS CUSTOM PROPERTIES SUMMARY — complete :root block ready to copy

Output ONLY the design specification text. No code fences around the whole thing.
Make it thorough — this is the ONLY reference other developers will have."""


# ─────────────────────────────────────────────────────────────────────────────
# Design brief builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_design_brief(task: str, plan: dict) -> str:
    """Build a rich design brief from the task and plan."""
    lines = ["# Design Request Brief", ""]

    project_name = plan.get("project_name", "").strip()
    if project_name:
        lines.append(f"PROJECT NAME: {project_name}")
    lines.append(f"TASK SUMMARY: {plan.get('task_summary', task)}")

    app_description = plan.get("app_description", "").strip()
    if app_description:
        lines += ["", "APP DESCRIPTION:", f"  {app_description}"]

    ui_vibe = plan.get("ui_vibe", "").strip()
    if ui_vibe:
        lines += ["", "UI VIBE / AESTHETIC:", f"  {ui_vibe}"]

    lines += [
        "",
        f"TASK TYPE:   {plan.get('task_type', 'unknown')}",
        f"TECH STACK:  {plan.get('tech_detected', 'unknown')}",
        f"COMPLEXITY:  {plan.get('complexity', 'unknown')}",
    ]

    lines += ["", "ORIGINAL TASK:", f"  {task}"]

    user_answers = {
        q: a for q, a in plan.get("user_answers", {}).items()
        if not q.startswith("__tweak_")
    }
    if user_answers:
        lines += ["", "USER REQUIREMENTS (from pre-planning discovery):"]
        for q, a in user_answers.items():
            lines.append(f"  Q: {q}")
            lines.append(f"  A: {a}")

    lines += ["", "EXECUTION PLAN OVERVIEW:"]
    for phase in plan.get("phases", []):
        phase_name = phase.get("name", phase.get("id", ""))
        lines.append(f"  Phase: {phase_name}")
        for agent in phase.get("agents", []):
            lines.append(f"    [{agent.get('id', '')}] {agent.get('task', '')}")

    frontend_tasks = [
        a.get("task", "")
        for phase in plan.get("phases", [])
        for a in phase.get("agents", [])
        if a.get("id") == "frontend"
    ]
    if frontend_tasks:
        lines += ["", "FRONTEND / UI TASKS — DESIGN THESE SCREENS/COMPONENTS:"]
        for ft in frontend_tasks:
            lines.append(f"  - {ft}")

    assumptions = plan.get("assumptions", [])
    if assumptions:
        lines += ["", "ASSUMPTIONS:"]
        for a in assumptions:
            lines.append(f"  - {a}")

    key_files = plan.get("key_files", [])
    if key_files:
        lines += ["", "KEY FILES TO BE CREATED OR MODIFIED:"]
        for kf in key_files:
            lines.append(f"  - {kf}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builders
# ─────────────────────────────────────────────────────────────────────────────

def _build_prompt_new_design(request_file: str, pen_path: str) -> str:
    """Prompt for when no .pen file exists — create design + write spec."""
    return f"""\
Create a Pencil UI design for the multi-agent project.

1. Read the full design brief from:
   {request_file}

2. Use Pencil MCP tools to create the design:
   a. Call mcp__pencil__get_style_guide_tags, then mcp__pencil__get_style_guide
   b. Call mcp__pencil__get_guidelines (topic: landing-page or design-system)
   c. Call mcp__pencil__open_document with filePathOrTemplate="new"
   d. Call mcp__pencil__batch_design to build complete, realistic screens
   e. Save the .pen file to: {pen_path}

3. {_SPEC_REQUIREMENTS}"""


def _build_prompt_existing_pen(pen_path: str) -> str:
    """Prompt for when .pen file already exists — just analyze and write spec."""
    return f"""\
A Pencil design file already exists at:
  {pen_path}

Open it and analyze the complete design, then write a thorough specification.

Steps:
1. Call mcp__pencil__open_document with filePathOrTemplate="{pen_path}"
2. Call mcp__pencil__batch_get to list all top-level nodes
3. Read through every screen, component, and style in the design
4. {_SPEC_REQUIREMENTS}"""


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_design_preview(task: str, plan: dict, cwd: str, on_event=None) -> dict:
    """
    Prepare the design prompt and emit SSE event for the UI to show.

    - Writes design_request.json with the brief
    - Checks if design.pen exists
    - Builds appropriate prompt
    - Emits 'design_spec_needed' SSE event with the prompt
    - Returns a result dict with type='pending_input' (spec filled later)
    """
    def emit(ev_type, **kw):
        if on_event:
            on_event({"type": ev_type, "agent": "ui_designer",
                      "agent_name": "UI Designer", "agent_color": "#b066ff", **kw})

    emit("agent_start")

    output_dir = os.path.join(cwd, _DESIGN_SUBDIR)
    os.makedirs(output_dir, exist_ok=True)

    request_file = os.path.join(output_dir, "design_request.json").replace("\\", "/")
    pen_path     = os.path.join(output_dir, "design.pen").replace("\\", "/")
    pen_exists   = os.path.exists(pen_path)

    # Always write the design brief (useful even for existing .pen analysis)
    design_brief = _build_design_brief(task, plan)
    try:
        request_data = {
            "design_brief": design_brief,
            "pen_path": pen_path,
            "pen_exists": pen_exists,
        }
        with open(request_file, "w", encoding="utf-8") as f:
            json.dump(request_data, f, indent=2)
    except Exception as e:
        emit("agent_tool_result", text=f"Could not write request file: {e}")

    # Build prompt based on whether .pen exists
    if pen_exists:
        prompt = _build_prompt_existing_pen(pen_path)
        emit("agent_step", n=1,
             label="Existing design.pen found — generating spec-only prompt")
    else:
        prompt = _build_prompt_new_design(request_file, pen_path)
        emit("agent_step", n=1,
             label="No existing design — generating full design + spec prompt")

    # Emit SSE event so the UI shows the prompt + textarea
    emit("design_spec_needed",
         prompt=prompt,
         pen_exists=pen_exists,
         pen_path=pen_path,
         request_file=request_file)

    emit("agent_done", output="Design prompt ready — waiting for spec input.")

    return {
        "type":         "pending_input",
        "file_path":    pen_path if pen_exists else None,
        "pen_exists":   pen_exists,
        "spec":         None,  # filled when user submits textarea
        "spec_path":    None,
        "description":  "Waiting for design specification from Claude Code.",
        "prompt":       prompt,
        "request_file": request_file,
    }


def receive_design_spec(spec_text: str, plan: dict) -> dict:
    """
    Called when the user submits the design spec via the textarea.
    Updates the plan's design_preview with the actual spec.
    """
    preview = plan.get("design_preview", {})
    preview["type"] = "spec"
    preview["spec"] = spec_text
    preview["description"] = "Design specification received from Claude Code output."
    plan["design_preview"] = preview
    return preview


# ─────────────────────────────────────────────────────────────────────────────
# PASS 2 — Spec export  (called AFTER user approves the plan)
# ─────────────────────────────────────────────────────────────────────────────

def export_design_spec(
    preview_result: dict,
    plan: dict,
    cwd: str,
    on_event=None,
) -> str | None:
    """
    Write design_spec.md so the frontend agent can implement from it.
    Returns absolute path to design_spec.md, or None.
    """
    def emit(ev_type, **kw):
        if on_event:
            on_event({"type": ev_type, "agent": "ui_designer",
                      "agent_name": "UI Designer", "agent_color": "#b066ff", **kw})

    spec_text = (
        preview_result.get("spec")
        or preview_result.get("description", "")
    )

    if spec_text:
        path = _write_text_spec_to_file(spec_text, cwd, plan)
        if path:
            emit("agent_done", output=f"Design spec saved → {path}")
        return path

    return None


def _write_text_spec_to_file(spec_text: str, cwd: str, plan: dict) -> str | None:
    """Write the spec to design_spec.md."""
    output_dir = os.path.join(cwd, _DESIGN_SUBDIR)
    os.makedirs(output_dir, exist_ok=True)
    spec_path = os.path.join(output_dir, "design_spec.md")
    try:
        with open(spec_path, "w", encoding="utf-8") as f:
            f.write("# UI Design Specification\n\n")
            f.write(f"**Task:** {plan.get('task_summary', '')}\n")
            f.write(f"**Tech:** {plan.get('tech_detected', '')}\n\n---\n\n")
            f.write(spec_text)
        return spec_path
    except Exception:
        return None


# ── task_type gates ───────────────────────────────────────────────────────────

_ALWAYS_DESIGN_TYPES = {
    "greenfield",
    "ui_modernization",
}

_NEVER_DESIGN_TYPES = {
    "bug_fix",
    "performance_optimization",
    "security_audit",
    "database_migration",
    "cicd_setup",
    "data_pipeline",
    "cli_tool",
    "query",
}

_NEW_UI_SIGNALS = {
    "new page", "new screen", "new view", "new layout", "new interface",
    "new component", "new section", "new panel", "new portal", "new modal",
    "new form", "new wizard", "new flow", "new dashboard", "new app",
    "landing page", "dashboard", "homepage", "home page", "sign up", "signup",
    "login page", "onboarding", "profile page", "settings page", "admin panel",
    "redesign", "from scratch", "build ui", "create ui", "design ui",
    "new frontend", "new website", "web app", "web application",
    "full page", "complete ui", "entire ui", "whole ui",
}

_MINOR_CHANGE_SIGNALS = {
    "fix", "bug", "typo", "alignment", "spacing fix", "padding",
    "update text", "change text", "update copy", "update label",
    "adjust", "tweak", "minor", "small", "quick fix", "correct",
    "css fix", "style fix", "remove class", "add class",
    "existing page", "existing component", "existing form",
    "color change", "font change", "icon change",
}


def plan_needs_ui(plan: dict) -> bool:
    """
    Return True only when the plan warrants a full UI design preview.

    Rules (evaluated in order — first match wins):
    1. task_type in _NEVER_DESIGN_TYPES          → False
    2. complexity == "simple"                    → False
    3. No frontend agent in any phase            → False
    4. task_type in _ALWAYS_DESIGN_TYPES         → True
    5. Scan frontend task text for signals
    6. feature_addition + medium/complex         → True
    7. Everything else                           → False
    """
    task_type  = plan.get("task_type", "")
    complexity = plan.get("complexity", "")

    if task_type in _NEVER_DESIGN_TYPES:
        return False
    if complexity == "simple":
        return False

    frontend_tasks = [
        a.get("task", "").lower()
        for phase in plan.get("phases", [])
        for a in phase.get("agents", [])
        if a.get("id") == "frontend"
    ]
    if not frontend_tasks:
        return False

    if task_type in _ALWAYS_DESIGN_TYPES:
        return True

    combined    = " ".join(frontend_tasks) + " " + plan.get("task_summary", "").lower()
    new_ui_hits = sum(1 for kw in _NEW_UI_SIGNALS       if kw in combined)
    minor_hits  = sum(1 for kw in _MINOR_CHANGE_SIGNALS if kw in combined)

    if new_ui_hits > 0 and new_ui_hits >= minor_hits:
        return True
    if minor_hits >= 2 and minor_hits > new_ui_hits:
        return False

    if task_type == "feature_addition" and complexity in ("medium", "complex"):
        return True

    return False
