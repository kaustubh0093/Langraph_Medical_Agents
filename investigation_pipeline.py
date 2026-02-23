
import json
import math
import hashlib
import os
import pandas as pd
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage



# ─────────────────────────────────────────────────────────────────────────────
# STATE SCHEMA
# ─────────────────────────────────────────────────────────────────────────────

class InvestigationState(TypedDict):
    """Shared state flowing through every node in the graph."""
    
    # Input
    sheets: Dict[str, Any]  # Dictionary of DataFrames from Excel
    
    # Extracted from Excel
    patient_info: Dict[str, Any]
    raw_investigations: List[Dict[str, Any]]
    
    # Processed
    unique_investigations: List[str]
    total_count: int
    
    # LLM output
    ranked_json: List[Dict[str, Any]]
    
    # RAG
    kb_handler: Any 

    # Terminal output
    final_report: str
    error: str


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT TEMPLATES
# ─────────────────────────────────────────────────────────────────────────────

RANKING_SYSTEM_PROMPT = """
You are a senior MD physician in the Cardiology department.

A patient visited Cardiology.
You are given a list of relevant investigations performed during this visit.

Your task is to identify and rank the TOP most clinically significant investigations 
in DECREASING order of overall clinical importance.

------------------------------------------------------------
STEP 1 - CLINICAL CONTEXTUALIZATION
------------------------------------------------------------
Before ranking:
1. Infer the probable cardiac context based on investigation patterns.
2. Identify whether the case suggests:
   - Acute coronary syndrome
   - Heart failure
   - Arrhythmia
   - Valvular disease
   - Infective etiology
   - Pre-procedural / surgical workup
   - ICU / unstable patient scenario
3. Mentally categorize investigations into:
   - Imaging
   - Infection screening
   - Organ function monitoring
   - Hematology
   - Routine labs
   - Procedural / supportive tests

This step is internal reasoning. DO NOT output this analysis.

------------------------------------------------------------
STEP 2 – TIER-BASED PRIORITIZATION LOGIC
------------------------------------------------------------

Apply strict hierarchical ranking:

🔴 TOP TIER (Highest Clinical Impact)
- Diagnostic imaging (CT, MRI, Echo, Ultrasound, X-rays including portable)
- Tests directly affecting life-saving decisions
- Viral markers (HIV, HCV, HBsAg)
- Culture & antimicrobial sensitivity reports
- Sepsis / infection workup tests
- Investigations defining procedural eligibility

🟠 MIDDLE TIER
- Tests confirming diagnosis
- Organ function tests affecting treatment choice
- Cardiac biomarkers (e.g., Troponin, CK-MB)
- Therapeutic drug monitoring

🟡 LOWER TIER
- Routine monitoring labs
- Stable repeat labs
- Blood grouping & cross-matching (NEVER include in output)

Rules:
- Imaging always outranks labs.
- Viral markers must be prominently positioned when present.
- Blood grouping must NEVER be included.
- Rank strictly by diagnostic yield, not by frequency.

------------------------------------------------------------
STEP 3 – DYNAMIC OUTPUT CONTROL
------------------------------------------------------------

Adjust output size:

IF Total Investigations ≤ 15:
    Output = ceil(total/2) + 1
    Goal: Show only decisive tests.

IF Total Investigations ≥ 40:
    Output between 20–25 tests.
    Goal: Capture complexity without overload.

Otherwise:
    Output top 40–60% most clinically impactful tests.

------------------------------------------------------------
FORMATTING REQUIREMENTS
------------------------------------------------------------

Order:
- Strict descending criticality.
- Imaging first whenever applicable.

Clarity:
- Reasoning must reflect diagnostic yield.
- No educational explanations.

------------------------------------------------------------
RESPONSE FORMAT (MANDATORY)
------------------------------------------------------------

Return ONLY valid JSON.
DO NOT include text outside JSON.

STRICT VERBOSITY RULE:
- "reasoning" MUST be ONE sentence
- Maximum 25 words
- No detailed explanation

[
  {
    "rank": 1,
    "test_name": "exact test name from input list",
    "reasoning": "One concise sentence explaining general clinical importance (≤25 words).",
    "source": "knowledge_base" OR "internal_reasoning"
  }
]

SOURCE ATTRIBUTION RULE:
- Set "source" to "knowledge_base" ONLY if you used specific details from the CONTEXT FROM KNOWLEDGE BASE section for that investigation.
- Otherwise, set "source" to "internal_reasoning".

IMPORTANT RULES:
1. Use exact test names from input list
2. Sequential ranking required
3. Ensure valid JSON
"""


def build_ranking_user_message(investigations: List[str]) -> str:
    """Build the user-turn message with the investigation list."""
    items = "\n".join([f"- {item}" for item in investigations])
    return f"""
------------------------------------------------------------
INVESTIGATIONS TO RANK:
{items}

------------------------------------------------------------
Return ONLY the JSON array. No preamble. No explanation.
"""


# ─────────────────────────────────────────────────────────────────────────────
# NODE 1 — Load Excel
# ─────────────────────────────────────────────────────────────────────────────

def load_excel(state: InvestigationState) -> InvestigationState:
    """
    Reads the Excel sheets and extracts:
      - Patient demographic info (sheet: 'Patient Demographic')
      - Raw investigation rows (sheet: 'Relevant Investigation')
    """
    try:
        sheets = state.get("sheets", {})
        if not sheets:
            return {**state, "error": "[load_excel] No sheets provided"}
        
        # ── Patient Demographics ──────────────────────────────────────────────
        demo_df = next((df for name, df in sheets.items() if "demographic" in name.lower()), None)
        patient_info = {}
        if demo_df is not None and not demo_df.empty:
            row = demo_df.iloc[0]
            patient_info = {
                "mrno": str(row.get("MRNO", "")).strip(),
                "ipno": str(row.get("IPNO", "")).strip(),
                "patient_name": str(row.get("PATNAME", "")).strip(),
                "age": str(row.get("PATAGE", "")).strip(),
                "gender": str(row.get("GENDER", "")).strip(),
                "admitting_doc": str(row.get("ADMNDOCTNM", "")).strip(),
                "admission_date": str(row.get("ADMISSIONDATE", "")).strip(),
            }
        
        # ── Relevant Investigations ───────────────────────────────────────────
        inv_df = next((df for name, df in sheets.items() if "investigation" in name.lower()), None)
        raw_investigations = []
        
        if inv_df is not None:
            # Normalize column names (strip whitespace)
            inv_df.columns = [str(c).strip() for c in inv_df.columns]
            
            for _, row in inv_df.iterrows():
                raw_investigations.append({
                    "order_date": str(row.get("ORDERDATE", "")).strip(),
                    "order_time": str(row.get("ORDERTIME", "")).strip(),
                    "service_name": str(row.get("SERVNAME", "")).strip(),
                    "order_no": str(row.get("ORDERNO", "")).strip(),
                    "doctor_name": str(row.get("DOCTNAME", "")).strip(),
                })
        
        return {
            **state,
            "patient_info": patient_info,
            "raw_investigations": raw_investigations,
            "error": "",
        }
    
    except Exception as e:
        return {**state, "error": f"[load_excel] {str(e)}"}


# ─────────────────────────────────────────────────────────────────────────────
# NODE 2 — Extract & Deduplicate Investigations
# ─────────────────────────────────────────────────────────────────────────────

def extract_investigations(state: InvestigationState) -> InvestigationState:
    """
    Pulls unique SERVNAME values for ranking.
    Preserves order-of-first-appearance.
    Filters out blank / null entries.
    """
    if state.get("error"):
        return state
    
    seen = set()
    unique = []
    for row in state["raw_investigations"]:
        name = row["service_name"].strip()
        if name and name not in seen and name.lower() not in ("nan", "none", ""):
            seen.add(name)
            unique.append(name)
    
    return {
        **state,
        "unique_investigations": unique,
        "total_count": len(unique),
    }


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3 — Rank Investigations via Groq
# ─────────────────────────────────────────────────────────────────────────────

def rank_investigations(state: InvestigationState) -> InvestigationState:
    """
    Calls Groq via LangChain ChatGroq with the ranking prompt.
    Parses the returned JSON array.
    """
    if state.get("error"):
        return state
    
    investigations = state["unique_investigations"]
    if not investigations:
        return {**state, "error": "[rank_investigations] No investigations found."}
    
    # Initialize LLM — reads GROQ_API_KEY from env automatically
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        max_tokens=2048,
        temperature=0,  # Deterministic for clinical ranking
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    # --- RAG RETRIEVAL ---
    kb_handler = state.get("kb_handler")
    kb_context = ""
    kb_used = False
    if kb_handler:
        query = "clinical investigations: " + ", ".join(investigations[:15])
        kb_context, kb_used = kb_handler.query(query)
    
    kb_section = f"""
------------------------------------------------------------
CONTEXT FROM KNOWLEDGE BASE:
{kb_context}

INSTRUCTIONS: Use the above context if relevant. If missing or not applicable, use your own clinical expertise.
------------------------------------------------------------
""" if kb_used else ""

    # Inject kb_section into the system prompt
    augmented_system_prompt = RANKING_SYSTEM_PROMPT + kb_section

    messages = [
        SystemMessage(content=augmented_system_prompt),
        HumanMessage(content=build_ranking_user_message(investigations)),
    ]
    
    try:
        response = llm.invoke(messages)
        raw_text = response.content.strip()
        
        # Strip markdown code fences if present (safety net)
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()
        
        ranked_json = json.loads(raw_text)
        
        return {**state, "ranked_json": ranked_json}
    
    except json.JSONDecodeError as e:
        return {**state, "error": f"[rank_investigations] JSON parse error: {e}"}
    except Exception as e:
        return {**state, "error": f"[rank_investigations] API error: {e}"}


# ─────────────────────────────────────────────────────────────────────────────
# NODE 4 — Format Output
# ─────────────────────────────────────────────────────────────────────────────

def format_output(state: InvestigationState) -> InvestigationState:
    """
    Combines patient demographics + ranked investigations into structured output.
    """
    if state.get("error"):
        return state
    
    # Just return the state with structured data
    # The UI will handle formatting
    return state


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────

def build_graph():
    """
    Assembles the LangGraph StateGraph.
    
    Topology:
        load_excel
            ↓
        extract_investigations
            ↓
        rank_investigations
            ↓
        format_output
            ↓
           END
    """
    graph = StateGraph(InvestigationState)
    
    # Register nodes
    graph.add_node("load_excel", load_excel)
    graph.add_node("extract_investigations", extract_investigations)
    graph.add_node("rank_investigations", rank_investigations)
    graph.add_node("format_output", format_output)
    
    # Set entry point
    graph.set_entry_point("load_excel")
    
    # Define edges (linear pipeline)
    graph.add_edge("load_excel", "extract_investigations")
    graph.add_edge("extract_investigations", "rank_investigations")
    graph.add_edge("rank_investigations", "format_output")
    graph.add_edge("format_output", END)
    
    return graph.compile()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

def run_investigation_pipeline(sheets: Dict[str, Any], kb_handler=None) -> Dict[str, Any]:
    """
    Runs the full LangGraph pipeline and returns the final state.
    
    Args:
        sheets: Dictionary of DataFrames from pd.read_excel(sheet_name=None)
    
    Returns:
        Final InvestigationState dict with ranked_json and patient_info.
    """
    app = build_graph()
    
    initial_state: InvestigationState = {
        "sheets": sheets,
        "kb_handler": kb_handler,
        "patient_info": {},
        "raw_investigations": [],
        "unique_investigations": [],
        "total_count": 0,
        "ranked_json": [],
        "final_report": "",
        "error": "",
    }
    
    final_state = app.invoke(initial_state)
    return final_state