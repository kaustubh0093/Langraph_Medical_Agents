from typing import Dict, Any
from workflow import create_workflow

def run_pipeline(sheets: Dict[str, Any], kb_handler=None):
    """
    Runs the medical evaluation pipeline with multi-sheet data.
    """
    initial_state = {
        "sheets": sheets,
        "medications": [],
        "medication_metadata": [],
        "demographics": "",
        "investigations": "",
        "patient_context": {},
        "categorized_items": [],
        "clinical_context": {},
        "ranked_results": [],
        "final_output": {}
    }
    
    app = create_workflow(kb_handler=kb_handler)
    result = app.invoke(initial_state)
    return result["final_output"]
