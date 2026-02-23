import json
import os
from typing import List, Dict, Any, TypedDict
from langchain_groq import ChatGroq


# State definition
class AgentState(TypedDict):
    sheets: Dict[str, Any] # Dictionary of DataFrames
    patient_context: Dict[str, Any]
    demographics: str
    investigations: str
    medications: List[str]
    medication_metadata: List[Dict[str, Any]] # To store MTRLCODE etc.
    categorized_items: List[Dict[str, Any]]
    clinical_context: Dict[str, Any]
    ranked_results: List[Dict[str, Any]]
    final_output: Dict[str, Any]

class ExcelParserAgent:
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        sheets = state.get("sheets", {})
        if not sheets:
            return {"medications": [], "demographics": "", "investigations": "", "medication_metadata": []}
        
        demographics = ""
        investigations = ""
        medications = []
        medication_metadata = []
        
        # 1. Patient Demographic
        demo_df = next((df for name, df in sheets.items() if "demographic" in name.lower()), None)
        if demo_df is not None:
            demographics = demo_df.to_string(index=False)
            
        # 2. Relevant Investigation
        inv_df = next((df for name, df in sheets.items() if "investigation" in name.lower()), None)
        if inv_df is not None:
            investigations = inv_df.to_string(index=False)
            
        # 3. Treatment Given (Medications)
        treat_df = next((df for name, df in sheets.items() if "treatment" in name.lower()), None)
        if treat_df is not None:
            # Look for MTRLNAME and MTRLCODE
            name_col = next((c for c in treat_df.columns if "mtrlname" in str(c).lower()), None)
            code_col = next((c for c in treat_df.columns if "mtrlcode" in str(c).lower()), None)
            
            if name_col:
                for idx, row in treat_df.iterrows():
                    med_name = str(row[name_col]).strip()
                    if med_name and med_name.lower() != 'nan':
                        medications.append(med_name)
                        medication_metadata.append({
                            "medicine_name": med_name,
                            "mtrlcode": str(row[code_col]) if code_col and str(row[code_col]).lower() != 'nan' else ""
                        })

        return {
            "medications": medications, 
            "demographics": demographics,
            "investigations": investigations,
            "medication_metadata": medication_metadata
        }

class ClassificationAgent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY")
        )

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        medications = state.get("medications", [])
        metadata = {m['medicine_name'].lower(): m['mtrlcode'] for m in state.get('medication_metadata', [])}
        to_triage = medications
        categorized_items = []
        
        if to_triage:
            # Prompt 1: INITIAL TRIAGE & CATEGORIZATION
            triage_prompt = f"""You are a medical triage specialist with expertise in pharmacology and medical supplies.

TASK: Perform initial rapid categorization of each item to determine if it requires 
detailed pharmaceutical analysis.

TRIAGE CATEGORIES:
A. PHARMACEUTICAL/THERAPEUTIC - Requires detailed analysis in Step 2
   - Any medication (oral, injectable, topical with systemic effect)
   - IV solutions and fluids
   - Blood products
   - Therapeutic interventions (physiotherapy, oxygen therapy)
   - Medical implants/devices providing active treatment
   - Contrast agents, diagnostic/therapeutic solutions
   
B. CONSUMABLE/SUPPLY - Can be marked irrelevant immediately
   - Disposable medical supplies (syringes, needles, catheters, tubes)
   - Surgical consumables (gloves, masks, gowns, drapes)
   - Dressings, bandages, gauze, tapes
   - Collection devices (specimen containers, urine bags)
   - Basic hygiene items (non-therapeutic mouthwash, soap)
   - Diluents without therapeutic intent (WFI for reconstitution only)
   
C. AMBIGUOUS - Flag for clinical context review
   - Items that could be therapeutic OR supply depending on context
   - Items with unclear medical significance
   - Combination packages that mix therapeutic and supply items

ITEMS TO TRIAGE:
{json.dumps(to_triage)}

RESPONSE FORMAT (STEP 1):
Return ONLY a valid JSON array:
[
  {{
    "item": "exact item name",
    "triage_category": "pharmaceutical_therapeutic" OR "consumable_supply" OR "ambiguous",
    "initial_assessment": "Brief reason for categorization (1 sentence)",
    "requires_detailed_analysis": true OR false
  }}
]

CRITICAL RULES:
- Be conservative: if uncertain, mark as "ambiguous" 
- Items marked "pharmaceutical_therapeutic" or "ambiguous" will proceed to Step 2
- Items marked "consumable_supply" are immediately classified as IRRELEVANT
- Focus on WHAT the item is, not HOW it's used
"""
            try:
                triage_response = self.llm.invoke(triage_prompt)
                triaged = self._parse_json(triage_response.content)
                to_analyze = [t['item'] for t in triaged if t.get('requires_detailed_analysis')]
                
                if to_analyze:
                    # Prompt 2: DEEP MEDICAL ANALYSIS & FINAL CLASSIFICATION
                    patient_context = f"Demographics: {state.get('demographics')}, Investigations: {state.get('investigations')}"
                    deep_prompt = f"""You are a senior clinical pharmacologist and medical expert with comprehensive knowledge 
of pharmacotherapy, medical treatments, and therapeutic interventions.

TASK: Perform detailed pharmaceutical analysis on items flagged from Step 1 and provide 
final classification with precise subcategorization.

INPUT DATA:
- Items marked "pharmaceutical_therapeutic" or "ambiguous" from Step 1
- Patient context (if available): {patient_context}

CLASSIFICATION FRAMEWORK:
1. RELEVANT MEDICATIONS - Therapeutic Items
   Subcategory: MEDICINAL (Pharmaceutical Drugs)
   Subcategory: IV FLUIDS
   Subcategory: NON-MEDICINAL
   Subcategory: IMPLANTS
   Subcategory: SURGICAL

2. IRRELEVANT (NON-RELEVANT)
   - Subcategory: ALWAYS null

RESPONSE FORMAT (STEP 2 - FINAL):
Return ONLY a valid JSON array:
[
  {{
    "item": "exact item name",
    "category": "relevant" OR "irrelevant",
    "subcategory": "Medicinal" OR "IV Fluids" OR "Non-Medicinal" OR "Implants" OR "Surgical" OR null,
    "drug_class": "specific pharmacological class (for Medicinal only)" OR null,
    "reasoning": "Detailed medical explanation with drug class, indication, and therapeutic role (1-2 sentences)"
  }}
]
"""
                    deep_response = self.llm.invoke(deep_prompt)
                    deep_results = self._parse_json(deep_response.content)
                    
                    for res in deep_results:
                        res['source'] = 'llm_eval'
                        res['necessity'] = 'necessary' if res.get('category') == 'relevant' else 'not_necessary'
                        res['medicine_name'] = res.get('item')
                        res['mtrlcode'] = metadata.get(res.get('item', '').lower(), "")
                        categorized_items.append(res)
                
                # Add irrelevant items from triage
                for t in triaged:
                    if not t.get('requires_detailed_analysis'):
                        categorized_items.append({
                            "item": t['item'],
                            "medicine_name": t['item'],
                            "mtrlcode": metadata.get(t.get('item', '').lower(), ""),
                            "category": "irrelevant",
                            "necessity": "not_necessary",
                            "source": "llm_eval",
                            "reasoning": t.get('initial_assessment')
                        })
            except Exception as e:
                print(f"Classification Evaluation Error: {e}")

        return {"categorized_items": categorized_items}

    def _parse_json(self, content):
        content = content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        return json.loads(content)

class RankingAgent:
    def __init__(self, kb_handler=None):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY")
        )
        self.kb_handler = kb_handler

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        categorized = state.get("categorized_items", [])
        relevant_meds = [m for m in categorized if m.get('category') == 'relevant']
        
        if not relevant_meds:
            return {"ranked_results": [], "clinical_context": {}}

        patient_context = f"Demographics: {state.get('demographics')}, Investigations: {state.get('investigations')}"
        
        # --- RAG RETRIEVAL ---
        kb_context = ""
        kb_used = False
        if self.kb_handler:
            query = f"medications: {', '.join([m.get('item', m.get('medicine_name', '')) for m in relevant_meds[:10]])} patient: {state.get('demographics', '')[:200]}"
            kb_context, kb_used = self.kb_handler.query(query)

        kb_section = f"""
CONTEXT FROM KNOWLEDGE BASE:
{kb_context}

INSTRUCTIONS: Use the above context if relevant and specific. If the information is missing or not applicable, rely entirely on your own clinical reasoning.
""" if kb_used else ""

        # Prompt 1: CLINICAL CONTEXT SYNTHESIS
        context_prompt = f"""You are a senior clinical Doctor (MD).
A patient visited the Cardiology department.
TASK: Analyze the patient context to determine the clinical severity and treatment priorities.

PATIENT CONTEXT:
{patient_context}



{kb_section}
RESPONSE FORMAT (STEP 1):
Return ONLY valid JSON:
{{
  "primary_diagnosis": "",
  "acute_component": true/false,
  "icu_required": true/false,
  "iv_management_required": true/false,
  "clinical_priority_focus": "emergency stabilization OR acute cardiac management OR maintenance care",
  "complexity_tier": 1/2/3/4,
  "recommended_output_size": number
}}
"""
        context_res = self.llm.invoke(context_prompt)
        clinical_ctx = self._parse_json(context_res.content)

        # Prompt 2: MEDICATION STRATIFICATION
        med_list = [m.get('item', m.get('medicine_name')) for m in relevant_meds]
        strat_prompt = f"""You are a clinical cardiologist.
TASK: Stratify medications based strictly on clinical urgency and relevance to THIS patient.

INPUT:
- Patient Profile (Step 1): {json.dumps(clinical_ctx)}
- Relevant Medications: {json.dumps(med_list)}



{kb_section}
STRATIFICATION RULES:
TIER 1 — Life-Saving / Emergency Management
TIER 2 — Core Disease-Specific Cardiac Therapy
TIER 3 — Supportive / Adjunct Therapy

RESPONSE FORMAT (STEP 2):
{{
  "tier_1": [ {{"medication": "", "justification": ""}} ],
  "tier_2": [ {{"medication": "", "justification": ""}} ],
  "tier_3": [ {{"medication": "", "justification": ""}} ]
}}
"""
        strat_res = self.llm.invoke(strat_prompt)
        stratified = self._parse_json(strat_res.content)

        # Prompt 3: FINAL RANKING & CLINICAL NARRATIVE CONSTRUCTION
        final_prompt = f"""You are preparing a ranked medication summary for physician continuity of care.

INPUT:
- Step 1 profile: {json.dumps(clinical_ctx)}
- Step 2 tiered medications: {json.dumps(stratified)}
- Recommended output size: {clinical_ctx.get('recommended_output_size', 15)}



{kb_section}
RANKING LOGIC:
1. Include ALL Tier 1 medications first.
2. Then include Tier 2 medications targeting primary diagnosis.
3. Then include remaining Tier 2 medications.
4. Fill remaining slots with Tier 3 medications by importance.
5. Maintain decreasing order of:
   - Immediate survival impact
   - Direct cardiac relevance
   - Acute outcome impact
   - Long-term mortality benefit
   - Symptom control

STRICT RULES:
- All IV emergency drugs must appear in first half.
- Use exact medication names.
- Do not include medications not in input.
- Respect output size from Step 1.
- Make sure to not add NS INJ

RESPONSE FORMAT (FINAL OUTPUT):
Return ONLY valid JSON array:
[
  {{
    "rank": 1,
    "medication": "exact medication name",
    "tier": "Tier 1 OR Tier 2 OR Tier 3",
    "reasoning": "One patient-specific sentence <=25 words.",
    "source": "knowledge_base" OR "internal_reasoning"
  }}
]

SOURCE ATTRIBUTION RULE:
- Set "source" to "knowledge_base" ONLY if you used specific details from the CONTEXT FROM KNOWLEDGE BASE section for that medication.
- Otherwise, set "source" to "internal_reasoning".

STRICT VERBOSITY:
- One sentence only.
- <=25 words.
- Must reference patient-specific condition.
- No general pharmacology explanations.
"""
        final_res = self.llm.invoke(final_prompt)
        ranked_results = self._parse_json(final_res.content)

        return {"ranked_results": ranked_results, "clinical_context": clinical_ctx}

    def _parse_json(self, content):
        content = content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        return json.loads(content)

class FinalAssemblerAgent:
    def __call__(self, state: AgentState) -> Dict[str, Any]:
        ranked = state.get("ranked_results", [])
        categorized = state.get("categorized_items", [])
        
        # 1. Complete Classification Results
        full_classification = []
        for m in categorized:
            full_classification.append({
                "MTRLNAME": m.get('medicine_name', m.get('item')),
                "MTRLCODE": m.get('mtrlcode', ""),
                "category": m.get('category'),
                "subcategory": m.get('subcategory'),
                "reasoning": m.get('reasoning')
            })

        # 2. Detailed Categorization (grouped by subcategory)
        detailed = {}
        relevant_items = [m for m in categorized if m.get('category') == 'relevant']
        for m in relevant_items:
            sub = m.get('subcategory', 'Other')
            if sub not in detailed:
                detailed[sub] = []
            detailed[sub].append({
                "MTRLNAME": m.get('medicine_name', m.get('item')),
                "MTRLCODE": m.get('mtrlcode', ""),
                "reasoning": m.get('reasoning')
            })

        # 3. Top Medications
        top_meds = []
        for r in ranked:
            # Find original to get MTRLCODE
            orig = next((m for m in categorized if m.get('medicine_name', '').lower() == r['medication'].lower()), {})
            top_meds.append({
                "Rank": r.get('rank'),
                "Medication": r.get('medication'),
                "MTRLCODE": orig.get('mtrlcode', ""),
                "Clinical Significance": r.get('reasoning'),
                "source": r.get('source', 'internal_reasoning')
            })

        # Summary Stats
        total = len(categorized)
        relevant = len(relevant_items)
        irrelevant = total - relevant
        
        final_output = {
            "summary": {
                "total": total,
                "relevant": relevant,
                "irrelevant": irrelevant,
                "relevant_percent": round((relevant/total * 100), 1) if total > 0 else 0,
                "irrelevant_percent": round((irrelevant/total * 100), 1) if total > 0 else 0
            },
            "full_classification": full_classification,
            "detailed_categorization": detailed,
            "top_medications": top_meds,
            "clinical_context": state.get("clinical_context", {})
        }
        
        return {"final_output": final_output}