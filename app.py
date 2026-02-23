import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
import pandas as pd
import json
import io
import time
from utils import run_pipeline
from investigation_pipeline import run_investigation_pipeline
from knowledge_base import KnowledgeBaseHandler

def get_source_icon(source):
    if source == "knowledge_base":
        return "📚 KB"
    return "🧠 AI"

st.set_page_config(
    page_title="Test Name Extractor & Ranker",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for "Rich Aesthetics" as per screenshots
st.markdown("""
    <style>
    .main {
        background-color: #ffffff;
        color: #31333F;
    }
    [data-testid="stSidebar"] {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        border: none;
    }
    .stButton>button:hover {
        background-color: #ff3333;
        color: white;
    }
    .file-box {
        border: 1px solid #e0e0e0;
        padding: 10px;
        border-radius: 5px;
        margin-bottom: 10px;
    }
    .metric-box {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        text-align: center;
    }
    h1, h2, h3 {
        font-family: "Source Sans Pro", sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

# --- HEADER ---
st.title("🧪 Test Name Extractor & Ranker")
st.caption("Upload Excel files to extract and rank unique test names from 'Relevant Investigation' sheet")

# --- 1. CONFIGURATION ---
st.markdown("### 1. Most Relevant Configuration")
st.caption("Select Ranking Mode: ⓘ")
rank_mode = st.radio(
    "Select Ranking Mode:",
    ["Ranking with Investigations Sheet"],
    index=0,
    label_visibility="collapsed"
)

st.markdown("---")

st.markdown("### 1.5 Knowledge Base")
use_kb = st.toggle("Enable Medical Knowledge Base (RAG)", value=True, help="When enabled, the AI will use the uploaded or default knowledge base to enhance its clinical reasoning.")

kb_file = st.file_uploader(
    "Upload Knowledge Base JSON (Overrides Default)",
    type=["json"],
    help="Upload a custom JSON file. If empty, the system looks for 'knowledgebase.json' in the project folder."
)

DEFAULT_KB_PATH = "knowledgebase.json"

# Logic for Knowledge Base Handler
if use_kb:
    # Scenario A: User uploaded a file (Override)
    if kb_file is not None:
        if 'kb_handler' not in st.session_state or st.session_state.get('kb_file_name') != kb_file.name:
            with st.spinner("Building custom knowledge base index..."):
                handler = KnowledgeBaseHandler()
                success = handler.process_json(kb_file.read())
                if success:
                    st.session_state['kb_handler'] = handler
                    st.session_state['kb_file_name'] = kb_file.name
                    st.success(f"✅ Custom KB active: {kb_file.name}")
                else:
                    st.error("Failed to process uploaded file.")
    
    # Scenario B: No upload, check for default file
    elif os.path.exists(DEFAULT_KB_PATH):
        if 'kb_handler' not in st.session_state or st.session_state.get('kb_file_name') != DEFAULT_KB_PATH:
            with st.spinner("Auto-loading default knowledge base..."):
                with open(DEFAULT_KB_PATH, "rb") as f:
                    handler = KnowledgeBaseHandler()
                    success = handler.process_json(f.read())
                    if success:
                        st.session_state['kb_handler'] = handler
                        st.session_state['kb_file_name'] = DEFAULT_KB_PATH
                        st.info(f"📁 Using default knowledge base: {DEFAULT_KB_PATH}")
                    else:
                        st.error("Failed to load default knowledge base.")
    
    # Scenario C: No KB found anywhere
    else:
        if 'kb_handler' in st.session_state:
            del st.session_state['kb_handler']
            del st.session_state['kb_file_name']
        st.warning("No knowledge base found. Please upload a JSON file or place 'knowledgebase.json' in the root directory.")

else:
    # KB is toggled OFF
    if 'kb_handler' in st.session_state:
        del st.session_state['kb_handler']
        del st.session_state['kb_file_name']
    st.info("💡 Knowledge Base is disabled. AI will use internal reasoning only.")

st.markdown("---")

# --- 2. UPLOAD ---
st.markdown("### 2. Upload Files")

uploaded_files = st.file_uploader(
    "Upload Investigation Excel Files", 
    type=["xlsx", "xls"], 
    accept_multiple_files=True,
    help="Limit 200MB per file • XLSX, XLS"
)

# --- FILE LIST & PROCESSING ---
if uploaded_files:
    st.write(f"📁 {len(uploaded_files)} file(s) uploaded")
    
    # Process Button
    if st.button("🚀 Start Processing"):
        st.session_state['processed'] = True
        st.session_state['processing_data'] = {}
        
        progress_bar = st.progress(0)
        st.markdown("### 🔄 Processing Files")
        
        for i, uploaded_file in enumerate(uploaded_files):
            try:
                with st.expander(f"📄 File: {uploaded_file.name}", expanded=True):
                    # Read all sheets
                    sheets = pd.read_excel(uploaded_file, sheet_name=None)
                    
                    # 1. Extraction Status
                    inv_df = next((df for name, df in sheets.items() if "investigation" in name.lower()), None)
                    raw_count = len(inv_df) if inv_df is not None else 0
                    st.write(f"**Found {raw_count} unique tests**")
                    
                    with st.expander("📋 View All Extracted Tests", expanded=False):
                        if inv_df is not None:
                            st.table(inv_df[[next(c for c in inv_df.columns if "servname" in c.lower())]].drop_duplicates().head(20))
                        else:
                            st.warning("No tests found.")

                    # 2. Ranking Status
                    with st.status("Ranking top investigations...", expanded=True) as status:
                        kb_handler = st.session_state.get('kb_handler', None)
                        inv_result = run_investigation_pipeline(sheets, kb_handler=kb_handler)
                        med_result = run_pipeline(sheets, kb_handler=kb_handler)
                        status.update(label="✅ Ranking complete!", state="complete", expanded=False)
                    
                    # Store results
                    st.session_state['processing_data'][uploaded_file.name] = {
                        "investigations": inv_result,
                        "medications": med_result
                    }
                
                progress_bar.progress((i + 1) / len(uploaded_files))
                
            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {e}")
        
        time.sleep(1) # Visual pause
        progress_bar.empty()
        st.rerun()

# --- 3. RESULTS DISPLAY ---
if st.session_state.get('processed') and uploaded_files:
    st.markdown("### 🔄 Processing Files")
    
    # Simple Legend
    st.info("💡 **Source Legend:** 📚 **KB** = Knowledge Base Used | 🧠 **AI** = LLM Internal Reasoning")
    
    for uploaded_file in uploaded_files:
        if uploaded_file.name in st.session_state.get('processing_data', {}):
            data = st.session_state['processing_data'][uploaded_file.name]
            inv_data = data.get("investigations", {})
            med_data = data.get("medications", {})
            
            with st.expander(f"📄 File: {uploaded_file.name}", expanded=True):
                
                # --- EXTRACTED TESTS (Raw List) ---
                total_tests = inv_data.get('total_count', 0)
                unique_tests = inv_data.get('unique_investigations', [])
                
                st.write(f"**Found {total_tests} unique tests**")
                
                with st.expander("📋 View All Extracted Tests", expanded=False):
                    if unique_tests:
                        # Create a numbered dataframe for display
                        df_tests = pd.DataFrame(unique_tests, columns=["Test Name"])
                        st.table(df_tests)
                    else:
                        st.warning("No tests found in 'Relevant Investigation' sheet.")

                # --- INVESTIGATION RANKING ---
                st.markdown("#### Top Investigations by Clinical Significance")
                
                ranked_inv = inv_data.get('ranked_json', [])
                if ranked_inv:
                    df_ranked = pd.DataFrame(ranked_inv)
                    # Apply source icons
                    df_ranked['source_icon'] = df_ranked['source'].apply(get_source_icon)
                    
                    # Reorder columns for better view
                    cols = ['rank', 'test_name', 'source_icon', 'reasoning']
                    df_ranked = df_ranked[[c for c in cols if c in df_ranked.columns]]
                    df_ranked.columns = ['Rank', 'Test Name', 'Source', 'Clinical Significance & Reasoning']
                    
                    st.table(df_ranked)
                    
                    # Downloads
                    c1, c2 = st.columns(2)
                    with c1:
                        st.download_button(
                            "📥 Download JSON", 
                            data=json.dumps(ranked_inv, indent=2),
                            file_name=f"investigations_{uploaded_file.name}.json",
                            mime="application/json",
                            key=f"json_{uploaded_file.name}"
                        )
                    with c2:
                         st.download_button(
                            "📥 Download CSV", 
                            data=df_ranked.to_csv(index=False),
                            file_name=f"investigations_{uploaded_file.name}.csv",
                            mime="text/csv",
                            key=f"csv_{uploaded_file.name}"
                        )
                else:
                    st.info("No ranked investigations available.")

             
                


