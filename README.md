# 🧪 LangGraph Medical Agents: Test Name Extractor & Ranker

A powerful AI-driven medical data processing pipeline built with **LangGraph**, **Streamlit**, and **Groq**. This application extracts, classifies, and ranks medications and clinical investigations from medical Excel files using advanced clinical reasoning and RAG (Retrieval-Augmented Generation).

## 🚀 Features

- **Multi-Agent Orchestration**: Uses LangGraph to coordinate specialized agents for parsing, classifying, and ranking.
- **Automated Extraction**: Pulls patient demographics, investigations, and medications from complex Excel sheets.
- **Clinical Classification**: Categorizes items into pharmaceutical, therapeutic, and supply categories with deep medical reasoning.
- **Urgency-Based Ranking**: Prioritizes investigations and medications based on clinical severity and diagnostic yield.
- **RAG Integration**: Enhances AI reasoning with a medical knowledge base (JSON-based) using FAISS and HuggingFace embeddings.
- **Interactive UI**: Clean, professional Streamlit interface for file uploading and result visualization.

## 🛠️ Tech Stack

- **Orchestration**: LangGraph
- **LLM**: Groq (Llama-3 models)
- **Frontend**: Streamlit
- **Data Handling**: Pandas, OpenPyXL
- **Vector DB/RAG**: FAISS, LangChain, HuggingFace Embeddings
- **Environment**: Python-dotenv

## 📋 Prerequisites

- Python 3.9+
- A Groq API Key

## ⚙️ Setup Instructions

1. **Clone the Repository**
   ```bash
   git clone https://github.com/kaustubh0093/Langraph_Medical_Agents.git
   cd Langraph_Medical_Agents
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

## 🖥️ Usage

1. **Start the Streamlit Application**
   ```bash
   streamlit run main.py
   ```

2. **Process Files**
   - Upload medical Excel files (XLS/XLSX).
   - (Optional) Toggle the **Knowledge Base** and upload a custom medical JSON reference.
   - Click **Start Processing** to run the agentic pipeline.
   - Download the clinical reports in JSON or CSV format.

## 📂 Project Structure

- `main.py`: Streamlit entry point and UI logic.
- `agents.py`: Definition of specialized AI agents.
- `workflow.py`: LangGraph state machine definition.
- `investigation_pipeline.py`: Specialized pipeline for ranking clinical investigations.
- `knowledge_base.py`: RAG handler for processing and querying the knowledge base.
- `utils.py`: Pipeline execution helpers.
- `knowledgebase.json`: Default medical reference data.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
