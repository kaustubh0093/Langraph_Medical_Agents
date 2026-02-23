from langgraph.graph import StateGraph, END
from agents import (
    AgentState, 
    ExcelParserAgent, 
    ClassificationAgent,
    RankingAgent,
    FinalAssemblerAgent
)

def create_workflow(kb_handler=None):
    workflow = StateGraph(AgentState)

    # Initialize agents
    parser = ExcelParserAgent()
    classifier = ClassificationAgent()
    ranker = RankingAgent(kb_handler=kb_handler)
    assembler = FinalAssemblerAgent()

    # Add nodes
    workflow.add_node("excel_parser", parser)
    workflow.add_node("classification", classifier)
    workflow.add_node("ranking", ranker)
    workflow.add_node("final_assembler", assembler)

    # Define edges
    workflow.set_entry_point("excel_parser")
    workflow.add_edge("excel_parser", "classification")
    workflow.add_edge("classification", "ranking")
    workflow.add_edge("ranking", "final_assembler")
    workflow.add_edge("final_assembler", END)

    return workflow.compile()


