
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

# Load environment variables
load_dotenv()

# 1. Define the state
class pipelinestate(TypedDict):
    raw_input: str
    edited_text: str
    script_text: str
    final_output: str


# 2. Initialize the LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_retries=2
)


# 3. Create the editor node
def editor_node(state: pipelinestate) -> dict:
    """Stage 1: Cleans grammar and refines tone."""

    prompt = (
        "You are an expert copyeditor. Clean up the following raw text. "
        "Fix grammatical errors, spelling mistakes, and improve flow "
        "while keeping the core message intact. Return only edited text.\n\n"
        f"Text:\n{state['raw_input']}"
    )

    response = llm.invoke(prompt)

    return {"edited_text": response.content.strip()}


# 4. Create the scriptwriter node
def scriptwriter_node(state: pipelinestate) -> dict:
    """Stage 2: Converts text into an engaging video script."""

    print("\n--- [Stage 2] Executing Scriptwriter Node ---")

    prompt = (
        "You are a charismatic YouTube content creator. "
        "Transform this text into an engaging, punchy, conversational "
        "video script hook. Return only the script content.\n\n"
        f"Edited Text:\n{state['edited_text']}"
    )

    response = llm.invoke(prompt)

    return {"script_text": response.content.strip()}


# 5. Create the translator node
def translator_node(state: pipelinestate) -> dict:
    """Stage 3: Translates the script into natural Hinglish."""

    print("\n--- [Stage 3] Executing Hinglish Translator Node ---")

    prompt = (
        "You are an expert content localizer for the Indian market. "
        "Convert this script into natural, flowing Hinglish. "
        "Alternate comfortably between Hindi and English. "
        "Keep the energy high. Return only the final Hinglish text.\n\n"
        f"Script:\n{state['script_text']}"
    )

    response = llm.invoke(prompt)

    return {"final_output": response.content.strip()}


# 6. Create the graph
graph = StateGraph(pipelinestate)

# 7. Add nodes
graph.add_node("editor", editor_node)
graph.add_node("scriptwriter", scriptwriter_node)
graph.add_node("translator", translator_node)


# 8. Add sequential edges
graph.add_edge(START, "editor")
graph.add_edge("editor", "scriptwriter")
graph.add_edge("scriptwriter", "translator")
graph.add_edge("translator", END)


# 9. Compile the graph
app = graph.compile()


# 10. Execute the graph
result = app.invoke({
    "raw_input": (
        "AI agents are the future of tech. "
        "They can think, plan, and act on their own. "
        "LangGraph helps you build these agents with proper control and memory."
    )
})


# 11. Display final output
print("\nYour final result:\n")
print(result["final_output"])
