import os
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

# ---------------- Page setup (must be the first Streamlit call) ----------------
st.set_page_config(
    page_title="College Assistant",
    page_icon="🎓",
    layout="centered",
)

# ---------------- Step 1 - Building the RAG retrievers ----------------

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embeddings = load_embeddings()

@st.cache_resource(show_spinner="Reading PDFs...")
def build_retriver(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800,
                                              chunk_overlap=100)

    chunks = splitter.split_documents(document)

    vectorstore = FAISS.from_documents(chunks, embeddings)

    return vectorstore.as_retriever(search_kwargs={"k": 4})

acedemic_retriever = build_retriver("academics_handbook.pdf")
fee_retriever = build_retriver("fee_structure.pdf")

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.4
)

# ---------------- Step 2 - State ----------------

class State(TypedDict):
    programme: str
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str

# ---------------- Step 3 - Nodes generation ----------------

def classifier_node(state: State) -> dict:
    """Look at the latest user message and decide which path to take."""

    last_message = state['messages'][-1].content

    prompt = (
        "Classify the following student query into exactly one category: "
        "'academic', 'fee', or 'general'.\n\n"
        "Use 'academic' for questions about attendance, exams, grading, credits, "
        "promotion, course structure, summer training, or degree requirements.\n"
        "Use 'fee' for questions about tuition, payment, refund, late charges, "
        "scholarships, or any money-related topic.\n"
        "Use 'general' for greetings, casual talk, or anything not related to "
        "the college rules or fee.\n\n"
        f"Query: {last_message}\n\n"
        "Return only one word: academic, fee, or general."
    )

    response = llm.invoke(prompt)
    category = response.content.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "fee" in category:
        category = "fee"
    else:
        category = "general"

    return {"query_type": category}

def academic_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the academics handbook."""
    query = state["messages"][-1].content
    docs = acedemic_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}

def fee_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the fee structure PDF."""
    query = state["messages"][-1].content
    docs = fee_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}


def general_node(state: State) -> dict:
    """Answers directly using the LLM's own knowledge, no retrieval needed."""
    return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}


def response_node(state: State) -> dict:
    """Generates the final answer, personalized using the student's programme."""
    query = state["messages"][-1].content
    programme = state.get("programme", "Unknown")
    context = state["retrieved_context"]

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
            f"You are a friendly college assistant talking to a {programme} student. "
            f"Answer this question using your own general knowledge:\n\n{query}"
        )
    else:
        prompt = (
            f"You are a college assistant helping a {programme} student. "
            f"Use the following context from the official college documents to answer "
            f"the question accurately. If the context mentions specific figures for "
            f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Give a clear, friendly, and precise answer."
        )

    response = llm.invoke(prompt)
    return {"messages": [("ai", response.content.strip())]}


# ---------------- Step 4 - router function ----------------

def route_query(state: State):
    if state['query_type'] == 'academic':
        return "academic_rag"
    elif state['query_type'] == "fee":
        return "fee_rag"
    else:
        return "general"


# ---------------- Step 5 - Building the graph ----------------

graph = StateGraph(State)

graph.add_node("classifier", classifier_node)
graph.add_node("academic_rag", academic_rag_node)
graph.add_node("fee_rag", fee_rag_node)
graph.add_node("general", general_node)
graph.add_node("response", response_node)

# edges

graph.add_edge(START, "classifier")

graph.add_conditional_edges(
    "classifier", route_query
)

graph.add_edge("academic_rag", "response")
graph.add_edge("fee_rag", "response")
graph.add_edge("general", "response")

graph.add_edge("response", END)

app = graph.compile()

# ---------------- Step 6 - Streamlit UI ----------------

# Small bit of custom styling
st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .sub-title {
        text-align: center;
        color: gray;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }
    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        color: white;
    }
    .tag-academic { background-color: #4f46e5; }
    .tag-fee { background-color: #059669; }
    .tag-general { background-color: #6b7280; }
    </style>
    """,
    unsafe_allow_html=True,
)

programme_map = {
    "BCA": "BCA",
    "BBA": "BBA",
    "B.Com (H)": "B.Com (H)",
}

# ----- Sidebar -----
with st.sidebar:
    st.header("🎓 Student Profile")
    student_programme = st.radio(
        "Which programme are you in?",
        list(programme_map.keys()),
    )

    st.divider()
    st.subheader("💡 Try asking")
    st.markdown(
        "- What is the minimum attendance required?\n"
        "- What is the late fee charge?\n"
        "- What is the refund policy?\n"
        "- How does promotion to the next semester work?"
    )

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

# ----- Header -----
st.markdown('<p class="main-title">🎓 College Assistant</p>', unsafe_allow_html=True)
st.markdown(
    f'<p class="sub-title">Ask about academics, fees or anything else — you are set as a <b>{student_programme}</b> student</p>',
    unsafe_allow_html=True,
)

# ----- Chat history -----
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Greeting when chat is empty
if not st.session_state.chat_history:
    with st.chat_message("assistant", avatar="🎓"):
        st.write(
            f"Hi! I'm your college assistant. Ask me anything about the "
            f"academics handbook or the fee structure for {student_programme}."
        )

# Show old messages
for msg in st.session_state.chat_history:
    avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
    with st.chat_message(msg["role"], avatar=avatar):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("category"):
            st.markdown(
                f'<span class="tag tag-{msg["category"]}">{msg["category"].upper()}</span>',
                unsafe_allow_html=True,
            )

# ----- Input box -----
user_query = st.chat_input("Type your question here...")

if user_query:
    # show user message
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.write(user_query)

    # get answer from your LangGraph app
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Thinking..."):
            try:
                result = app.invoke({
                    "programme": student_programme,
                    "messages": [("human", user_query)]
                })
                answer = result['messages'][-1].content
                category = result.get("query_type", "general")
            except Exception as e:
                answer = f"Sorry, something went wrong: {e}"
                category = None

        st.write(answer)
        if category:
            st.markdown(
                f'<span class="tag tag-{category}">{category.upper()}</span>',
                unsafe_allow_html=True,
            )

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
        "category": category,
    })