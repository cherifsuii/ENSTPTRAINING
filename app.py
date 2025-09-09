import streamlit as st
import time
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# --- CONFIGURATION ---
DB_FAISS_PATH = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Note: The user needs to have Ollama running with a model, e.g., 'gemma:2b'
# You can pull a model with: `ollama pull gemma:2b`
LLM_MODEL = "gemma:2b"
APP_TITLE = "ENSTP AI Academic Advisor"

# --- HELPER FUNCTIONS & CACHING ---

@st.cache_resource
def load_llm():
    """Loads the Ollama LLM."""
    try:
        llm = Ollama(model=LLM_MODEL, temperature=0.3)
        # Check if the model is available
        llm.invoke("Hi")
        return llm
    except Exception as e:
        st.error(f"Failed to connect to Ollama or model '{LLM_MODEL}'. Please ensure Ollama is running and the model is available. Error: {e}")
        return None

@st.cache_resource
def load_qa_chain():
    """Loads the RAG chain for question answering."""
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
        db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        retriever = db.as_retriever(search_kwargs={"k": 3}) # Retrieve top 3 chunks

        llm = load_llm()
        if llm is None:
            return None

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
        )
        return qa_chain
    except Exception as e:
        st.error(f"Failed to load the RAG chain. Make sure the 'faiss_index' directory exists. Error: {e}")
        return None

def run_query(chain, query):
    """Runs a query through the RAG chain and returns the response."""
    if not chain:
        return "The Question-Answering system is not available.", []

    # Add a more specific instruction to the LLM
    prompted_query = (
        "Based on the provided context about the ENSTP majors (DMS and DIB), "
        f"answer the following question: '{query}'. "
        "Answer in a clear and helpful manner."
    )

    try:
        result = chain.invoke({"query": prompted_query})
        return result.get("result", "No answer found."), result.get("source_documents", [])
    except Exception as e:
        return f"An error occurred: {e}", []

# --- "PSYCHOLOGICAL TEST" ---
def run_aptitude_quiz():
    st.subheader("Which Major Fits You Best?")
    st.markdown("Answer these questions to get a recommendation.")

    questions = {
        "q1": {
            "question": "How do you prefer to solve problems?",
            "options": {
                "A": "By breaking them down into small, detailed components and analyzing each part precisely. (DMS-favored)",
                "B": "By looking at the big picture and understanding how different systems and parts connect and interact. (DIB-favored)"
            },
            "weight": {"A": "DMS", "B": "DIB"}
        },
        "q2": {
            "question": "What kind of projects excite you more?",
            "options": {
                "A": "Designing a complex, earthquake-resistant skyscraper or a long-span bridge. (DMS-favored)",
                "B": "Planning an entire city's transportation network or designing a new airport. (DIB-favored)"
            },
            "weight": {"A": "DMS", "B": "DIB"}
        },
        "q3": {
            "question": "Which subject sounds more interesting to you?",
            "options": {
                "A": "Advanced Materials Science and Structural Optimization. (DMS-favored)",
                "B": "Transportation Economics and Infrastructure Planning. (DIB-favored)"
            },
            "weight": {"A": "DMS", "B": "DIB"}
        },
        "q4": {
            "question": "In your work, do you value more:",
            "options": {
                "A": "Precision, accuracy, and deep technical knowledge in a specific area. (DMS-favored)",
                "B": "Integration, coordination, and managing large-scale systems. (DIB-favored)"
            },
            "weight": {"A": "DMS", "B": "DIB"}
        }
    }

    answers = {}
    for key, value in questions.items():
        answers[key] = st.radio(value["question"], options=list(value["options"].keys()), format_func=lambda x: value["options"][x], key=key)

    if st.button("Get Recommendation"):
        dms_score = 0
        dib_score = 0
        for key, ans in answers.items():
            if questions[key]["weight"][ans] == "DMS":
                dms_score += 1
            else:
                dib_score += 1

        st.markdown("---")
        st.subheader("Your Recommendation:")
        if dms_score > dib_score:
            st.success("You seem to have a strong inclination towards **DMS (Materials and Structures)**.")
            st.markdown("""
            This suggests you enjoy **detailed analysis, mathematical precision, and understanding the physical behavior of structures.** You are likely suited for careers in structural design, materials science, and earthquake engineering. Your strengths align with designing complex and safe structures.
            """)
        elif dib_score > dms_score:
            st.success("You seem to have a strong inclination towards **DIB (Basic Infrastructure)**.")
            st.markdown("""
            This suggests you enjoy **systems thinking, planning, and integrating multiple disciplines.** You are likely suited for careers in transportation planning, infrastructure management, and urban systems design. Your strengths align with managing and optimizing large-scale networks.
            """)
        else:
            st.info("You show a balanced interest in both **DMS and DIB**.")
            st.markdown("""
            This is great! It means you have a versatile skill set. You might enjoy roles that bridge both fields, such as a project manager on a large infrastructure project who needs to understand both the structural details and the overall system integration. Consider exploring the optional tracks in both departments to find your niche.
            """)

# --- STREAMLIT APP ---
def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.markdown("Welcome! This AI is here to help you understand the differences between the DMS and DIB majors at ENSTP. Ask any question or take the aptitude quiz below.")

    # Load the QA chain
    qa_chain = load_qa_chain()

    # Create two tabs
    tab1, tab2 = st.tabs(["❓ AI Q&A Chatbot", "🧭 Aptitude Quiz"])

    with tab1:
        st.header("Ask the AI a Question")

        if qa_chain is None:
            st.warning("The AI Chatbot is currently unavailable. Please check the error messages above.")
        else:
            query = st.text_input("Enter your question about ENSTP majors:", placeholder="e.g., What are the career options for DIB?")
            if query:
                with st.spinner("Thinking..."):
                    answer, source_docs = run_query(qa_chain, query)

                    st.markdown("---")
                    st.subheader("Answer:")
                    st.write(answer)

                    if source_docs:
                        st.subheader("Sources from the Guide:")
                        for doc in source_docs:
                            st.expander(f"Source chunk (Page content snippet)",
                                        expanded=False).write(doc.page_content)


    with tab2:
        st.header("Find Your Path")
        run_aptitude_quiz()


if __name__ == "__main__":
    main()
