import streamlit as st
import torch
import os
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.core.prompts.prompts import SimpleInputPrompt
import chromadb
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- CONFIGURATION ---
# Page setup
st.set_page_config(
    page_title="🎓 ENSTP Major Selection Assistant",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="auto",
)

# Constants
CHROMA_PATH = "./chroma_db"
DATA_PATH = "enstp_guide.txt"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen1.5-0.5B-Chat"

# --- MODEL AND INDEX LOADING (CACHED) ---
@st.cache_resource
def load_llm():
    """Load the Hugging Face LLM, configured for CPU inference."""
    system_prompt = """
    You are an expert AI assistant for prospective students of ENSTP. Your goal is to help them choose between the DMS and DIB departments.
    Answer the user's question based only on the provided context.
    If the context does not contain the answer, state that you don't have enough information.
    Be helpful, concise, and speak in a friendly, encouraging tone.
    The user's question is at the end.
    """
    query_wrapper_prompt = SimpleInputPrompt("<|USER|>{query_str}<|ASSISTANT|>")

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        torch_dtype="auto",
        device_map="auto"
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = HuggingFaceLLM(
        context_window=4096, # Qwen has a large context window, but we can keep this reasonable
        max_new_tokens=512,
        generate_kwargs={"temperature": 0.2, "do_sample": True},
        system_prompt=system_prompt,
        query_wrapper_prompt=query_wrapper_prompt,
        model=model,
        tokenizer=tokenizer,
        device_map="cpu",
    )
    return llm

@st.cache_resource
def load_embed_model():
    """Load the sentence-transformer embedding model."""
    return HuggingFaceEmbedding(model_name=EMBED_MODEL)

@st.cache_resource
def load_vector_index() -> VectorStoreIndex:
    """Load or build the vector index."""
    Settings.llm = load_llm()
    Settings.embed_model = load_embed_model()
    Settings.chunk_size = 800
    Settings.chunk_overlap = 100

    if not os.path.exists(CHROMA_PATH):
        with st.spinner(f"One-time setup: Building knowledge base from '{DATA_PATH}'... This may take a few minutes."):
            documents = SimpleDirectoryReader(input_files=[DATA_PATH]).load_data()
            db = chromadb.PersistentClient(path=CHROMA_PATH)
            chroma_collection = db.get_or_create_collection("enstp_guide")
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            index = VectorStoreIndex.from_documents(
                documents, storage_context=storage_context
            )
        st.success("Knowledge base built successfully!")
    else:
        with st.spinner("Loading knowledge base..."):
            db = chromadb.PersistentClient(path=CHROMA_PATH)
            chroma_collection = db.get_or_create_collection("enstp_guide")
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    return index

# --- MAIN APP UI ---
st.title("🎓 ENSTP Major Selection Assistant")
st.markdown(
    "Welcome! I'm here to help you choose between the **DMS** and **DIB** departments at ENSTP. "
    "Ask me anything about the curriculum, career prospects, or student life."
)

# --- SIDEBAR ---
with st.sidebar:
    st.header("Quick Questions")
    st.markdown("Click a question to ask it directly!")
    quick_questions = {
        "DMS vs DIB overview": "What's the main difference between DMS and DIB?",
        "Career prospects": "What are the career prospects for DMS and DIB graduates?",
        "Curriculum differences": "Compare the curriculum of DMS and DIB.",
        "DMS specializations": "What are the optional tracks in DMS?",
        "DIB specializations": "What are the optional tracks in DIB?",
        "Personality fit": "Which department is better for someone who likes math and detailed analysis?"
    }
    for key, question in quick_questions.items():
        if st.button(key, key=f"btn_{key}"):
            st.session_state.predefined_question = question
    st.markdown("---")
    st.info("This chatbot uses a local AI model. Your data is not shared.")

# --- CHAT ENGINE INITIALIZATION ---
try:
    index = load_vector_index()
    if "chat_engine" not in st.session_state:
        st.session_state.chat_engine = index.as_chat_engine(
            chat_mode="context", verbose=True, similarity_top_k=2
        )
except Exception as e:
    st.error(f"Failed to initialize the chatbot. Error: {e}")
    st.stop()

# --- CHAT HISTORY MANAGEMENT ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! How can I help you decide between DMS and DIB today?"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# --- USER INPUT AND RESPONSE HANDLING ---
def handle_user_query(prompt):
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.chat_engine.chat(prompt)
                    response_text = str(response)
                    st.write(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                except Exception as e:
                    response_text = "Sorry, I encountered an error. Please try again."
                    st.error(f"An error occurred: {e}")
                    st.session_state.messages.append({"role": "assistant", "content": response_text})

if "predefined_question" in st.session_state and st.session_state.predefined_question:
    query = st.session_state.predefined_question
    st.session_state.predefined_question = None
    handle_user_query(query)

if user_input := st.chat_input("Ask a question about ENSTP's departments..."):
    handle_user_query(user_input)
