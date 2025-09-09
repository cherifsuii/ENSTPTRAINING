import time
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Define the path to the data and the FAISS index
DATA_PATH = "enstp_guide.txt"
DB_FAISS_PATH = "faiss_index"

# 1. Load the document
print("Loading document...")
loader = TextLoader(DATA_PATH, encoding="utf-8")
documents = loader.load()
print(f"Document loaded. Total characters: {len(documents[0].page_content)}")

# 2. Split the document into chunks
print("Splitting document into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
docs = text_splitter.split_documents(documents)
print(f"Document split into {len(docs)} chunks.")

# 3. Create embeddings
# Using a popular, lightweight, and effective model
print("Creating embeddings... (This may take a moment)")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},  # Explicitly use CPU
)

# 4. Create the FAISS vector store and save it
print("Creating FAISS vector store...")
start_time = time.time()
db = FAISS.from_documents(docs, embeddings)
db.save_local(DB_FAISS_PATH)
end_time = time.time()

print(f"FAISS index created and saved to '{DB_FAISS_PATH}'.")
print(f"Time taken to create index: {end_time - start_time:.2f} seconds.")
