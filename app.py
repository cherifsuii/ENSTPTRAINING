import os
import textwrap
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

DB_DIR = "db"
DATA_PATH = "enstp_guide.txt"

def get_embedding_function():
    """Initializes the embedding model."""
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': False}
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

def create_and_persist_db(embeddings):
    """Creates the vector database from the source document."""
    print(f"🔍 Knowledge base not found. Starting ingestion from '{DATA_PATH}'...")

    # 1. Load the document
    try:
        loader = TextLoader(DATA_PATH, encoding='utf-8')
        documents = loader.load()
        print(f"📄 Successfully loaded document.")
    except Exception as e:
        print(f"❌ Error loading document: {e}")
        return None

    # 2. Split the text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    print(f"쪼개다 Split document into {len(chunks)} chunks.")

    # 3. Create and persist the vector store
    print("🧠 Creating and persisting the vector store... this may take a moment.")
    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=DB_DIR
        )
        print("✅ Vector store created successfully.")
        return vectorstore
    except Exception as e:
        print(f"❌ Error creating vector store: {e}")
        return None

def main():
    """
    Main function to run the command-line Semantic Search Engine.
    """
    print("🤖 ENSTP Semantic Search Engine Initializing...")

    embeddings = get_embedding_function()

    # Check if the database exists. If not, create it.
    if not os.path.exists(DB_DIR):
        vectorstore = create_and_persist_db(embeddings)
        if vectorstore is None:
            return # Exit if DB creation failed
    else:
        print(f"✅ Knowledge base found in '{DB_DIR}'. Loading...")
        vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    print("\n✅ The engine is ready!")
    print("Type your question, or 'exit' to quit.")
    print("-" * 70)

    while True:
        try:
            query = input("Enter your question: ")
            if query.lower() == 'exit':
                print("👋 Goodbye!")
                break
            if not query.strip():
                continue

            print("\n🔍 Searching for relevant information...")
            retrieved_docs = retriever.invoke(query)

            if not retrieved_docs:
                print("\n🚫 No relevant information found in the guide for your query.")
            else:
                print(f"\n✅ Found {len(retrieved_docs)} relevant section(s) in the guide:\n")
                for i, doc in enumerate(retrieved_docs):
                    cleaned_text = " ".join(doc.page_content.split())
                    wrapped_text = textwrap.fill(cleaned_text, width=80)

                    print(f"--- Result {i+1} ---\n")
                    print(wrapped_text)
                    print("\n" + "-" * 20 + "\n")

            print("-" * 70)

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except EOFError:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            break

if __name__ == "__main__":
    main()
