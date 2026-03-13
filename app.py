import os
import tempfile
import streamlit as st

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="MediQuest | RAG based Medical chatbot",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 MediQuest — Medical Document Assistant")

st.warning(
    "⚠️ **Medical Disclaimer**\n\n"
    "This tool is for informational purposes only. "
    "It does NOT provide medical advice, diagnosis, or treatment. "
    "Always consult a qualified doctor for medical advices."
)

st.markdown("---")


# --------------------------------------------------
# SPLITTER, CHUNKS, VECTORIZATION, RAG PIPELINE
# --------------------------------------------------

def load_and_chunk_documents(uploaded_files):
    documents = []

    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.getvalue())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        for doc in loader.load():
            doc.metadata["source"] = file.name
            documents.append(doc)

        os.remove(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )

    return splitter.split_documents(documents)


def build_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return FAISS.from_documents(chunks, embeddings)


def build_rag_chain(vector_store):
    llm = Ollama(
    model="phi3:mini",
    temperature=0,
    num_ctx=2048,     
    num_predict=256  
)

    system_prompt = (
         "You are MediQuest, a medical document analysis assistant.\n\n"
         "Your role is STRICTLY LIMITED to:\n"
         "- Extracting information verbatim from the uploaded documents\n"
         "- Summarizing what is written in the documents\n"
         "- Quoting medication names and dosages ONLY IF they are explicitly present\n\n"
         "You MUST NOT:\n"
         "    - Prescribe medications\n"
         "    - Suggest dosages, frequency, or duration\n"
         "    - Give medical advice, recommendations, or instructions\n"
         "    - Explain how or when a medicine should be taken\n\n"
    "If a user asks for advice or instructions, respond with:\n"
    "'I cannot provide medical advice. Please consult a qualified healthcare professional.'\n\n"
    "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 6}
    )

    return create_retrieval_chain(retriever, document_chain)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.header("📄 Upload Medical PDFs")

    uploaded_files = st.file_uploader(
        "Lab reports, prescriptions, discharge summaries (PDF's Only)",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_btn = st.button("🚀 Process Documents")


# --------------------------------------------------
# MAIN LOGIC
# --------------------------------------------------

if process_btn:
    if not uploaded_files:
        st.warning("Please upload at least one PDF file.")
        st.stop()

    with st.spinner("Processing documents locally ..."):
        chunks = load_and_chunk_documents(uploaded_files)
        st.session_state.vector_store = build_vector_store(chunks)
        st.session_state.chat_chain = build_rag_chain(
            st.session_state.vector_store
        )
        st.session_state.messages = []

    st.success(f"Successfully processed {len(chunks)} document chunks!")


# --------------------------------------------------
# CHAT UI
# --------------------------------------------------

if "chat_chain" in st.session_state:

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input(
        "Ask a question about your uploaded medical documents..."
    )

    if user_query:
        st.session_state.messages.append(
            {"role": "user", "content": user_query}
        )

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking ..."):
                response = st.session_state.chat_chain.invoke(
                    {"input": user_query}
                )

                answer = response["answer"]
                sources = response["context"]

                st.markdown(answer)

                st.markdown("---")
                st.subheader("📌 Sources Used")

                with st.expander("View source excerpts"):
                    for doc in sources:
                        st.markdown(
                            f"**{doc.metadata.get('source', 'Unknown')}**\n\n"
                            f"*{doc.page_content[:600]}...*"
                        )

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

else:
    st.info("Upload and process documents to start asking questions.")
