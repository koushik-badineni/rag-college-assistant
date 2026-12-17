
import os
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ---------------------------------
# 1. Configuration
# ---------------------------------

load_dotenv()

st.set_page_config(
    page_title="College RAG Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 College RAG Assistant")
st.write("Upload college documents and ask questions about their content.")

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    try:
        groq_api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        groq_api_key = None


# ---------------------------------
# 2. Load LLM and Embedding Model
# ---------------------------------

@st.cache_resource
def load_models():

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=groq_api_key,
        temperature=0
    )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return llm, embeddings


with st.spinner("Loading AI models..."):
    llm, embeddings = load_models()


# ---------------------------------
# 3. Extract Documents
# ---------------------------------

def extract_documents(uploaded_files):

    documents = []

    for uploaded_file in uploaded_files:

        file_name = uploaded_file.name
        file_bytes = uploaded_file.getvalue()

        if file_name.lower().endswith(".pdf"):

            pdf_reader = PdfReader(BytesIO(file_bytes))

            for page_number, page in enumerate(pdf_reader.pages, start=1):

                text = page.extract_text()

                if text and text.strip():

                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": file_name,
                                "page": page_number
                            }
                        )
                    )

        else:

            text = file_bytes.decode("utf-8", errors="ignore")

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": file_name}
                    )
                )

    return documents


# ---------------------------------
# 4. Document Upload
# ---------------------------------

st.header("📚 Upload College Documents")

uploaded_files = st.file_uploader(
    "Upload PDF, TXT or Markdown files",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True
)


# ---------------------------------
# 5. Split Documents and Create Vector DB
# ---------------------------------

if st.button("Process Documents", type="primary"):

    if not uploaded_files:

        st.warning("Please upload at least one document.")

    else:

        with st.spinner("Processing documents and creating vector database..."):

            try:

                documents = extract_documents(uploaded_files)

                if not documents:
                    st.error("No readable text found in the uploaded files.")
                    st.stop()

                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50
                )

                chunks = text_splitter.split_documents(documents)

                if not chunks:
                    st.error("No text chunks were created.")
                    st.stop()

                vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    collection_name="college_assistant"
                )

                st.session_state.vectorstore = vectorstore
                st.session_state.documents_processed = True

                st.success(
                    f"Successfully processed {len(documents)} document sections "
                    f"into {len(chunks)} chunks!"
                )

            except Exception as e:

                st.error(f"Document processing failed: {e}")


# ---------------------------------
# 6. RAG Prompt
# ---------------------------------

prompt = ChatPromptTemplate.from_template("""
You are a helpful College Assistant.

Answer the question using ONLY the information provided in the context.

If the answer is not available in the context, clearly say:
"I couldn't find this information in the uploaded documents."

Do not make up information.

Context:
{context}

Question:
{question}

Answer:
""")


# ---------------------------------
# 7. Question Answering
# ---------------------------------

st.divider()
st.header("💬 Ask Your College Assistant")

if st.session_state.get("documents_processed", False):

    question = st.text_input(
        "Enter your question:",
        placeholder="Example: What is the attendance policy?"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Searching documents and generating answer..."):

                try:

                    vectorstore = st.session_state.vectorstore

                    retriever = vectorstore.as_retriever(
                        search_kwargs={"k": 3}
                    )

                    retrieved_docs = retriever.invoke(question)

                    context = "\n\n".join(
                        doc.page_content for doc in retrieved_docs
                    )

                    rag_chain = prompt | llm | StrOutputParser()

                    answer = rag_chain.invoke({
                        "context": context,
                        "question": question
                    })

                    st.subheader("Answer")
                    st.write(answer)

                    with st.expander("View retrieved document sections"):

                        for i, doc in enumerate(retrieved_docs, start=1):

                            st.markdown(f"**Section {i}**")
                            st.write(doc.page_content)
                            st.caption(
                                f"Source: {doc.metadata.get('source', 'Unknown')} "
                                f"| Page: {doc.metadata.get('page', 'N/A')}"
                            )

                except Exception as e:

                    st.error(f"Question answering failed: {e}")

        else:

            st.warning("Please enter a question.")

else:

    st.info("Please upload and process your documents before asking questions.")
