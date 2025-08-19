import streamlit as st
import PyPDF2
import docx
import io
import os
import time
from groq import Groq
from typing import Optional

# Konfigurasi halaman
st.set_page_config(
    page_title="Document Question Answering",
    page_icon="📄",
    layout="wide"
)

# CSS kustom
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f3d7a;
        margin-bottom: 1rem;
    }
    .subheader {
        font-size: 1.5rem;
        color: #1f3d7a;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .file-uploader {
        border: 2px dashed #1f3d7a;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin-bottom: 2rem;
        background-color: #f0f5ff;
    }
    .info-box {
        background-color: #e8f4ff;
        border-left: 4px solid #1f3d7a;
        padding: 1rem;
        margin-bottom: 1.5rem;
        border-radius: 0 5px 5px 0;
    }
    .stButton button {
        background-color: #1f3d7a;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton button:hover {
        background-color: #2a4f9b;
        color: white;
    }
    .file-info {
        background-color: #f9f9f9;
        padding: 1rem;
        border-radius: 5px;
        margin-top: 1rem;
    }
    .answer-box {
        background-color: #f0f8ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f3d7a;
        margin-top: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Header aplikasi
st.markdown('<h1 class="main-header">Document Question Answering</h1>', unsafe_allow_html=True)
st.markdown("Upload a document and ask questions about it - Llama will answer your questions. To use this app, you need to provide a Groq API key.")

# Coba dapatkan API key dari secrets (untuk deployment)
try:
    api_key = st.secrets["GROQ_API_KEY"]
    st.sidebar.success("API key loaded from secrets")
except (KeyError, FileNotFoundError):
    api_key = None
    st.sidebar.info("API key not found in secrets")

# Sidebar untuk API key
with st.sidebar:
    st.header("Configuration")
    
    # Input API Key di sidebar hanya jika tidak ada di secrets
    if not api_key:
        st.markdown("### Groq API Key")
        api_key = st.text_input("Enter your Groq API key:", type="password", 
                               placeholder="gsk_...", label_visibility="collapsed")
    else:
        st.markdown("### Groq API Key")
        st.success("✓ API key loaded from secrets")
        if st.button("Use different API key"):
            api_key = None
            st.rerun()
    
    st.divider()
    st.info("To get a Groq API key, visit: https://console.groq.com")

# Fungsi untuk membaca berbagai jenis dokumen
def read_document(file):
    file_extension = file.name.split('.')[-1].lower()
    
    try:
        if file_extension == "pdf":
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            return text
        
        elif file_extension == "docx":
            doc = docx.Document(io.BytesIO(file.read()))
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        
        elif file_extension in ["txt", "md"]:
            return str(file.read(), "utf-8")
        
        else:
            st.error(f"Unsupported file type: {file_extension}")
            return None
            
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        return None

# Fungsi untuk mendapatkan jawaban dari Llama melalui Groq API
def get_answer(question, document_text, api_key):
    if not api_key:
        return "Please enter your Groq API key first."
    
    if not document_text:
        return "Please upload a document first."
    
    if not question:
        return "Please enter a question."
    
    try:
        # Inisialisasi klien Groq
        client = Groq(api_key=api_key)
        
        # Potong teks dokumen jika terlalu panjang (batasi token)
        max_length = 12000  # Batas aman untuk konteks model
        if len(document_text) > max_length:
            document_text = document_text[:max_length] + "... [document truncated]"
        
        prompt = f"""
        Based EXCLUSIVELY on the following document, please answer the question.
        If the answer cannot be found in the document, say "I cannot find the answer to this question in the document."
        
        DOCUMENT:
        {document_text}
        
        QUESTION:
        {question}
        
        ANSWER:
        """
        
        # Tambahkan indikator loading
        with st.spinner("Asking Llama... Please wait."):
            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based ONLY on the provided document. If the answer is not in the document, say so."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                model="llama-3.1-8b-instant",  # Model Llama melalui Groq
                temperature=0.1,
                max_tokens=1024,
                top_p=1,
                stream=False,
                stop=None,
            )
            
            answer = chat_completion.choices[0].message.content
        
        return answer
    
    except Exception as e:
        return f"Error: {str(e)}. Please check your API key and try again."

# Bagian unggah dokumen
st.markdown("### Upload Document")
st.markdown("Limit 200KB per file • TXT, MD, PDF, DOCX")

uploaded_file = st.file_uploader("Drag and drop file here or browse files", 
                                type=["txt", "md", "pdf", "docx"],
                                label_visibility="collapsed")

document_text = None

if uploaded_file is not None:
    # Periksa ukuran file
    if uploaded_file.size > 1024 * 1024:  # 200KB
        st.error("File size exceeds the 1MB limit.")
    else:
        with st.spinner("Reading document..."):
            document_text = read_document(uploaded_file)
        
        if document_text:
            st.success(f"✅ Document uploaded successfully: {uploaded_file.name}")
            
            # Tampilkan preview dokumen (maksimal 500 karakter)
            with st.expander("Document Preview"):
                preview = document_text[:500] + "..." if len(document_text) > 500 else document_text
                st.text(preview)

# Bagian untuk bertanya
st.markdown("### Ask questions about the document!")

question = st.text_input("Enter your question:", 
                        placeholder="e.g., What is the main idea of this document?",
                        label_visibility="collapsed")

if st.button("Get Answer", type="primary"):
    if not uploaded_file:
        st.error("Please upload a document first.")
    elif not question:
        st.error("Please enter a question.")
    elif not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    else:
        answer = get_answer(question, document_text, api_key)
        
        # Tampilkan jawaban dalam box yang menarik
        st.markdown("### Answer")
        st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

# Tambahkan contoh pertanyaan
st.markdown("---")
st.markdown("### Example Questions")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("What is this document about?"):
        st.session_state.current_question = "What is this document about?"
with col2:
    if st.button("Summarize the main points"):
        st.session_state.current_question = "Summarize the main points"
with col3:
    if st.button("Key findings or conclusions"):
        st.session_state.current_question = "What are the key findings or conclusions?"

# Inisialisasi session state untuk pertanyaan
if 'current_question' not in st.session_state:
    st.session_state.current_question = ""

# Set nilai input teks jika contoh pertanyaan diklik
if st.session_state.current_question:
    question = st.session_state.current_question
    # Reset setelah digunakan
    st.session_state.current_question = ""

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray; margin-top: 2rem;">
    <p>Powered by Llama through Groq API • Document Question Answering App • Muhammad Fajri Ramadhan</p>
</div>
""", unsafe_allow_html=True)