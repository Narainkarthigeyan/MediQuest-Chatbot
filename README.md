# MediQuest-Chatbot🩺 MediQuest – Medical Document Analysis Chatbot (RAG)

MediQuest is a Retrieval-Augmented Generation (RAG) based chatbot that allows users to upload medical documents such as discharge summaries, prescriptions, and lab reports and ask questions about them.

The system retrieves the most relevant sections from uploaded documents using semantic search with FAISS and generates contextual answers using a local Large Language Model (LLM).

The entire system runs locally, ensuring data privacy, zero API cost, and offline capability.

🚀 Features
1. Upload and analyze medical PDF documents
2. Ask natural language questions about the document
3. Semantic search using vector embeddings
4. Retrieval-Augmented Generation (RAG) pipeline
5. Local LLM inference using Ollama (Phi-3 Mini)
6. Offline processing with no external APIs
7. Displays source snippets used for answering
8. Privacy-preserving — documents never leave the machine

🏗 System Architecture
User Question
      │
      ▼
Document Upload (PDF)
      │
      ▼
Text Extraction (PyPDF)
      │
      ▼
Text Chunking
      │
      ▼
Embedding Generation
(SentenceTransformers)
      │
      ▼
Vector Storage
(FAISS Index)
      │
      ▼
Similarity Search
Top-K Relevant Chunks
      │
      ▼
Prompt Construction
      │
      ▼
Local LLM (Ollama - Phi3 Mini)
      │
      ▼
Generated Response

🧠 How It Works
1. Document Upload
Users upload medical PDF documents via the Streamlit interface.

2. Text Extraction
The system extracts text using PyPDF.

3. Document Chunking
Large documents are split into smaller text chunks to preserve semantic meaning.

4. Embedding Generation
Each chunk is converted into a vector embedding using the SentenceTransformers model (all-MiniLM-L6-v2).

5. Vector Indexing
Embeddings are stored in a FAISS vector database, allowing fast similarity search.

6. Query Processing
When the user asks a question:
The question is converted into an embedding
FAISS retrieves the top-K most similar chunks

7. Response Generation
The retrieved chunks are sent to a local LLM (Phi-3 Mini via Ollama) which generates a context-aware answer.

🛠 Tech Stack
Component	Technology
Language	Python
Framework	LangChain
Vector Database	FAISS
Embeddings	SentenceTransformers
LLM	Phi-3 Mini (Ollama)
UI	Streamlit
PDF Parsing	PyPDF
Deployment	Local environment

📂 Project Structure
MediQuest/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── sample_documents
│
├── modules/
│   ├── document_loader.py
│   ├── vector_store.py
│   └── rag_pipeline.py
│
└── assets/
    └── screenshots
    
⚙ Installation Guide
1️⃣ Clone the Repository
git clone https://github.com/yourusername/mediquest-rag-chatbot.git
cd mediquest-rag-chatbot
2️⃣ Create a Virtual Environment
python -m venv venv

Activate the environment:
Windows
venv\Scripts\activate

Mac/Linux
source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Install Ollama

Download Ollama:
https://ollama.com/download

After installation, verify:
ollama --version

5️⃣ Download the LLM Model
ollama pull phi3:mini
This downloads the local language model used for response generation.

▶ Running the Application

Start the Streamlit application:
streamlit run app.py

Open the browser at:
http://localhost:8501

💬 Example Queries
Users can ask questions like:
"What medications are mentioned in the report?"
"What diagnosis was given at discharge?"
"Are there any abnormal lab results?"
"What follow-up instructions are mentioned?"

📊 Retrieval Optimization
To improve performance and retrieval accuracy, the following optimizations were applied:
1. Reduced chunk size for better semantic focus
2. Limited top-K retrieval to avoid irrelevant context
3. Optimized embedding model selection
4. Applied prompt constraints to prevent hallucinations
5. These changes significantly improved retrieval precision and response quality.

⚠ Medical Safety Disclaimer
This system is designed only for document analysis and information extraction.
It does not provide medical advice, prescriptions, or treatment recommendations.
Users should always consult a qualified healthcare professional for medical decisions.

🔒 Privacy
All processing occurs locally:
No data is sent to external APIs
Documents remain on the user's machine
Suitable for privacy-sensitive medical information

📈 Future Improvements
1. Possible enhancements include:
2. OCR support for handwritten or scanned documents
3. Support for multiple document formats
4. Improved evaluation metrics for retrieval quality
5. Streaming responses for faster UI interaction
6. Integration with vector databases like Pinecone or Chroma

👨‍💻 Author
Developed as part of a RAG-based document analysis system for medical reports using open-source AI tools.

⭐ If you found this project useful
Consider giving the repository a star ⭐ to support the project.
