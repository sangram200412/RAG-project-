# RAG Chat

RAG Chat answers questions about your documents using local Hugging Face embeddings, a FAISS index, and Gemini. The web interface supports PDF, TXT, Markdown, and CSV uploads, document summaries, and streaming chat.

## Run locally

Create and activate a Python virtual environment, then install dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your Gemini API key in `.env` as `GOOGLE_API_KEY`. Start the web application and open [localhost:8001](http://127.0.0.1:8001/).

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

The first run may download the embedding model and build the index. A sample text file is included. Use the sidebar to upload your own documents. Gemini receives the passages used to generate answers.

For the Streamlit interface, run `python -m streamlit run app.py`.
