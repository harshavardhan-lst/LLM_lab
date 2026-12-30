# PDF RAG Assistant

A beginner-friendly Retrieval-Augmented Generation (RAG) project using LangChain,
Hugging Face embeddings, Chroma and Google Gemini. Ask questions about a local PDF
or the default *Attention Is All You Need* paper.

## Setup

From the repository root:

```powershell
cd rag-pdf
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS/Linux, activate with `source .venv/bin/activate` and use
`cp .env.example .env` instead. Put your Gemini API key in `.env`, which is
ignored by Git. Never commit an API key.

## Run

```powershell
python rag.py
python rag.py "C:\path\to\your.pdf" --k 3
```

Example question: What is the role of a decoder in a Transformer?

## Pipeline

1. **Load:** PyPDFLoader extracts PDF pages and metadata.
2. **Split:** RecursiveCharacterTextSplitter creates chunks of up to 1,000
   characters with a target overlap of 200.
3. **Embed and index:** all-mpnet-base-v2 generates local embeddings; Chroma
   indexes them in memory. A fresh run rebuilds the index, avoiding duplicates
   across runs.
4. **Retrieve:** similarity_search embeds each question and selects the top k
   matching chunks using Chroma's default distance metric.
5. **Augment:** attach the retrieved text and source labels to the question.
6. **Generate:** Gemini 2.5 Flash answers using the supplied excerpts.
7. **Display:** show the answer and retrieved source page numbers.

The default PDF and first-time embedding model download require internet access.
Retrieved excerpts and questions are sent to the Gemini API, so use only
documents you are permitted to share. Gemini requires an API key and is subject
to provider quotas and pricing. This is a learning project: it uses top-k
retrieval without a relevance threshold and does not guarantee factual answers.
Scanned PDFs may require OCR.
