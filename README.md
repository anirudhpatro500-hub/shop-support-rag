# Shop Support RAG

Customer support answers grounded in company policy documents. Ask a question, get an answer built only from the documents, with the source named. If the documents do not cover it, the assistant says so instead of guessing.

**Live demo:** https://shop-support-rag.vercel.app

## Two modes

**Demo (live page).** Upload your own PDF, DOCX, TXT, MD, CSV or JSON. The page reads the file in your browser, splits it into chunks, stores the index in localStorage, and answers questions from the closest chunks with the source file and page named. No API keys needed and files are not uploaded to a server. If `GOOGLE_API_KEY` is set on the deployment, `api/ask.js` sends the retrieved chunks to Gemini for a written answer instead of returning the passage.

**Full pipeline (`main.py`).** The real RAG system:

1. Policy PDFs and text files in `knowledge/` are split into 300-token chunks (tiktoken).
2. Each chunk is embedded with `all-MiniLM-L6-v2` (384 dimensions, sentence-transformers).
3. Vectors are upserted into a Pinecone index, with source file and chunk number as metadata.
4. A customer question is embedded and the top 4 chunks are retrieved.
5. Gemini answers using only those chunks, with an explicit instruction to say "I don't have that information in the company documents" when the answer is not there.

## Run the full pipeline

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in PINECONE_API_KEY and GOOGLE_API_KEY
export $(cat .env | xargs)

python main.py --ingest "What is the return policy?"
python main.py "How much is express delivery?"
```

Put your own policy PDFs in `knowledge/` (or point `KNOWLEDGE_DIR` elsewhere) and re-run with `--ingest`. Chunk IDs are content hashes, so re-ingesting the same documents does not create duplicates.

## Tests

```bash
python -m unittest test_main.py
```

Chunking, knowledge-base reading and prompt building are tested without API keys or heavy models.

## Stack

Python · Pinecone · sentence-transformers · Gemini · tiktoken · pypdf · Vercel (demo)

Built by Anirudh Patro, India.
