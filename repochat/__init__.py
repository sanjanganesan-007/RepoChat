"""RepoChat: ask questions about a GitHub repository.

Pipeline (each stage is one module):
    loader.py   -> find the source files in a repo (local folder or git URL)
    chunker.py  -> split each file into chunks (functions, classes, ...)
    bm25.py     -> keyword search over the chunks
    (next steps: embeddings, hybrid retrieval, Claude answers, Streamlit UI)
"""
