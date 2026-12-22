"""RepoChat: ask questions about a GitHub repository.

Pipeline (each stage is one module, read them in this order):
    loader.py   -> find the source files in a repo (local folder or git URL)
    chunker.py  -> split each file into chunks (functions, classes, ...)
    bm25.py     -> keyword search over the chunks
    vectors.py  -> meaning search with a local embedding model
    hybrid.py   -> merge both rankings (reciprocal rank fusion)
    answer.py   -> an LLM answers from the top chunks, citing path:lines
    llm.py      -> the LLM providers: Gemini (free tier, default) or Claude
    cli.py      -> command-line front door that wires it all together
app.py (repo root) is the Streamlit web page: `streamlit run app.py`.
(next step: a bigger evaluation)
"""
