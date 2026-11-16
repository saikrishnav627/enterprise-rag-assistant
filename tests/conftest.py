import os

os.environ["EMBEDDING_BACKEND"] = "hashing"   # no model download in CI
os.environ.pop("PINECONE_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)
