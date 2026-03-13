from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]

vector = embedding.embed_documents(documents)

print(str(vector))
#Output will be a list of 3 embeddings (one for each document), where each embedding is a list of floating-point numbers representing the embedding for the corresponding document. The shape of the resulting list of embeddings will be (3, 384) since the 'sentence-transformers/all-MiniLM-L6-v2' model produces 384-dimensional embeddings.
#Example output(3, 384):
# [[0.1, 0.2, ..., 0.384], [0.3, 0.4, ..., 0.784], [0.5, 0.6, ..., 0.984]]  