from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]

result = embedding.embed_documents(documents)

#Print the embeddings for each document(32-dimensional vectors) and the shape of the resulting list of embeddings 
#The output will be a list of 3 embeddings (one for each document), where each embedding is a list of 32 floating-point numbers. The shape of the resulting list of embeddings will be (3, 32).

#Example output(3, 32):
# [[0.1, 0.2, ..., 0.32], [0.3, 0.4, ..., 0.62], [0.5, 0.6, ..., 0.92]]

print(result)
print(len(result))

print(str(result))