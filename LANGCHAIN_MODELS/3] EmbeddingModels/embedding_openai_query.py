from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

result = embedding.embed_query("Delhi is the capital of India")

#Print the embedding for the query(32-dimensional vector) and the shape of the resulting embedding
#The output will be a list of 32 floating-point numbers representing the embedding for the query
#Example output(32,):
# [0.1, 0.2, ..., 0.32]

print(str(result))