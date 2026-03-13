from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = "tell me about bum bum "

# Generate embeddings for the documents and the query
doc_embeddings = embedding.embed_documents(documents)

# Generate embedding for the query
query_embedding = embedding.embed_query(query)

cosine_similarity_scores = cosine_similarity([query_embedding], doc_embeddings)

print("Cosine Similarity Scores:", cosine_similarity_scores)
#output => Cosine Similarity Scores: [[0.81777963 0.42080596 0.48464814 0.50567353 0.37444918]]
# this means .....
#    0.81777963 -> "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
#    0.42080596 -> "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
#    0.48464814 -> "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
#    0.50567353 -> "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
#    0.37444918 -> "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."

#so highest similarity score is for the first document which is about Virat Kohli, which makes sense as the query is about Virat Kohli.
#thats why we would sort the cosine similarity scores in descending order with the index to get the most relevant documents at the top.




index, score = sorted(list(enumerate(cosine_similarity_scores[0])), key=lambda x: x[1], reverse=True)[0]
print(f"Most relevant document index: {index}, Cosine Similarity Score: {score}")

print("----------------------------------------------------------")
print(f"Query: {query}")
print(f"Response : {documents[index]}")
print("----------------------------------------------------------")




    