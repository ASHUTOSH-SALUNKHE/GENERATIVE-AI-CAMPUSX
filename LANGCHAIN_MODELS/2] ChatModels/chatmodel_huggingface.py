from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta:featherless-ai",
    temperature=0.7,
    max_new_tokens=200
)


model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of France?")

print(result.content)