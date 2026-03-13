from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=2.0 , max_output_tokens=20) 

result = model.invoke("What a poem on the sangli city")

print(result.content)
# Output: "The capital of France is Paris."
