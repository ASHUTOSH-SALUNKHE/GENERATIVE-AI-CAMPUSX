# LangChain Models - Simple Notes for Beginners 📖

Hi Fellas !

This folder has easy examples of LangChain models. We learn 3 things:

1. LLMs (like ChatGPT for text)
2. Chat Models (talking AI)
3. Embeddings (find similar text)

**First Step: Setup**

```
1. python -m venv venv
2. venv\\Scripts\\activate   (Windows)
3. pip install -r requirements.txt
```

**Make .env file** (add your API keys):

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
```

## Folder Map (Easy View)

```
LANCHAIN_MODELS/
├── test.py              → Check LangChain version
├── notes.txt            → Temp examples
├── requirements.txt     → pip list
├── 1] LLMS/
│   └── llm_demo.py      → Simple OpenAI text
├── 2] ChatModels/       → 5 chat AIs
└── 3] EmbeddingModels/  → Text to numbers + search
```

## 1. LLMs (Simple Text Making)

**File: 1] LLMS/llm_demo.py**

- Uses OpenAI gpt-3.5-turbo-instruct
- Ask: "Capital of France?"
- Answer: "Paris."

```
Run: python \"1] LLMS/llm_demo.py\"
```

## 2. Chat Models (Like Talking to AI)

| What File?                     | Which AI?       | Special              | Run Command                                             |
| ------------------------------ | --------------- | -------------------- | ------------------------------------------------------- |
| chatmodel_openai.py            | GPT-4           | Temp 0.7             | python \"2] ChatModels/chatmodel_openai.py\"            |
| chatmodel_anthropic.py         | Claude Sonnet   | Fast replies         | python \"2] ChatModels/chatmodel_anthropic.py\"         |
| chatmodel_google.py            | Gemini Flash    | Makes poems (temp 2) | python \"2] ChatModels/chatmodel_google.py\"            |
| chatmodel_huggingface.py       | Zephyr (online) | Free-ish             | python \"2] ChatModels/chatmodel_huggingface.py\"       |
| chatmodel_huggingface_local.py | Your PC model   | No internet          | python \"2] ChatModels/chatmodel_huggingface_local.py\" |

**All do same**: AI = ChatOpenAI(...); print(AI.ask("Hello"))

## 3. Embeddings (Find Matching Text)

**Like magic numbers for words!**

| File                           | What it does              | Numbers size | Example                                    |
| ------------------------------ | ------------------------- | ------------ | ------------------------------------------ |
| embedding_openai_query.py      | 1 question → numbers      | 32           | "Delhi capital" → [0.1,0.2,...]            |
| embedding_openai_docs.py       | Many texts → numbers      | 32 each      | 3 cities → list of lists                   |
| embedding_hf_local_query.py    | Question on PC            | 384          | Longer numbers                             |
| embedding_hf_local_docs.py     | Texts on PC               | 384          | For local use                              |
| document_similarity_project.py | **Best!** Find best match | 384          | Query "bum bum" → Virat Kohli (score 0.82) |

## 🔥 Deep Dive: document_similarity_project.py (The Cool Search Project!)

This file shows **Retrieval** - find best text matching your question. Step by step:

### What it Does:

1. **5 Cricket Documents** (hardcoded list):
   - 0: "Virat Kohli... aggressive batting..."
   - 1: "MS Dhoni... calm demeanor..."
   - 2: "Sachin Tendulkar 'God of Cricket'..."
   - 3: "Rohit Sharma... double centuries"
   - 4: "Jasprit Bumrah... yorkers"

2. **Query**: "tell me about bum bum" (Virat Kohli nickname!)

3. **Embed All**:

   ```
   embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
   doc_embeddings = embedding.embed_documents(documents)  # 5 x 384 vectors
   query_embedding = embedding.embed_query(query)         # 1 x 384 vector
   ```

4. **Cosine Similarity** (from sklearn):

   ```
   scores = cosine_similarity([query_embedding], doc_embeddings)
   # Prints: [[0.8178, 0.4208, 0.4846, 0.5057, 0.3744]]
   ```

   - 0.81 = Virat (highest!)
   - Why? Embeddings understand "bum bum" ≈ Virat Kohli semantically.

5. **Find Top**:
   ```
   index, score = sorted(list(enumerate(scores[0])), key=lambda x: x[1], reverse=True)[0]
   # index=0 (Virat), score=0.817
   print(f"Query: {query}")
   print(f"Response: {documents[index]}")
   ```
   Output:
   ```
   Most relevant document index: 0, Cosine Similarity Score: 0.8177796325683594
   ----------------------------------------------------------
   Query: tell me about bum bum
   Response : Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.
   ----------------------------------------------------------
   ```

### Why Cool?

- **Real RAG Step**: Query → Embed → Match docs → Give to LLM later.
- **No Keywords**: Understands meaning ("bum bum" links to Virat).
- **Score 0-1**: 1=perfect match, 0=no match.
- Run: `python "3] EmbeddingModels/document_similarity_project.py"`

**Change It**: Edit `query` or `documents`, run again!

## Quick Tips

- **Temperature**: Low= same answer. High= fun answers (notes.txt)
- **Online vs Local**: Online fast/pay. Local free/slow.
- **Errors?** .env keys! Quotes for [ ] folders.

## Try Now!

1. `python test.py`
2. Any chat file
3. `python "3] EmbeddingModels/document_similarity_project.py"`

**Homework**: Add your doc, query about you. See score!

Easy & Fun! 😊 Questions in class.
