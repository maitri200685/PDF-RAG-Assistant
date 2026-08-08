
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


# --------------------------------------------------
# 1. Hugging Face Embedding Model
# --------------------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------------------------
# 2. Load Chroma Vector Database
# --------------------------------------------------

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)


# --------------------------------------------------
# 3. Create Retriever
# --------------------------------------------------

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)


# --------------------------------------------------
# 4. Hugging Face Local LLM
# --------------------------------------------------

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name
)


pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=300,
    temperature=0.2,
    do_sample=True
)


llm = HuggingFacePipeline(
    pipeline=pipe
)


# --------------------------------------------------
# 5. Prompt Template
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
        ),
        (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
    ]
)


print("RAG system created successfully!")
print("Press 0 to exit")


# --------------------------------------------------
# 6. RAG Question Answering
# --------------------------------------------------

while True:

    query = input("\nYou: ")

    if query == "0":
        break

    # Retrieve relevant documents
    docs = retriever.invoke(query)

    # Combine retrieved documents
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Create final prompt
    final_prompt = prompt.invoke(
        {
            "context": context,
            "question": query
        }
    )

    # Generate answer using Hugging Face LLM
    response = llm.invoke(final_prompt)

    print(f"\nAI: {response}")

