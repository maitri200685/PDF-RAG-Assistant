
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


# --------------------------------------------------
# 1. Create documents
# --------------------------------------------------

docs = [
    Document(
        page_content="Gradient descent is an optimization algorithm used in machine learning."
    ),
    Document(
        page_content="Gradient descent minimizes the loss function."
    ),
    Document(
        page_content="Gradient descent is an optimization that minimizes the loss function."
    ),
    Document(
        page_content="Neural networks use gradient descent for training."
    ),
    Document(
        page_content="Support Vector Machines are supervised learning algorithms."
    )
]


# --------------------------------------------------
# 2. Create Hugging Face embeddings
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------------------------
# 3. Create Chroma vector store
# --------------------------------------------------

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings
)


# --------------------------------------------------
# 4. Create normal retriever
# --------------------------------------------------

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# --------------------------------------------------
# 5. Load Hugging Face LLM locally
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
    max_new_tokens=100,
    temperature=0.2,
    do_sample=True
)


llm = HuggingFacePipeline(
    pipeline=pipe
)


# --------------------------------------------------
# 6. Create MultiQueryRetriever
# --------------------------------------------------

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)


# --------------------------------------------------
# 7. Query
# --------------------------------------------------

query = "What is gradient descent?"

docs = multi_query_retriever.invoke(query)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\nRetrieved Documents:\n")

for doc in docs:
    print("-", doc.page_content)
