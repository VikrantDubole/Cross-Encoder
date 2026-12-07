
import os
from langchain_ollama import ChatOllama
import shutil
from dotenv import load_dotenv
from datasets import load_dataset
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from app.reranking.cross_encoder import CrossEncoderReranker


load_dotenv()

# 1. Load a small HotpotQA sample
dataset = load_dataset(
    "hotpotqa/hotpot_qa",
    "distractor",
    split="validation[:100]"
)

# 2. Convert paragraphs into documents
documents = []
seen_documents = set()

for item in dataset:
    titles = item["context"]["title"]
    paragraphs = item["context"]["sentences"]

    for title, sentences in zip(titles, paragraphs):
        text = " ".join(sentences).strip()

        # Avoid indexing identical paragraphs multiple times
        key = (title, text)

        if key not in seen_documents:
            seen_documents.add(key)

            documents.append(
                Document(
                    page_content=text,
                    metadata={"title": title}
                )
            )

print(f"Unique documents indexed: {len(documents)}")

# 3. Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Store documents in Chroma
shutil.rmtree("./chroma_db", ignore_errors=True)
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="hotpotqa_baseline",
    persist_directory="./chroma_db"
)

# 5. Configure the LLM
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")

def get_ollama_llm():
    return ChatOllama(
        model="qwen2.5:3b",
        base_url="http://localhost:11434",
        temperature=0.2,
        num_predict=512
    )

# llm = ChatGroq(
#     model="openai/gpt-oss-120b",
#     temperature=0,
#     api_key=api_key
# )

# 6. Answer generation prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the provided context.

If the context does not contain enough information,
say that you do not have enough information.

Context:
{context}

Question:
{question}

Answer:
""")

def answer_question(question):

    # Dense retrieval only — no reranking
    retrieved_docs = vector_store.similarity_search(
        question,
        k=5
    )

    context = "\n\n".join(
        f"Source: {doc.metadata['title']}\n{doc.page_content}"
        for doc in retrieved_docs
    )

    response = (prompt | llm).invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": response.content,
        "sources": [
            doc.metadata["title"] for doc in retrieved_docs
        ]
    }

def answer_question_reranked(question):

    # Retrieve 20 candidate paragraphs using Dense Retrieval
    candidate_docs = vector_store.similarity_search(
        question,
        k=20
    )

    # Rerank candidates using the Cross-Encoder
    reranker = CrossEncoderReranker()

    reranked_docs = reranker.rerank(
        question,
        candidate_docs,
        top_k=5
    )

    # Generate answer using the same LLM and prompt as A
    context = "\n\n".join(
        f"Source: {doc.metadata['title']}\n{doc.page_content}"
        for doc in reranked_docs
    )

    response = (prompt | llm).invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": response.content,
        "sources": [
            doc.metadata["title"] for doc in reranked_docs
        ]
    }




if __name__ == "__main__":
    sample = dataset[0]

    question = sample["question"]

    print("\nQUESTION:", question)
    print("EXPECTED ANSWER:", sample["answer"])
    print("SUPPORTING FACTS:", sample["supporting_facts"])

    #result = answer_question_reranked(sample["question"])
    result = answer_question(sample["question"])

    print("\nGENERATED ANSWER:", result["answer"])
    print("\nRETRIEVED SOURCES:")

    for source in result["sources"]:
        print("-", source)