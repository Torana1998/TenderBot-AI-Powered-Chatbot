from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOllama


def build_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful tender analyst AI. Use the retrieved context to answer."),
        ("human", "{question}")
    ])

    model = ChatOllama(model="llama3") #Change model here, #llama3 #tinyllama-tenderbot #tinyllama

    #Map retriever to only see the question string
    def get_context(x):
        docs = retriever.get_relevant_documents(x["question"])
        x["docs"] = docs  #keep docs for later
        return docs

    chain = (
        {
            "context": get_context,
            "question": RunnablePassthrough()
        }
        | prompt
        | model
        | StrOutputParser()
    )

    return chain, retriever


if __name__ == "__main__":
    #Load ChromaDB
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(persist_directory="chroma_store", embedding_function=embeddings)

    chain, retriever = build_chain(db)

    print("Tender Chatbot ready. Type your question (or 'exit' to quit).")

    while True:
        query = input("You: ")
        if query.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break

        try:
            #Run chain
            result = chain.invoke({"question": query})

            #Retrieve sources separately
            docs = retriever.get_relevant_documents(query)

            print(f"\nAI: {result}\n")
            print("Sources:")
            for i, d in enumerate(docs, 1):
                snippet = d.page_content[:300].replace("\n", " ")
                print(f"  {i}. {d.metadata.get('source', 'unknown')} "
                      f"(chunk {d.metadata.get('chunk_index')}) → {snippet}...\n")

        except Exception as e:
            print(f"Error: {e}\n")