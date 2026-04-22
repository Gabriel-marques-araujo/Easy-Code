import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Configurar API do Gemini
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_KEY:
    raise ValueError("GEMINI_API_KEY não encontrada no arquivo .env")

os.environ["GEMINI_API_KEY"] = GEMINI_KEY

# Configurar modelo Gemini
chat_model = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    temperature = 0.5,
    api_key=GEMINI_KEY
)

# Configurar embeddings
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={'normalize_embeddings': True},
    model_kwargs={'trust_remote_code': False}
)

# Carregar vetorstore
db = Chroma(
    persist_directory="./chroma",
    embedding_function=embedding,
    collection_name="easyCode_docs"
)

def format_docs(docs):
    return "\n\n".join([f"Fonte: {doc.metadata['source']}\nConteúdo: {doc.page_content}" for doc in docs])

def get_gemini_response(prompt, temperature=0.3):
    try:
        response = chat_model.invoke(prompt)
        return response.content.strip()
    except Exception as e:
        return f"Erro ao gerar resposta: {str(e)}"

def query_rag(question, temperature=0.3):
    relevant_docs = db.similarity_search(question, k=9)
    if not relevant_docs:
        return "Desculpe, não encontrei informações relevantes para sua pergunta."
    context = format_docs(relevant_docs)
    prompt = f"""
Você é um assistente especializado .


Contexto:
{context}

Pergunta: {question}

Resposta:
"""
    return get_gemini_response(prompt, temperature=temperature)

if __name__ == "__main__":
    print("--------------------------------------------")
    print("Asssitente de  Duvida")
    print("Digite 'sair' para encerrar.\n")
    while True:
        question = input("Você: ")
        if question.lower() == 'sair':
            print("Encerrando o chat. Até logo!")
            break
        resposta = query_rag(question)
        print(f"\nEasyCode: {resposta}\n")