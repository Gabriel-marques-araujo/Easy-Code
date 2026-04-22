from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import (
    DirectoryLoader,
    UnstructuredMarkdownLoader,
    UnstructuredPDFLoader,
    TextLoader,
)

loaders = {
    "**/*.md": UnstructuredMarkdownLoader,
    "**/*.pdf": UnstructuredPDFLoader,
    "**/*.txt": TextLoader,
}

docs = []
for glob_pattern, loader_cls in loaders.items():
    loader = DirectoryLoader(
        "./docs",
        glob=glob_pattern,
        loader_cls=loader_cls,
        show_progress=True
    )
    docs.extend(loader.load())

print(f"Arquivos carregados: {[doc.metadata['source'] for doc in docs]}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len,
    add_start_index=True
)

documents = text_splitter.split_documents(docs)

# Configurar embeddings
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={'normalize_embeddings': False}
)

# Criar e persistir vetorstore
db = Chroma.from_documents(
    documents,
    embedding,
    persist_directory="./chroma",
    collection_name="easyCode_docs"
)

print(f"Banco de dados vetorial criado: {len(documents)} chunks armazenados.")