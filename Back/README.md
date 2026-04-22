# 🤖 Easy Code

Assistente inteligente que utiliza **RAG (Retrieval-Augmented Generation)** para ajudar pessoas a aprender a programar e tirar dúvidas sobre código com o auxílio de IA.

## 📖 Sobre

O Easy Code é uma ferramenta que combina uma base de conhecimento vetorial com o modelo **Gemini** do Google para responder perguntas sobre programação. Você adiciona documentos (Markdown, PDF, TXT) na pasta `docs/`, cria a base vetorial e pode interagir com o assistente via terminal.

**Funcionalidades atuais:**
- Responde dúvidas sobre programação com base nos documentos fornecidos
- Suporta documentos em Markdown, PDF e TXT
- Utiliza busca semântica (ChromaDB + HuggingFace Embeddings) para encontrar contexto relevante
- Gera respostas com o modelo Gemini 2.5 Flash


## 🛠️ Tecnologias

- **Python 3.12+**
- **LangChain** — orquestração de LLM e RAG
- **Google Gemini** — modelo de linguagem para geração de respostas
- **ChromaDB** — banco de dados vetorial
- **HuggingFace Embeddings** (`all-MiniLM-L6-v2`) — geração de embeddings
- **Unstructured** — carregamento de documentos

## 🚀 Como usar

### 1. Clone o repositório

```bash
git clone  https://github.com/Gabriel-marques-araujo/Easy-Code.git

```

#### 2. instalar uv

```
# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# pip
pip install uv

```

### 3. Instalando Dependências

```
uv sync --all-extras
```