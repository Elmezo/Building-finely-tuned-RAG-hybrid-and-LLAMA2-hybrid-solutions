# ✅ الاستيرادات الصحيحة
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

# تحميل المتغيرات البيئية
load_dotenv()

# 1. تحميل المستند
textloader = TextLoader("./documents/llama2paper.md", encoding='utf-8')
documents = textloader.load()

# 2. تقسيم النص
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)
docs = text_splitter.split_documents(documents)

# 3. إنشاء Embeddings
embedding_function = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")

# 4. تخزين في Chroma
db = Chroma.from_documents(docs, embedding_function)
retriever = db.as_retriever(search_kwargs={"k": 1})

# 5. النموذج
llm = OllamaLLM(model="AIresearcher:latest")

# 6. ✅ الـ Prompt المكتوب يدويًا (استبدال hub.pull)
template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {input}

Helpful Answer:"""

retrieval_qa_chat_prompt = PromptTemplate.from_template(template)

# 7. بناء السلسلة (Chains)
combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

# 8. الأسئلة والإجابات
res = rag_chain.invoke({"input": "What is the Table of Content for the paper 'Llama 2: Open Foundation and Fine-Tuned Chat Models'?"})
answer = res['answer']

res = rag_chain.invoke({"input": "How has Llama 2 improved model convergence speed during training?"})

print(answer)