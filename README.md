# 📄 PDF RAG Assistant

An AI-powered **PDF Question Answering application** built using **Python, Streamlit, LangChain, Hugging Face, and Chroma**.

The application allows users to upload a PDF document and ask questions about its content. The system processes the document, creates embeddings, stores them in a vector database, retrieves relevant information, and uses a language model to generate an answer based on the retrieved context.

---

## 🚀 Project Overview

This project implements a complete **Retrieval-Augmented Generation (RAG)** pipeline for querying information from PDF documents.

Instead of sending the entire PDF directly to a language model, the application follows these steps:

```text
PDF Upload
    ↓
PDF Document Loader
    ↓
Text Splitting
    ↓
Text Embeddings
    ↓
Chroma Vector Database
    ↓
Similarity Search
    ↓
Relevant Document Chunks
    ↓
Language Model
    ↓
Generated Answer
```

This approach allows the application to retrieve relevant information from the uploaded document before generating a response.

---

## ✨ Features

* 📄 Upload PDF documents
* 🔍 Extract text from PDF files
* ✂️ Split documents into smaller chunks
* 🧠 Generate vector embeddings
* 🗄️ Store document embeddings in Chroma
* 🔎 Retrieve relevant document chunks using similarity search
* 🤖 Generate answers using a Hugging Face language model
* 💬 Ask questions about the uploaded PDF
* 🌐 Streamlit-based user interface
* 🔐 API keys managed through environment variables

---

## 🛠️ Tech Stack

### Frontend / User Interface

* **Streamlit**

### Programming Language

* **Python**

### Generative AI

* **Hugging Face Transformers**
* **Hugging Face Hub**

### LLM Framework

* **LangChain**

### Document Processing

* **PyPDFLoader**
* **RecursiveCharacterTextSplitter**

### Embeddings

* **Hugging Face Embeddings**

### Vector Database

* **Chroma**

### Environment Management

* **python-dotenv**

---

## 🧠 RAG Pipeline

The project implements the following RAG workflow.

### 1. PDF Upload

The user uploads a PDF through the Streamlit interface.

```text
User
 ↓
Upload PDF
 ↓
Application
```

The uploaded file is temporarily stored so that it can be processed by the PDF loader.

---

### 2. PDF Loading

The application uses `PyPDFLoader` to read the uploaded PDF.

```text
PDF
 ↓
PyPDFLoader
 ↓
Documents
```

The PDF content is converted into LangChain document objects containing the extracted text and metadata.

---

### 3. Text Splitting

The extracted document is divided into smaller chunks using `RecursiveCharacterTextSplitter`.

```text
Large Document
      ↓
Text Splitter
      ↓
 ┌────┬────┬────┬────┐
 │ C1 │ C2 │ C3 │ C4 │
 └────┴────┴────┴────┘
```

Splitting the document into smaller pieces makes it possible to efficiently create embeddings and retrieve only the relevant sections.

---

### 4. Embedding Generation

Each document chunk is converted into a numerical vector using Hugging Face embeddings.

```text
Text Chunk
    ↓
Hugging Face Embedding Model
    ↓
Vector Representation
```

These vectors represent the semantic meaning of the document content.

---

### 5. Chroma Vector Database

The generated embeddings are stored in **Chroma**.

```text
Document Chunks
      ↓
   Embeddings
      ↓
     Chroma
```

Chroma is used to perform similarity-based retrieval when the user asks a question.

---

### 6. Question Processing

When the user enters a question, the question is processed and compared with the stored document embeddings.

```text
User Question
      ↓
Question Embedding
      ↓
Similarity Search
      ↓
Relevant Chunks
```

The most relevant sections of the uploaded document are retrieved.

---

### 7. Context Retrieval

The retrieved document chunks provide context for answering the user's question.

```text
Question
   +
Relevant PDF Content
   ↓
Context
```

Only the relevant information is passed to the language model instead of the entire document.

---

### 8. Answer Generation

The retrieved context and user's question are provided to the Hugging Face language model.

```text
Question
   +
Retrieved Context
   ↓
Hugging Face LLM
   ↓
Generated Answer
```

The final response is displayed through the Streamlit interface.

---

## 🏗️ Project Architecture

```text
                    ┌───────────────┐
                    │  User Uploads │
                    │      PDF      │
                    └───────┬───────┘
                            ↓
                    ┌───────────────┐
                    │ PyPDFLoader   │
                    └───────┬───────┘
                            ↓
                    ┌───────────────┐
                    │ Text Splitter │
                    └───────┬───────┘
                            ↓
                    ┌───────────────┐
                    │   Embeddings  │
                    └───────┬───────┘
                            ↓
                    ┌───────────────┐
                    │    Chroma     │
                    │ Vector Store  │
                    └───────┬───────┘
                            ↓
                     Similarity Search
                            ↓
                    ┌───────────────┐
                    │ Relevant Text │
                    │    Chunks     │
                    └───────┬───────┘
                            ↓
                    ┌───────────────┐
                    │ Hugging Face  │
                    │      LLM      │
                    └───────┬───────┘
                            ↓
                    ┌───────────────┐
                    │     Answer    │
                    └───────────────┘
```

---

## 💻 Using the Application

### Step 1 — Upload PDF

Upload the PDF document through the Streamlit interface.

### Step 2 — Process the Document

The application:

1. Loads the PDF.
2. Extracts the document content.
3. Splits the content into chunks.
4. Creates embeddings.
5. Stores the embeddings in Chroma.

### Step 3 — Ask Questions

Enter a question related to the uploaded document.

### Step 4 — Get the Answer

The system retrieves the most relevant document chunks and uses them as context for generating the answer.

---

## 🔄 Complete Workflow

```text
┌──────────────┐
│ Upload PDF   │
└──────┬───────┘
       ↓
┌──────────────┐
│ Load PDF     │
└──────┬───────┘
       ↓
┌──────────────┐
│ Split Text   │
└──────┬───────┘
       ↓
┌──────────────┐
│ Create       │
│ Embeddings   │
└──────┬───────┘
       ↓
┌──────────────┐
│ Store in     │
│ Chroma       │
└──────┬───────┘
       ↓
┌──────────────┐
│ User Query   │
└──────┬───────┘
       ↓
┌──────────────┐
│ Similarity   │
│ Search       │
└──────┬───────┘
       ↓
┌──────────────┐
│ Retrieve     │
│ Relevant     │
│ Chunks       │
└──────┬───────┘
       ↓
┌──────────────┐
│ Hugging Face │
│ LLM          │
└──────┬───────┘
       ↓
┌──────────────┐
│ Final Answer │
└──────────────┘
```

---

## 📌 Key Concepts Implemented

* Retrieval-Augmented Generation (RAG)
* PDF document processing
* Document loading
* Text chunking
* Recursive text splitting
* Text embeddings
* Vector databases
* Chroma vector store
* Similarity search
* Document retrieval
* Context-based LLM generation
* LangChain integration
* Hugging Face model integration
* Streamlit application development

---

## 🎯 Project Goal

The main goal of this project is to build a practical **document-based AI assistant** that can understand and answer questions from an uploaded PDF using a Retrieval-Augmented Generation pipeline.

The project demonstrates how document data can be transformed into searchable vector representations and then combined with a language model to generate context-aware responses.

---

## 👨‍💻 Author

**Maitri Prajapati**

IT Engineering Student
Interested in **Generative AI, Machine Learning, and Software Development**
