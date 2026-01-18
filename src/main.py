# -*- coding: utf-8 -*-
"""CampusGuide: RAG-Powered University Information System

A Retrieval-Augmented Generation system for answering academic questions
using LangChain, ChromaDB, and multiple LLMs with automated evaluation.
"""

import torch
import os
from google.colab import drive
from langchain_community.document_loaders import (
    WebBaseLoader,
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
from langchain_community.document_loaders import UnstructuredURLLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
import gc
import json
import time
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from bert_score import score as bert_score
from openai import OpenAI
from langchain_core.documents import Document

"""## Setting paths of datasets for Data Ingestion"""

# For local execution
other_datasets_root = "data"
# For Google Colab, uncomment and mount drive:
# from google.colab import drive
# drive.mount('/content/drive')
# other_datasets_root = "/content/drive/MyDrive/data"

# Listing all files
files = os.listdir(other_datasets_root)

# Reading the contents of each file
file_paths = []
for f in files:
    file_path = os.path.join(other_datasets_root, f)

    if os.path.isdir(file_path):
        continue

    file_paths.append(file_path)

"""## Data Loading and Spliting"""

# urls is used to fetch the data
urls = [
    'https://catalog.newhaven.edu/preview_program.php?catoid=34&poid=9596&returnto=2236'
]
print(f"Processing {len(urls)} web pages...")
# web_loader = WebBaseLoader(urls)
# all_documents = web_loader.load()


loader = UnstructuredURLLoader(urls=urls)
all_documents = loader.load()

for path in file_paths:
    # Skiping if file doesn't exist to prevent errors
    if not os.path.exists(path):
        print(f"Warning: File not found {path}")
        continue

    print(f"Loading file: {path}")

    try:
        if path.endswith(".pdf"):
            loader = PyPDFLoader(path)
            all_documents.extend(loader.load())

        elif path.endswith(".docx"):
            loader = Docx2txtLoader(path)
            all_documents.extend(loader.load())

        elif path.endswith(".txt"):
            # encoding='utf-8' is safer for text files
            loader = TextLoader(path, encoding="utf-8")
            all_documents.extend(loader.load())

        else:
            print(f"Unsupported file type: {path}")

    except Exception as e:
        print(f"Error loading {path}: {e}")

print(f"Total documents loaded (raw): {len(all_documents)}")



# Splitting
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=250,
    # separators=["\n\n", "\n", ".", " ", ""]
)

# Spliting all combined documents (Web + PDF + Docx + Txt)
docs = text_splitter.split_documents(all_documents)

print(f"Data split into {len(docs)} chunks.")

docs[0]

"""## Embeddings and Vector Store"""

embedding_model_name = "sentence-transformers/all-mpnet-base-v2"
model_kwargs = {'device': 'cpu'}

# Normalize for cosine similarity
encode_kwargs = {'normalize_embeddings': True}

embeddings = HuggingFaceEmbeddings(
    model_name=embedding_model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

# Creating Vector Store
vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

"""## 1. Llama-3-8B-Instruct



"""


"""## Download Llama-3-8B-Instruct model locally (for first time)"""

# !mkdir -p "/content/drive/MyDrive/llama_models/meta-llama-3-8b-instruct"
# model_id = "/content/drive/MyDrive/llama_models/meta-llama-3-8b-instruct"
# from huggingface_hub import snapshot_download
# snapshot_download(
#     repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
#     local_dir=model_id,
#     local_dir_use_symlinks=False
# )

# Path to downloaded LLM from google drive
# model_id = "/content/drive/MyDrive/llama_models/meta-llama-3-8b-instruct"

model_id="meta-llama/Meta-Llama-3-8B-Instruct"

# Quantization Config (Fits in Colab T4 GPU) for faster loading
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Loading Tokenizer & Model
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)

# Creating Pipeline
text_generation_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    model_kwargs={
        "temperature": 0.1,
        "do_sample": True,
        "top_p": 0.9,
    },
    return_full_text=False
)

llama3 = HuggingFacePipeline(pipeline=text_generation_pipeline)

"""### Llama-3 Specific Prompt"""

prompt_template_llama3 = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful University Assistant. Answer the question based ONLY on the given context. If you don't know, say "I don't know".<|eot_id|><|start_header_id|>user<|end_header_id|>

Context:
{context}

Question:
{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

prompt_llama3 = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template_llama3
)

def format_docs(docs):
    """Converts a list of LangChain Document objects into a single formatted string.
    
    Args:
        docs: List of LangChain Document objects
        
    Returns:
        Single string with all document contents joined by double newlines
    """
    return "\n\n".join(doc.page_content for doc in docs)


# This RAG pipeline does the following in sequence:
# 1. Takes a user question and passes it through a retriever.
# 2. The retriever returns relevant documents.
# 3. format_docs converts those documents into a readable text block.
# 4. Both "context" (retrieved text) and "question" are injected into prompt_llama3.
# 5. llama3 is the LLM model that generates the final answer.
# 6. StrOutputParser extracts the raw text response from the model output.
rag_chain_llama3 = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_llama3
    | llama3
    | StrOutputParser()
)

"""### Sample example for checking RAG is functioning or not"""

question = "What are the core courses required for the Data Science program?"
print(f"\nQuestion: {question}\n")

result = rag_chain_llama3.invoke(question)

print("Answer:")
print(result.strip())

"""## Mistral-7B-Instruct-v0.3

### Download Mistral-7B-Instruct-v0.3 model locally (for first time)
"""

# !mkdir -p "/content/drive/MyDrive/llm_models/mistral-7b-instruct-v0.3"

# model_id = "/content/drive/MyDrive/llm_models/mistral-7b-instruct-v0.3"
# from huggingface_hub import snapshot_download
# snapshot_download(
#     repo_id="mistralai/Mistral-7B-Instruct-v0.3",
#     local_dir=model_id,
#     local_dir_use_symlinks=False
# )

model_id = "/content/drive/MyDrive/llm_models/mistral-7b-instruct-v0.3"

# Quantization Config for faster loading
# We use NF4 (Normal Float 4) which is best for maintaining accuracy at 4-bit
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Loading Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

# Loading model
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    # device_map="cuda:0", # Explicitly force onto the first GPU
    device_map="auto", # Use 'auto' only if we have multiple GPUs
)

# Creating Pipeline
text_generation_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    model_kwargs={
        "temperature": 0.1,
        "do_sample": True,
        "top_p": 0.95,
    },
    return_full_text=False
)

mistral7b = HuggingFacePipeline(pipeline=text_generation_pipeline)

"""### Prompt Template (Optimized for Mistral)"""

prompt_template_mistral7b = """<s>[INST] You are a University Assistant. Answer the question strictly based on the provided context below.
If the info isn't there, say "I don't know".

CONTEXT:
{context}

QUESTION:
{question} [/INST]
"""

prompt_mistral7b = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template_mistral7b
)

def format_docs(docs):
    """Converts a list of LangChain Document objects into a single formatted string.
    
    Args:
        docs: List of LangChain Document objects
        
    Returns:
        Single string with all document contents joined by double newlines
    """
    return "\n\n".join(doc.page_content for doc in docs)

# This RAG pipeline does the following:
# 1. format_docs(): converts retrieved Document objects into a clean text block.
# 2. The chain feeds the user's question through RunnablePassthrough().
# 3. The retriever fetches relevant documents, which are formatted and injected as "context".
# 4. prompt_mistral7b combines the context + question into the model prompt.
# 5. mistral7b generates the answer.
# 6. StrOutputParser extracts the raw text response from the model output.
rag_chain_mistral7b = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_mistral7b
    | mistral7b
    | StrOutputParser()
)

"""### Sample example for checking RAG is functioning or not


"""

question = "What are the special courses for the Data Science program?"
print(f"\nQuestion: {question}\n")

result = rag_chain_mistral7b.invoke(question)

print("Answer:")
print(result.strip())

"""## 3. Phi-3-mini-4k-instruct

### Download Phi-3-mini-4k-instruct model locally (for first time)
"""

# from huggingface_hub import snapshot_download
# !mkdir -p "/content/drive/MyDrive/llm_models/Phi-3-mini-4k-instruct"
# snapshot_download(
#     repo_id="microsoft/Phi-3-mini-4k-instruct",
#     local_dir="/content/drive/MyDrive/llm_models/Phi-3-mini-4k-instruct",
#     local_dir_use_symlinks=False
# )

# Path to google drive (downloaded) model
model_id = "/content/drive/MyDrive/llm_models/Phi-3-mini-4k-instruct"

# Loading Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Loading Model
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="cuda",
    # device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=False,
)

# Creating Pipeline
text_generation_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    model_kwargs={
        "temperature": 0.1,
        "do_sample": True,
    },
    return_full_text=False
)

phi3 = HuggingFacePipeline(pipeline=text_generation_pipeline)

"""### Phi-3 Prompt Template"""

prompt_template_phi3 = """<|user|>
You are a helpful assistant for University course queries. Use the context below to answer.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}<|end|>
<|assistant|>
"""

prompt_phi3 = PromptTemplate(
    input_variables=["context", "question"],
    template=prompt_template_phi3
)

def format_docs(docs):
    """Converts a list of LangChain Document objects into a single formatted string.
    
    Args:
        docs: List of LangChain Document objects
        
    Returns:
        Single string with all document contents joined by double newlines
    """
    return "\n\n".join(doc.page_content for doc in docs)


# RAG pipeline for the Phi-3 model:
# 1. Retrieves relevant documents and formats them into a single context string.
# 2. Passes the user’s question through unchanged (RunnablePassthrough).
# 3. prompt_phi3 merges both context and question into the final prompt template.
# 4. phi3 generates the model response.
# 5 StrOutputParser extracts the plain text output from the model.

rag_chain_phi3 = (
{"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt_phi3
    | phi3
    | StrOutputParser()
)

"""### Sample example for checking RAG is functioning or not"""

question = "What are the special courses for the Data Science program?"
print(f"\nQuestion: {question}\n")

result = rag_chain_phi3.invoke(question)

print("Answer:")
print(result.strip())

"""### This is the API Based Meta-Llama-3-8B-Instruct but it has limitation for fetching daily quota"""

import os
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HUGGINGFACE_API_KEY", "YOUR_HUGGINGFACE_API_KEY_HERE"), # Set HUGGINGFACE_API_KEY environment variable
)

def query_rag(user_question):
    """Queries the RAG system using HuggingFace API endpoint.
    
    Retrieves relevant context and generates answer using Meta-Llama-3-8B-Instruct.
    
    Args:
        user_question: User's question string
        
    Returns:
        Generated answer from the LLM
    """
    print(f"Querying: {user_question}...")

    retrieved_docs = retriever.invoke(user_question)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])

    system_prompt = f"""
    You are a helpful assistant. Answer the user's question using only the context below.

    Context:
    {context_text}
    """

    completion = client.chat.completions.create(
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question}
        ],
        temperature=0.1,
    )

    return completion.choices[0].message.content

def llm_hallucination_rate(question, context, generated_answer):
    """Creates a prompt for evaluating hallucination in generated answers.
    
    Args:
        question: Original question
        context: Retrieved context documents
        generated_answer: Answer generated by the model
        
    Returns:
        Formatted prompt string for hallucination evaluation
    """
    prompt = f"""
    You are a strict hallucination evaluator.

    Given the following QUESTION, CONTEXT, and ANSWER, determine how well the answer is supported by the context.
    Return ONLY a number between 0 and 1.

    QUESTION:
    {question}

    CONTEXT:
    {context}

    ANSWER:
    {generated_answer}

    Scoring Guidelines:
    - 1.0 → Fully supported by the context (no hallucination).
    - 0.5 → Partially supported; some claims match the context, but others are missing or weakly grounded.
    - 0.0 → Unsupported; the answer includes information not found in the context or contradicts it.

    Rules:
    - Only return a numeric score (e.g., 0.0, 0.25, 0.73, 1.0).
    - No extra words, labels, or explanation.
    - Score must be between 0 and 1.

    Result:
    """

    return prompt

def course_alignment(question, ground_truth, generated_answer):
    """Creates a prompt for evaluating alignment between generated and ground truth answers.
    
    Args:
        question: Original question
        ground_truth: Expected correct answer
        generated_answer: Answer generated by the model
        
    Returns:
        Formatted prompt string for course alignment evaluation
    """
    prompt = f"""
    You are a strict evaluator. Compare the following *Generated Answer* to the *Ground Truth* and return a single numeric score between 0 and 1.

    Question:
    {question}

    Ground Truth:
    {ground_truth}

    Generated Answer:
    {generated_answer}

    Scoring Rules:
    - 1.0 → Fully correct; meaning and facts match the ground truth.
    - 0.5 → Partially correct; contains some correct facts but misses important details.
    - 0.0 → Incorrect; contradicts or lacks core facts from the ground truth.
    - Only return a number between 0 and 1 using decimals (e.g., 0.0, 0.25, 0.47, 1.0).
    - Do NOT include any words, explanations, or symbols — return ONLY the numeric score.

    Result:
    """

    return prompt

"""## Loading the PatronusAI Llama-3 Lynx 8B Instruct model"""

# Loading the PatronusAI Llama-3 Lynx 8B Instruct model.

"""
    This model is specifically optimized for hallucination detection and LLM-as-a-judge
    evaluations. PatronusAI trained it to better identify factual inconsistencies,
    unsupported claims, and reasoning errors in generated text.
    As a result:
    - It is more reliable at evaluating truthfulness compared to standard LLMs.
    - It provides more consistent, lower-variance judgments.
    - It is designed to flag hallucinations and assess answer quality in RAG pipelines.

    The tokenizer and model are loaded in bfloat16 with device_map="auto" for efficiency.
    We also set the pad_token to eos_token if missing, since many Llama-based
    models do not define a padding token natively.
"""

model_name = "PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

llama_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# Fixing padding if the tokenizer doesn't specify one
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def get_result(prompt):
    """Generates a response using the PatronusAI Llama-3 model.
    
    Args:
        prompt: Input prompt string
        
    Returns:
        Generated text response from the model
    """
    messages = [{"role": "user", "content": prompt}]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    )

    # Moving input tensors to model device
    inputs = {k: v.to(llama_model.device) for k, v in inputs.items()}

    outputs = llama_model.generate(
        **inputs,
        # max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

    generated = outputs[0][inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)

    return answer

"""### Helper function to get content (not document) from LangChain Document"""

def to_text(x):
    """Extracts text content from various document formats.
    
    Handles LangChain Documents, llama-index Documents, lists, and strings.
    
    Args:
        x: Document object, list, or string
        
    Returns:
        Extracted text as string
    """
    # LangChain Document
    if hasattr(x, "page_content"):
        return x.page_content

    # llama-index Document
    if hasattr(x, "text"):
        return x.text

    # list of documents
    if isinstance(x, list):
        return " ".join(to_text(i) for i in x)

    if isinstance(x, str):
        return x

    return str(x)

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

ambiguity_model_id = "PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct"

amb_tokenizer = AutoTokenizer.from_pretrained(ambiguity_model_id)
amb_model = AutoModelForCausalLM.from_pretrained(
    ambiguity_model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

AMBIGUITY_PROMPT = """
You are an evaluation model.
Your job is to detect ambiguity in a model's answer.

A response is **ambiguous** if:
- It is vague, unclear, or underspecified
- It contains hedging (maybe, might, could...)
- It lacks concrete facts
- It allows multiple interpretations

Rate the ambiguity on a scale of **0 to 1**:
- 0 = perfectly clear
- 1 = highly ambiguous

Respond ONLY with a number.

Answer to evaluate:
{answer}
"""

def patronus_ambiguity_score(answer):
    """Evaluates ambiguity in a generated answer using PatronusAI model.
    
    Args:
        answer: Generated answer text to evaluate
        
    Returns:
        Ambiguity score between 0 (clear) and 1 (highly ambiguous)
    """
    prompt = AMBIGUITY_PROMPT.format(answer=answer)

    inputs = amb_tokenizer(prompt, return_tensors="pt").to(amb_model.device)

    output = amb_model.generate(
        **inputs,
        max_new_tokens=8,
        temperature=0.0,
        do_sample=False
    )

    text = amb_tokenizer.decode(output[0], skip_special_tokens=True)

    # Extract number (0–1) from the tail
    import re
    matches = re.findall(r"0\.\d+|1\.0+|1", text)
    return float(matches[-1])

"""### Question sets with ground truth answers"""

QA_data = [
  {
    "question": "What are the specific project requirements for the Natural Language Processing (DSCI 6004) course?",
    "answer": "Group of 3 students; proposal + progress update + final report; topic must be new/extension of recent papers; cannot overlap with class assignments."
  },
  {
    "question": "What are the required textbooks for the Deep Learning (DSCI 6011) course?",
    "answer": "Dive Into Deep Learning (d2l.ai) and Deep Learning by Goodfellow et al. (deeplearningbook.org)."
  },
  {
    "question": "How is the 'Paper Presentation' component weighted in the grading for the NLP and Deep Learning courses?",
    "answer": "Paper Presentation = 5% in both NLP (6004) and Deep Learning (6011)."
  },
  {
    "question": "What are the key topics covered in the second half of the NLP course schedule?",
    "answer": "Week 8: Transformers, Week 10: Pretraining, Week 11: RLHF, Week 12: QA, Week 13: Code Generation, Week 14: Analysis & Explainability."
  },
  {
    "question": "What is the late policy for assignments in the Deep Learning (DSCI 6011) course?",
    "answer": "Late policy: Up to 4 hrs = 5% penalty; 1 day = 10%; each additional day = +10%."
  },
  {
    "question": "What are the standard operating hours for the Information Technology (IT) Support office?",
    "answer": "IT Support Hours: Mon–Fri 8:30am–4:30pm; Extended Fall/Spring: Mon–Fri 7:30am–7:30pm."
  },
  {
    "question": "What are the core courses required for the Data Science program?",
    "answer": "Core courses: 6001, 6002, 6003, 6004, 6007, 6011, plus Internship (6010) or Capstone (6051)."
  },
  {
    "question": "What are the special courses for the Data Science program?",
    "answer": "Special Topics include: Computer Vision, Leadership & Entrepreneurism, AI & Cybersecurity, Bayesian Data Analysis, Autonomous Vehicles I & II."
  },
  {
    "question": "What is the Bursar’s Office hours?",
    "answer": "Bursar’s Office: Mon–Fri 8:30am–4:30pm."
  },
  {
    "question": "What are the core courses required for the Business Analytics Program?",
    "answer": "Not available in provided documents."
  }
]

"""### Main evaluation of three models"""

model_info = [
    {"name" : 'Llama-3-8B-Instruct', "model" : rag_chain_llama3},
    {"name" : 'Mistral-7B-Instruct-v0.3', "model" : rag_chain_mistral7b},
    {"name" : 'Phi-3-mini-4k-instruct', "model" : rag_chain_phi3},
]

sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

def get_cosine_similarity(text1, text2):
    """Calculates cosine similarity between two text strings.
    
    Args:
        text1: First text string
        text2: Second text string
        
    Returns:
        Cosine similarity score between 0 and 1
    """
    emb1 = sbert_model.encode(text1, convert_to_tensor=True)
    emb2 = sbert_model.encode(text2, convert_to_tensor=True)
    return float(util.cos_sim(emb1, emb2).item())

def get_grounding(text1, text2):
    """Calculates grounding score between answer and context.
    
    Args:
        text1: Generated answer or document
        text2: Context or reference text
        
    Returns:
        Grounding score (cosine similarity) between 0 and 1
    """
    text1 = to_text(text1)
    text2 = to_text(text2)

    emb1 = sbert_model.encode(text1, convert_to_tensor=True)
    emb2 = sbert_model.encode(text2, convert_to_tensor=True)

    return float(util.cos_sim(emb1, emb2))

records = []

for qa in QA_data:
    row = {
        "Question": qa["question"],
        "Gold Answer": qa["answer"]
    }

    for model in model_info:
        name = model["name"]

        # if name == 'Llama-3-8B-Instruct':
        #     predicted = query_rag(qa["question"])
        # else:
        #     predicted = model['model'].invoke(qa["question"])

        predicted = model['model'].invoke(qa["question"])


        row[f"{name}_predicted"] = predicted

        factual_acc = get_cosine_similarity(predicted, qa["answer"])
        context = retriever.invoke(qa["question"])
        grounding = get_grounding(predicted, context)
        hallucination = get_result(llm_hallucination_rate(qa["question"], context, predicted))
        course_align = get_result(course_alignment(qa["question"], qa["answer"], predicted))
        ambiguity = patronus_ambiguity_score(predicted)

        row[f"{name}_factual_acc"] = round(factual_acc,4)
        row[f"{name}_grounding"] = round(grounding,4)
        row[f"{name}_course_align"] = course_align
        row[f"{name}_hallucination"] = hallucination
        row[f"{name}_ambiguity"] = ambiguity

        # allow API limits (sometimes)
        time.sleep(1)

    records.append(row)


df = pd.DataFrame(records)
df

df.to_csv("evaluation.csv", index=False)
print("\nSaved to evaluation.csv")

# from giskard.rag import generate_testset, KnowledgeBase

# # Load your data and initialize the KnowledgeBase
# # df = pd.read_csv("path/to/your/knowledge_base.csv")

# knowledge_base = KnowledgeBase.from_pandas(df, columns=["Question"])

# # # Generate a testset with 10 questions & answers for each question types (this will take a while)
# # testset = generate_testset(
# #     knowledge_base,
# #     num_questions=60,
# #     language='en',  # optional, we'll auto detect if not provided
# #     agent_description="A customer support chatbot for company X", # helps generating better questions
# # )