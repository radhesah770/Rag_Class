"""
now that we have knowledge base ready, We can have a rag system that retrieves relevant documents of the similaar intent
student from the knowledge base and generates answer based on those documents.

we will use groq llm to qna using this vdb

user --> query
query --> embed --> google gemini embedding model --> vector
query vector --> pinecone vdb --> retrieve relevant documents
Give ther relevant documents to the groq llm as an context --> answer
"""

from dotenv import load_dotenv
import os
from pinecone import Pinecone
from create_vectors import embed_text, vector_index
import streamlit as st
from groq import Groq

load_dotenv()

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
st.title("Phoenix RAG System for Student Knowledge Base")
st.subheader("Ask me questions about the Phoenix Student")

user_query = st.text_input("Ask a question about the Phoenix Student:")

send_btn = st.button("send")

system_prompt = {
"role" : "system",
"content" :  """
You are a helpful assistant that answer questions about Phoenix Student.
anything non relevant to the student should be ignored and politely sat that you don't know the answer.
"""
}

if send_btn and user_query:
    #Embed the user query
    query_vector = embed_text(user_query)

    #Retrieve relevant documents from Pinecone
    response = vector_index.query(
        vector = query_vector,
        top_k = 2, #Retrieve top 2 relevant documents
        include_metadata= True
    )

    #Extract the relevant documents
    similar_documents = ""
    for match in response["matches"]:
        similar_documents += match["metadata"]["text"] + "\n\n"

    #prepare the context for Groq LLM
    user_prompt = {
        "role": "user",
        "content": f""" Here is relevant documents fetched according to the user question.
Use this document to analyst and answer user query): {similar_documents}
Question:{user_query}"""
    }    

    #Generate answer using Groq LLM
    groq_response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[system_prompt,user_prompt],
        max_tokens=1500,
        temperature=0.7
    )

    result = groq_response.choices[0].message.content
    st.subheader("Answer:")
    st.write(result)
