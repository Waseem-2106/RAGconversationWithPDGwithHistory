##RAG QnA Conversation with PDF INcluding chat history

import streamlit as st
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader 
import os
 
from dotenv import load_dotenv
load_dotenv()
os.environ['HF_TOKEN']=os.getenv("HF_TOKEN")
embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L12-v2")


##Set up Streamlit
st.title("Conversation RAG with PDF uploads and chat history")
st.write("Upload Pdf's and chat with their content")

##Input the groq API KEY
api_key=st.text_input("Enter Your Groq API key:",type="password")

##Check if groq api key is provided
if api_key:
    llm=ChatGroq(groq_api_key=api_key,model_name="llama-3.1-8b-instant")

    ##Chat interface
    session_id=st.text_input("session ID", value="default_session")
    ##Statefully manage chat history
    if 'store' not in st.session_state:
        st.session_state.store={}

    uploaded_files=st.file_uploader("Choose a PDF file",type="pdf",accept_multiple_files=False)
    ##Process uploaded PDF"S
    if uploaded_files:
        documents=[]
        for uploaded_file in uploaded_files:
            temppdf=f"./temp.pdf"
            with open(temppdf,"wb") as file:
                file.write(uploaded_files.getvalue())
                file_name=uploaded_files.name

            loader=PyMuPDFLoader(temppdf)
            docs=loader.load()
            documents.extend(docs)
        ##Split the create embedding for the Documents
        text_splitter= RecursiveCharacterTextSplitter(chunk_size=5000,chunk_overlap=200)
        splits=text_splitter.split_documents(documents)
        vectorstore=Chroma.from_documents(documents=splits,embedding=embeddings)
        retriever= vectorstore.as_retriever()

        contextualize_q_system_prompt=(
        "Given a chat history and the latest user question"
        "which might refrerence context in the chat history"
        "formulate a standalone question which can be understood "
        "without the chat history. Do not answer the question."
        "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_system_prompt=ChatPromptTemplate.from_messages(
        [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human","{input}"),
        ]
        )
        history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualize_q_system_prompt)

        ##Answer question
        system_prompt=(
        "You are an asssistant for question-answering tasks."
        "Use the following pieces of retrieved context to answer"
        "the question. If you don't know the answer , say that you"
        "don't know. Use three sentences maximum and keep the " \
        "answer concise."
        "\n\n" 
        "{context}"
        )
        qa_prompt=ChatPromptTemplate.from_messages(
        [
        ("system",system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human","{input}"),
        ]
        )

        question_answer_chain=create_stuff_documents_chain(llm,qa_prompt)
        rag_chain=create_retrieval_chain(history_aware_retriever,question_answer_chain)


        def get_session_history(session_id: str) -> BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id]=ChatMessageHistory()

            return st.session_state.store[session_id]
        
        conversational_rag_chain=RunnableWithMessageHistory(
            rag_chain,get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )


        user_input=st.text_input("Your question:")
        if user_input:
            session_history=get_session_history(session_id)
            response=conversational_rag_chain.invoke(
                {"input": user_input},
                config={
                    "configurable":{"session_id":session_id}
                }
            )
            st.write(st.session_state.store)
            st.write("Assistant:", response['answer'])
            st.write("Chat History:", session_history.messages)


    else:
        st.warning("Please enter the GROQ API KEY")