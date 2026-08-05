import json
from typing import Literal , Optional
from pydantic import BaseModel , Field

from minsearch import Index
from gitsource import GithubRepositoryDataReader , chunk_documents
from openai import OpenAI
import os
gemini_openai_client = OpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )



class Reference(BaseModel):
    doc_id : str = Field(description="referemce to FAQ `id` field that contains the answer")


class RAGResponse(BaseModel):
    """ 
    this model provide a structured answer with metadata about the response,
    including confidence, categorization, and follow up suggestions.
    """


    answer : Optional[str] = Field(None,description="the main answer to the user question")
    found_answer : bool = Field(description="true if answer is found, false otherwise")
    confidence : float = Field(description="confidence scores from 0.0 to 1.0 including how certain are we of the answer")
    confidence_explanation : str = Field(description="explaintion about the confidence")
    
    answer_type : Literal["how-to" , "explanation" , "troubleshooting" , "comparison" , "reference"] = Field(description="the category of the answer")
    followup_questions: list[str] = Field(description="suggest a follow-up question the user might want to ask")
    references : list[Reference]


def initialize_index():
    reader = GithubRepositoryDataReader(
    repo_name="docs",
    repo_owner="evidentlyai",
    allowed_extensions={'md','mdx'},
    )
    files = reader.read()


    parsed_docs = [doc.parse() for doc in files]
    chucked_docs = chunk_documents(parsed_docs , size=3000 ,step=1500)

    index = Index(
    text_fields=["content" , "description" , "title"],
    keyword_fields=["filename"]
    )
    index.fit(docs=chucked_docs)

    print(f"indexed {len(chucked_docs)} chunks from {len(files)} documents")
    return index


RAG_INSTRUCTIONS = """
you are a documentation assistant. answer the QUESTION based on the CONTEXT from our documentation

Use only facts from the CONTEXT when answering.
If the answer isn't in the CONTEXT, say so.

If you don't find the answer, set 'answer' to None


""" 

RAG_PROMPT_TEMPLATE= """
<QUESTION>
{question} 
</QUESTION>


<CONTEXT>
{context}
</CONTEXT>
""".strip()


class RAG:
    def __init__(self , index 
                 , llm_client 
                 , output_type = RAGResponse 
                 , rag_instruction = RAG_INSTRUCTIONS 
                 , model_name="gemini-3-flash-preview"
        ):

        self.index = index
        self.llm_client = llm_client

        self.output_type = output_type
        self.rag_instruction = rag_instruction 
        self.model_name = model_name

    

    def search(self,query):
        results = self.index.search(query , num_results=5)
        return results


    def build_prompt(self,question , search_results):
        context = json.dumps(search_results , indent=2)
        return RAG_PROMPT_TEMPLATE.format(
            question=question,
            context = context
        )

    def llm(self , user_prompt):

        messages = []

        if RAG_INSTRUCTIONS is not None:
            messages.append({"role": "system", "content": RAG_INSTRUCTIONS})

        messages.append({"role": "user", "content": user_prompt})
        
        
        response = self.llm_client.beta.chat.completions.parse(
            model=self.model_name,
            messages=messages,
            response_format=self.output_type,
        )
        return response.choices[0].message.parsed


        



    def rag(self , question):
        search_results = self.search(question)
        prompt = self.build_prompt(question , search_results)
        answer = self.llm(prompt)
        return answer