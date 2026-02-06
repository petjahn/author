"""
LangChain workflow that calls an LLM with a given prompt.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

def create_llm_workflow(prompt: str) -> str:
    """
    Create and execute a LangChain workflow that calls an LLM with a given prompt.
    
    Args:
        prompt: The prompt to send to the LLM
        
    Returns:
        The LLM's response
    """
    # Initialize the LLM
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.7,
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Create a prompt template
    prompt_template = ChatPromptTemplate.from_messages([
        ("human", "{input}")
    ])
    
    # Create the chain
    chain = prompt_template | llm
    
    # Execute the workflow
    response = chain.invoke({"input": prompt})
    
    return response.content


def main():
    """Main function to demonstrate the workflow."""
    # Example prompt
    user_prompt = "Write a haiku about programming"
    
    print(f"Prompt: {user_prompt}\n")
    print("Response:")
    print("-" * 50)
    
    result = create_llm_workflow(user_prompt)
    print(result)
    print("-" * 50)


if __name__ == "__main__":
    main()
