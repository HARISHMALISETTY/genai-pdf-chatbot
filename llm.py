
import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env
load_dotenv()

# Read Groq API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Initialize Groq client
client = Groq(api_key=api_key)


def generate_answer(question, context):
    """
    Generate an answer using the retrieved PDF context.
    """

    system_prompt = """
    You are an AI assistant that answers questions
    using the provided document context.

    Follow these rules:
    1. Answer only using the provided context.
    2. Do not make up information.
    3. If the answer is not available in the context,
       clearly say that the information is not available.
    4. Give clear and simple answers.
    """

    user_prompt = f"""
    Document Context:
    {context}

    User Question:
    {question}

    Provide an answer based on the document context.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        max_completion_tokens=500
    )

    answer = response.choices[0].message.content

    return answer
