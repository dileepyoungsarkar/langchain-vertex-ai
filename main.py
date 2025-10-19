import os
from dotenv import load_dotenv
from langchain_google_vertexai import ChatVertexAI
from langchain_core.messages import HumanMessage

# 1. Load variables from .env file
load_dotenv()

# 2. Retrieve configuration from environment variables
PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = os.getenv("LOCATION")
MODEL_NAME = os.getenv("MODEL_NAME")

# 3. Initialize the Chat Model, passing the Project ID and Location explicitly
# Using ChatVertexAI is the idiomatic way for the google_vertexai provider.
llm = ChatVertexAI(
    model=MODEL_NAME,
    project=PROJECT_ID,
    location=LOCATION,
    # Optional: set a low temperature for factual queries
    temperature=0.0 
)

# 4. Invoke the model
print(f"Querying model: {MODEL_NAME} in project: {PROJECT_ID}...")
response = llm.invoke([HumanMessage(content="What is capital of Telangana?")])

# 5. Print the result
# For simple output, print the content
print("\n--- Model Response ---")
print(response.content)

# If you were in a notebook, you could use a pretty print function, 
# but for a script, direct print is standard.
# Note: The .pretty_print() method from your original snippet is not 
# a standard LangChain method, but .content is the correct property.

print("----------------------")