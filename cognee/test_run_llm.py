import asyncio
import os
from dotenv import load_dotenv
import cognee  # your local repo

# Load your Azure keys
load_dotenv()

os.environ["AZURE_OPENAI_API_KEY"] = os.getenv("AZURE_OPENAI_API_KEY")
os.environ["AZURE_OPENAI_ENDPOINT"] = os.getenv("AZURE_OPENAI_ENDPOINT")
os.environ["AZURE_OPENAI_MODEL"] = os.getenv("AZURE_OPENAI_MODEL", "gpt-4o")
os.environ["AZURE_OPENAI_API_VERSION"] = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
# os.environ["AZURE_EMBEDDING_MODEL"] = os.getenv("AZURE_EMBEDDING_MODEL", "text-embedding-ada-002")

os.environ["EMBEDDING_MODEL"] = os.getenv("EMBEDDING_MODEL", "azure/text-embedding-2-large")
os.environ["EMBEDDING_PROVIDER"] = os.getenv("EMBEDDING_PROVIDER", "openai")
os.environ["EMBEDDING_API_KEY"] = os.getenv("EMBEDDING_API_KEY")
os.environ["EMBEDDING_ENDPOINT"] = os.getenv("EMBEDDING_ENDPOINT")
# os.environ["EMBEDDING_API_VERSION"] = os.getenv("EMBEDDING_API_VERSION", "2023-12-01-preview")
os.environ["EMBEDDING_DIMENSION"] = os.getenv("EMBEDDING_DIMENSION", "3072")
print("Cognee module path:", cognee.__file__)

async def main():
    print("Adding text to Cognee...")

    await cognee.add("Albert Einstein developed the theory of relativity.")

    print("Building knowledge graph...")
    await cognee.cognify()

    print("Searching...")
    results = await cognee.search("Who developed the theory of relativity?")

    print("Results:")
    for r in results:
        print(r)


if __name__ == "__main__":
    asyncio.run(main())
