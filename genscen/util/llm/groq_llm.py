import json
from enum import Enum

import dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

dotenv.load_dotenv()

# Initialize Groq LLM


class Model(Enum):
    KIMI_K2I = "moonshotai/kimi-k2-instruct-0905"
    GPT_OSS = "openai/gpt-oss-120b"
    LLAMA_3_3_70B = "llama-3.3-70b-versatile"
    LLAMA_3_1_8B = "llama-3.1-8b-instant"
    LLAMA_4_12B = "meta-llama/llama-guard-4-12b"


def run_llm(
    prompt: str, model: Model = Model.KIMI_K2I, temperature: float = 0.7
) -> str:
    llm = ChatGroq(model_name=model.value, temperature=temperature)
    response = llm.invoke(prompt)
    return response


# Define the expected JSON structure
# parser = JsonOutputParser(pydantic_object={
#     "type": "object",
#     "properties": {
#         "name": {"type": "string"},
#         "price": {"type": "number"},
#         "features": {
#             "type": "array",
#             "items": {"type": "string"}
#         }
#     }
# })

if __name__ == "__main__":
    # Create a simple prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """Extract product details into JSON with this structure:
            {{
                "name": "product name here",
                "price": number_here_without_currency_symbol,
                "features": ["feature1", "feature2", "feature3"]
            }}""",
            ),
            ("user", "{input}"),
        ]
    )

    # Create the chain that guarantees JSON output
    # chain = prompt | llm | parser
    chain = prompt | llm

    def parse_product(description: str) -> dict:
        result = chain.invoke({"input": description})
        print(json.dumps(result, indent=2))

    # Example usage
    description = """The Kees Van Der Westen Speedster is a high-end, single-group espresso machine known for its precision, performance, 
    and industrial design. Handcrafted in the Netherlands, it features dual boilers for brewing and steaming, PID temperature control for 
    consistency, and a unique pre-infusion system to enhance flavor extraction. Designed for enthusiasts and professionals, it offers 
    customizable aesthetics, exceptional thermal stability, and intuitive operation via a lever system. The pricing is approximatelyt $14,499 
    depending on the retailer and customization options."""

    parse_product(description)
