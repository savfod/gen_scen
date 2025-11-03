import json
from enum import Enum
from typing import Literal

import dotenv
from groq import Groq
from pydantic import BaseModel

dotenv.load_dotenv()

client = Groq()


class Model(Enum):
    """LLMs with enabled structured outputs in groq."""

    KIMI_K2I = "moonshotai/kimi-k2-instruct-0905"
    GPT_OSS = "openai/gpt-oss-120b"
    LLAMA_4_SCOUT = "meta-llama/llama-4-scout-17b-16e-instruct"


def run_llm_structured(
    prompt: str, response_model: BaseModel, model: Model = Model.KIMI_K2I
) -> BaseModel:
    response = client.chat.completions.create(
        model=model.value,
        messages=[
            {
                "role": "system",
                "content": "Extract structured information from the text.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "structured_response",
                "schema": response_model.model_json_schema(),
            },
        },
    )

    structured_response = response_model.model_validate(
        json.loads(response.choices[0].message.content)
    )
    return structured_response


if __name__ == "__main__":

    class ProductReview(BaseModel):
        product_name: str
        rating: float
        sentiment: Literal["positive", "negative", "neutral"]
        key_features: list[str]

    response = client.chat.completions.create(
        model="moonshotai/kimi-k2-instruct-0905",
        # model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "system",
                "content": "Extract product review information from the text.",
            },
            {
                "role": "user",
                "content": "I bought the UltraSound Headphones last week and I'm really impressed! The noise cancellation is amazing and the battery lasts all day. Sound quality is crisp and clear.",
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "product_review",
                "schema": ProductReview.model_json_schema(),
            },
        },
    )

    review = ProductReview.model_validate(
        json.loads(response.choices[0].message.content)
    )
    print(json.dumps(review.model_dump(), indent=2))
