"""Parse some properties from text (to make later table with comparison)."""

from typing import Literal

from pydantic import BaseModel

from genscen.util.llm.groq_llm_structure import run_llm_structured


class ScenarioInfo(BaseModel):
    scenario_probability: float
    ac95_year: int | Literal["unknown"]
    hlai_year: int | Literal["unknown"]
    sar_year: int | Literal["unknown"]
    ai_takeover_year: int | Literal["not predicted"]
    ai_takeover_scenario: str | Literal["unknown"]
    a_few_key_events: list[str]


PROMPT = f"""Extract information from the scenario description: 
- scenario_probability: float - relative probability (0-100) of the scenario occurring. 
- ac95_year: int | Literal["unknown"] - year when AIs automate 95% of coding tasks
- hlai_year: int | Literal["unknown"] - year of human level 
- sar_year: int | Literal["unknown"] - year whe AI have Superhuman AI Researcher abilities
- ai_takeover_year: int | Literal["not predicted"]
- ai_takeover_scenario: str | Literal["unknown"]
- a_few_key_events: list[str]

If year is mentioned as a range, take the middle year of the range.
Avoid making up information if not present in the text.
"""


def parse_scenario_info(text: str) -> ScenarioInfo:
    """Parse scenario info from text."""
    info = run_llm_structured(
        prompt=PROMPT + "\n\nScenario description:\n" + text,
        response_model=ScenarioInfo,
    )
    return info
