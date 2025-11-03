"""Generating only several outputs simultaneously to increase diversity.

NB in the prompt:
"{AND_PROBABLE}"
"Try to be as diverse as possible in the timelines."

"""

import loguru
import pandas as pd
from pydantic import BaseModel

from genscen.util.llm.groq_llm import Model
from genscen.util.llm.groq_llm_structure import run_llm_structured
from genscen.util.path import GEN_DIR

PROMPT = """
# Comprehensive AI Timeline Generation Prompt

## Objective
Create 5 detailed{AND_PROBABLE} AI timelines that track the most significant technological and social developments in artificial intelligence from 2024 to 2100.

## Timeline Specifications
- **Time Range**: 2024-2100
- **Granularity**: Major milestones per year
- **Sections to Cover**:
  1. Technological Breakthroughs
  2. Societal Impact
  3. Economic Transformations
  4. Geopolitical AI Dynamics

## Content Guidelines
### Technological Breakthroughs
- Include advances in:
  * Large Language Models
  * Generative AI
  * Quantum AI
  * Neuromorphic Computing
  * AI Hardware Innovations
  * Robotics and Embodied AI

### Societal Impact
- Track developments in:
  * Employment and workforce transformation
  * Education systems
  * Healthcare innovations
  * Creative industries disruption
  * Social interaction and communication

### Economic Transformations
- Analyze:
  * AI-driven economic shifts
  * New industry emergence
  * Productivity changes
  * Investment trends
  * Startup ecosystem evolution

### Geopolitical AI Dynamics
- Examine:
  * National AI strategies
  * International collaboration
  * Technology race between major powers
  * AI as a geopolitical tool
  * Cross-border AI policy developments

## Formatting Requirements
- Use a clean, modern design
- Employ a color-coded system for different categories
- Include brief, impactful descriptions for each milestone
- Provide source citations where possible
- Create visual hierarchy with varying text sizes and weights

## Tone and Perspective
- Maintain an objective, fact-based approach
- Use neutral, academic language

## Additional Constraints
- Base predictions on current technological trajectories
- Acknowledge uncertainty in future projections

## Recommended Research Sources
1. Academic publications
2. Technology research reports
3. Government AI strategy documents
4. Leading AI research institutions
5. Reputable technology journalism

## Output Format
* Detailed markdown documents, each scenario should be a string (including next line symbol) about 1 page long.
* Try to be as diverse as possible in the timelines.
---

**Note to AI Assistant**: Approach this timeline with rigorous research, nuanced understanding, and a commitment to presenting a possible AI's potential trajectory.


"""


class SeveralResponses(BaseModel):
    scenario1: str
    scenario2: str
    scenario3: str
    scenario4: str
    scenario5: str
    


def _generate_ai_timelines(probable: bool = True) -> list[str]:
    prompt = PROMPT.format(AND_PROBABLE=" and probable" if probable else "")
    res = run_llm_structured(prompt=prompt, response_model=SeveralResponses)
    return [
        res.scenario1,
        res.scenario2,
        res.scenario3,
        res.scenario4,
        res.scenario5,
    ]


def generate_timelines() -> pd.DataFrame:
    texts = []

    for i in range(3):
        for probable in [True, False]:
            for model in [Model.KIMI_K2I, Model.GPT_OSS]:
                try:
                    loguru.logger.info(f"Generating TL with model={model.name}, iter={i}")
                    scenarios = _generate_ai_timelines(probable=probable)
                    loguru.logger.info(f"Generated {len(scenarios)} scenarios.")

                    for n, scenario in enumerate(scenarios):
                        texts.append(
                            {
                                "model": model.value,
                                "text": scenario,
                                "probable": probable,
                                "iteration_scenario": f"{i}_{n}",
                            }
                        )
                except Exception as e:
                    loguru.logger.error(
                        f"Error generating TL with model={model.name}, iter={i}: {e}"
                    )

            res = pd.DataFrame(texts)
            res.to_csv(GEN_DIR / f"scenarios_exp_gen_several.csv")

    return res
