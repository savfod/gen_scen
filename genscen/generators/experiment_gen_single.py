"""Generating only a single output as a baseline."""

import loguru
import pandas as pd

from genscen.util.llm import run_llm
from genscen.util.llm.groq_llm import Model
from genscen.util.path import GEN_DIR

PROMPT = """
# Comprehensive AI Timeline Generation Prompt

## Objective
Create a detailed AI timeline that track the most significant technological and social developments in artificial intelligence from 2024 to 2100.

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
* Detailed markdown document
---

**Note to AI Assistant**: Approach this timeline with rigorous research, nuanced understanding, and a commitment to presenting a possible AI's potential trajectory."""


def generate_timelines() -> pd.DataFrame:
    texts = []

    for i in range(5):
        for model in [Model.KIMI_K2I, Model.GPT_OSS, Model.LLAMA_3_3_70B]:
            # for model in [Model.KIMI_K2I, Model.GPT_OSS, Model.LLAMA_3_3_70B, Model.LLAMA_3_1_8B, Model.LLAMA_4_12B]:
            # for model in [Model.LLAMA_3_3_70B, Model.LLAMA_3_1_8B, Model.LLAMA_4_12B]:
            for temperature in [0.0, 0.5, 1.0]:
                try:
                    loguru.logger.info(
                        f"Generating TL with model={model.name}, t={temperature}, iter={i}"
                    )
                    response = run_llm(PROMPT, model=model, temperature=temperature)
                    texts.append(
                        {
                            "model": model.value,
                            "temperature": temperature,
                            "text": response.content,
                            "iteration": i,
                        }
                    )
                except Exception as e:
                    loguru.logger.error(
                        f"Error generating TL with model={model.name}, t={temperature}, iter={i}: {e}"
                    )

        res = pd.DataFrame(texts)
        res.to_csv(GEN_DIR / f"scenarios_exp_gen_single.csv")

    return res
