# Making LLM-generated stories

Generate possible future scenarios using large language models (LLMs).

A project for https://apartresearch.com/sprints/the-ai-forecasting-hackathon-2025-10-31-to-2025-11-02

## Description

The projects like ai-2027 suggest some plausible trajectory of future.

On the other hand, having just one trajectory may not be sufficient to capture the range of possible futures. We can build a model, but it may miss some rare scenarios, which are not clearly described by the model. 
We can expect GPUs power steadily growth, but what would happen if tommorow we have a much more power/cost effective models? What if quantum computing suddenly becomes practical? What if we find suddenly find a breakthrough way to run all the AI's as one networked and much more powerful system?

To enable different possible futures, we can use LLMs to generate multiple stories about how the future might unfold. It may help us to explore a wider range of scenarios and be better at predicting unknownable unknowns.


## code structure

```
genscen/main.py - entrypoint
genscen/generators/ - code to generate scenarios using different methods
notebooks/ - image generation
forecats_tuning*/ - tune forecast based on a generated scenarios
scenarios*/
site*/ - site to make the generated stories available
util/ - utility functions
```

* - may be omitted due to a limited timeline