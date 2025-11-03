import dotenv
import loguru
import pandas as pd

from genscen.eval.eval import parse_scenario_info

# from genscen.generators.prompt_claude import generate_ai_timeline
# from genscen.generators.prompt_simple import generate_ai_timeline
from genscen.generators import experiment_gen_several, experiment_gen_single
from genscen.util.logs import setup_logging
from genscen.util.path import INFO_DIR, GEN_DIR

dotenv.load_dotenv()
setup_logging()


def add_scenario_info_columns(df: pd.DataFrame) -> pd.DataFrame:
    for index, row in df.iterrows():
        scenario_info = parse_scenario_info(row["text"])
        args = scenario_info.model_dump()

        for key, value in args.items():
            try:
                if type(value) in [list, dict]:
                    value = str(value)
                df.at[index, f"parsed_{key}"] = value
            except Exception as e:
                loguru.logger.error(
                    f"Error parsing scenario info for row {index}, key {key}: {e}"
                )

    return df


def experiment_some_scenario():
    df = experiment_gen_single.generate_timelines()
    # df = pd.read_csv(GEN_DIR / "scenarios_exp_gen_single.csv")

    df = add_scenario_info_columns(df)
    df.to_csv(INFO_DIR / "experiment_gen_single_parsed.csv", index=False)


def experiment_some_scenario_several():
    df = experiment_gen_several.generate_timelines()
    # df = pd.read_csv(GEN_DIR / "scenarios_exp_gen_several.csv")

    df = add_scenario_info_columns(df)
    df.to_csv(INFO_DIR / "experiment_gen_several_parsed.csv", index=False)


if __name__ == "__main__":
    # experiment_some_scenario()
    experiment_some_scenario_several()

    # for n in [20, 40, 60, 80]:
    #     prompt = PROMPT_TEMPLATE.format(n=n)
    #     loguru.logger.debug(f"Sending prompt to LLM: {prompt}")
    #     res = run_llm(prompt)

    #     loguru.logger.debug(f"LLM Response: {res}")
    #     print(res.content)

    # for probable in [True, False]:
    #     all_scenarios = []

    #     timelines = generate_ai_timeline()
    #     for timeline in timelines:
    #         loguru.logger.debug(f"Generated AI Timeline: {timeline}")
    #         print(timeline)

    #         scenario_info = parse_scenario_info(timeline)
    #         loguru.logger.debug(
    #             f"Parsed Scenario Info: {scenario_info.model_dump_json(indent=2)}"
    #         )
    #         print(scenario_info.model_dump_json(indent=2))
    #         all_scenarios.append(scenario_info.model_dump())

    #     # Do something with all_scenarios
    #     df = pd.DataFrame(all_scenarios)
    #     df.to_csv(f"generated_scenarios_prob{probable}.csv", index=False)
    #     print(df)
