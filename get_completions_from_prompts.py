from cognitive_flow_utils.dataset_utils import (
    complete_missing_reasoning,
    get_answers_to_prompt_dataset,
)
from cognitive_flow_utils.models_and_clients import Models
import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Config
# -----------------------------------------------------

# Dataset with the prompts for the LLM under eval
PROMPT_DATASET = "./hs_maths_prompts.csv"

# Model to evaluate
EVAL_MODEL = Models.DEEPSEEK_R1_DQWEN_14B

# Sampling params
TEMPERATURE = 0.0
# -----------------------------------------------------


def main():
    file = get_answers_to_prompt_dataset(
        prompt_dataset=PROMPT_DATASET,
        model=EVAL_MODEL,
        temperature=TEMPERATURE,
        # ADD other params...
    )
    complete_missing_reasoning(
        csv_file_path=file,
        model=EVAL_MODEL,
        temperature=TEMPERATURE,
        # ADD other params...
    )


if __name__ == "__main__":
    main()
