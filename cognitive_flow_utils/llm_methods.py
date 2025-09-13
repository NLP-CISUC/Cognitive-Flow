from enum import Enum
import json
import os
from openai import OpenAI
from cognitive_flow_utils.prompt_templates import (
    ASK_FOR_LABEL_SET_PROMPT,
    STEP_ANNOTATOR_PROMPT,
)
import numpy as np
from groq import Groq
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from cognitive_flow_utils.models_and_clients import Models, make_request_to_model
import time


def request_set_of_labels(
    steps: np.ndarray, n_samples=100, model=Models.DEEPSEEK_V3_671B
):

    # Sample from the steps
    sampled_steps = np.random.choice(steps, n_samples, replace=False)

    chat_completion = make_request_to_model(
        model=model,
        system_prompt=ASK_FOR_LABEL_SET_PROMPT,
        user_prompt=", ".join(sampled_steps),
    )
    return chat_completion


def get_step_label(step: str, labels_dict: str, model: Models) -> str:
    # Format the labels information for the prompt
    # Create the user message with both labels and step
    user_message = f"""
Here are the available labels with their criteria and examples:

{labels_dict}

Please analyze and label the following reasoning step with EXACTLY ONE label:

"{step}"
"""

    picked_label = None

    while picked_label is None:

        try:
            # Make a completion request
            response = make_request_to_model(
                model=model,
                system_prompt=STEP_ANNOTATOR_PROMPT,
                user_prompt=user_message,
                max_tokens=50,
            )

            # Correctly access and return the content
            label = response.strip()

            # Check if the label is in the provided set
            if label not in labels_dict:
                print("Label not in the provided set. Repeating prompt.")
                continue

            picked_label = label

        except Exception as e:
            print(f"Error getting label: {e}")

            # if error code 429, sleep for 60 seconds
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                time.sleep(61)
                continue

    return picked_label
