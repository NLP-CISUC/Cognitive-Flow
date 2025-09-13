"""
Label Set Structure:

{
LABEL1: {
    criteria: "Why this label is assigned to this step",
    examples: ["Example 1", "Example 2"]
},
LABEL2: {
    criteria: "Why this label is assigned to this step",
    examples: ["Example 1", "Example 2"]
},
...
}

"""

import json
import os
import time
from cognitive_flow_utils.models_and_clients import Models, make_request_to_model
from cognitive_flow_utils.prompt_templates import ASK_FOR_LABEL_SET_PROMPT


class LabelExtractor:
    def __init__(self, model: Models | None):
        self.model = model
        self.last_response = None

    def extract_labels(self, steps_sample):
        assert self.model is not None, "Model is not set. "

        response = make_request_to_model(
            model=self.model,
            user_prompt="\n ".join(steps_sample),
            system_prompt=ASK_FOR_LABEL_SET_PROMPT,
            temperature=1.0,
        )

        self.last_response = response

        return response

    def parse_labels(self, labels_string=None):
        """
        Parse the labels string into a Python dictionary.
        """
        if labels_string is None:
            if self.last_response is None:
                raise ValueError(
                    "No labels string provided and no previous response available."
                )
            labels_string = self.last_response

        try:
            return json.loads(labels_string)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse labels string as JSON: {e}")

    def save_labels_to_file(self, filepath=None, labels=None):
        """
        Save labels to a JSON file.

        """
        if labels is None:
            labels = self.parse_labels()

        if filepath is None:
            # Create a timestamped filename
            timestamp = time.time()
            filepath = f"label-sets/labels_{self.model}_{timestamp}.txt"

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

        with open(filepath, "w") as f:
            json.dump(labels, f, indent=2)

        print(f"Labels saved to {filepath}")
        return filepath

    def load_labels_from_file(self, filepath):
        """
        Load labels from a JSON file.
        """
        try:
            with open(filepath, "r") as f:
                labels = json.load(f)
                # Store for consistency
                self.last_response = json.dumps(labels, indent=2)
                return labels
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to load labels from file as JSON: {e}")
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {filepath}")
