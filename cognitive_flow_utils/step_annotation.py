from cognitive_flow_utils.models_and_clients import Models, make_request_to_model
from cognitive_flow_utils.prompt_templates import STEP_ANNOTATOR_PROMPT


class StepAnnotator:
    def __init__(self, model: Models, label_set):
        self.model = model
        self.label_set = label_set

    def annotate_single_step(self, step):
        user_message = f"""
Here are the available labels with their criteria and examples, do not use other labels not in here:
{self.label_set}
Please analyze and label the following reasoning step with EXACTLY ONE label from the provided set:
"{step}"
"""
        label = None
        tries = 0

        while label is None and tries < 5:
            response = make_request_to_model(
                model=self.model,
                user_prompt=user_message,
                system_prompt=STEP_ANNOTATOR_PROMPT,
                temperature=1.0,
                max_tokens=50,
            )

            print(f"Response: {response}")

            # Check if the label is in the provided set
            if response not in self.label_set:
                tries += 1
            else:
                label = response

        return label

    def annotate_steps(self, steps):
        annotations = []

        for step in steps:
            annotation = self.annotate_single_step(step)
            annotations.append(annotation)

        return annotations
