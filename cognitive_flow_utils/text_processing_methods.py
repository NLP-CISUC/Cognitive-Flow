import re
from typing import List


def split_into_steps(thinking_content: str) -> List[str]:
    """Split thinking content into individual reasoning steps."""
    raw_steps = thinking_content.split("\n\n")

    steps = []
    for step in raw_steps:
        if not step.strip():
            continue

        cleaned_step = step.strip()

        cleaned_step = re.sub(r"\s+", " ", cleaned_step)

        if cleaned_step:
            steps.append(cleaned_step)

    return steps
