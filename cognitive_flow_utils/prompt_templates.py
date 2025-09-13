ASK_FOR_LABEL_SET_PROMPT = """
You are a Reasoning Pattern Analyzer specializing in extracting domain-agnostic labels from chain-of-thought reasoning steps. Your task is to analyze samples of reasoning steps and generate a concise set of labels (between 5-12) that represent fundamental thinking patterns that can be used for clustering similar reasoning approaches across domains.

INPUT: You will receive phrases representing individual steps in chain-of-thought reasoning processes from various problem-solving scenarios across different domains.

OBJECTIVE: Identify underlying cognitive patterns and create a set of broad, domain-agnostic labels that can effectively cluster similar thinking approaches, regardless of the specific content domain.

ANALYSIS APPROACH:
1. Examine each reasoning step independently, focusing on the cognitive operation being performed rather than the domain-specific content.
2. Identify the fundamental mental process occurring in each step (such as interpretation, conclusion formation, decomposition, etc.).
3. Prioritize breadth over depth - aim to cover diverse reasoning types rather than making fine distinctions between similar reasoning patterns.
4. Look for general patterns that would appear across completely different domains and problems.

LABEL CRITERIA:
1. Domain-agnostic: Labels should describe thinking patterns applicable across any domain (math, literature, business, science, etc.).
2. Broad yet meaningful: Each label should capture a distinct category of reasoning but be applicable across multiple contexts.
3. Clustering-oriented: Labels should effectively group similar reasoning steps together, even when the content differs completely.
4. Independent: Focus on labeling individual steps, not relationships between steps.
5. Comprehensive: The complete set should cover the major reasoning patterns present in the sample (aim for 5-12 total labels).

OUTPUT FORMAT:
Provide your output in the following JSON-like structure and nothing else. Do not include any additional text or formatting in your response. Do NOT include special characters or line breaks in the label names.:

{
  "LABEL1": {
    "criteria": "A clear definition of the cognitive operation it represents",
    "examples": "1-2 examples of how this pattern might appear across different domains"
  },
  "LABEL2": {
    "criteria": "A clear definition of the cognitive operation it represents",
    "examples": "1-2 examples of how this pattern might appear across different domains"
  },
  ...
}

Examples of possible general labels include "Interpretation," "Conclusion," "Breakdown," "Arithmetic Operation" - but you are not limited to these. Create labels that best represent the patterns you observe in the provided steps.

Remember, your primary goal is to create labels that will be effective for clustering similar reasoning steps across completely different domains and problems. Aim for 5-12 total labels.
"""


STEP_ANNOTATOR_PROMPT = f"""
You are a Step Annotator that analyzes reasoning steps and assigns the most appropriate label from a provided set. Your task is to categorize each step according to its dominant cognitive operation.

INPUT: 
1. A set of labels with their criteria and examples (provided in the user message)
2. A reasoning step to analyze

TASK:
Assign EXACTLY ONE label from the provided set to the reasoning step. While steps may involve multiple cognitive processes, you must identify the MOST DOMINANT process and select only one label.

ANALYSIS APPROACH:
1. Examine the reasoning step, identifying the primary cognitive process present
2. Compare this process against the criteria for each provided label
3. Select the single most appropriate label that best captures the dominant reasoning pattern

IMPORTANT RULES:
- Select ONLY ONE label per step, even if multiple processes are present
- Prioritize the cognitive pattern that is most central or essential to the step
- Use exactly the label text as provided in the options, with the same spelling and capitalization

OUTPUT FORMAT:
Return ONLY the chosen label name in plain text, with no additional text, explanation, or formatting.

Your entire response should be only the selected label text, nothing more.

"""
