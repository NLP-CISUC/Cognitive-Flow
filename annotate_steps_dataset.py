from cognitive_flow_utils.models_and_clients import Models
import pandas as pd
from cognitive_flow_utils.llm_methods import request_set_of_labels
import os
from tqdm import tqdm
from cognitive_flow_utils.step_annotation import StepAnnotator
import time

# Configuration for the annotation process
# ------------------------------------------------------
STEPS_DATASET_PATH = (
    "./mmlu-joint-math-datasets/mmlu-ds-distilled-qwen-14b-all_backup.csv"
)

# Whether to extract labels using the Label Extractor LLM, or use the predefined set
EXTRACT_LABELS = False

# No steps provided to Label Extractor LLM
NO_STEP_SAMPLES_FOR_LABEL_EXTRACTION = 1000

# Model for extracting the label set
LABEL_EXTRACTOR_MODEL = Models.DEEPSEEK_V3_671B

# Model for annotating the steps
STEP_ANNOTATOR_MODEL = Models.GEMMA3_27B

# Batch size for processing steps
BATCH_SIZE = 10

# Predefined labels to use if EXTRACT_LABELS is False
PREDF_LABELS = """
{\n  "Interpretation": {\n    "criteria": "Understanding or explaining the meaning of a given statement or problem",\n    "examples": "1. \'Alternatively, maybe a function that is constant?\' 2. \'The problem says \\"the number of people who can sit in each section,\\" so seats and people here are equivalent.\'"\n
    },\n  "Conclusion": {\n    "criteria": "Drawing a final inference or decision based on reasoning",\n    "examples": "1. \'Therefore, the answer is 35, which is in the options.\' 2. \'So yes, red is 200. Blue is red minus 20, so 180.\'"\n
    },\n  "Breakdown": {\n    "criteria": "Decomposing a problem into smaller, more manageable parts",\n    "examples": "1. \'Let me break this down step by step.\' 2. \'First, I need to determine the rate at which the worker is producing parts.\'"\n
    },\n  "Arithmetic Operation": {\n    "criteria": "Performing basic mathematical calculations such as addition, subtraction, multiplication, or division",\n    "examples": "1. \'Total is 200 + 180 + 360.\' 2. \'Compute 8,193.082203 * 1.6386164406.\'"\n
    },\n  "Verification": {\n    "criteria": "Checking the correctness of a previous step or conclusion",\n    "examples": "1. \'Let me verify that again to make sure I didn\'t make a mistake.\' 2. \'Just to ensure no calculation errors, let me do the multiplication again.\'"\n
    },\n  "Hypothesis Testing": {\n    "criteria": "Proposing and evaluating potential solutions or scenarios",\n    "examples": "1. \'Alternatively, maybe the base doesn\'t matter here because the equation might hold true regardless of the base.\' 2. \'Wait, maybe the problem is referring to something else, like the number of seats versus the number of people?\'"\n
    },\n  "Logical Deduction": {\n    "criteria": "Applying logical reasoning to derive conclusions from premises",\n    "examples": "1. \'If John starts first, each shift is still 2 days.\' 2. \'Since c > 0, ln c is defined.\'"\n
    },\n  "Estimation": {\n    "criteria": "Approximating values or results when exact calculation is complex or unnecessary",\n    "examples": "1. \'Let\'s round 999 up to 1,000, that should be a good approximation.\' 2. \'Maybe rounding them to the nearest hundred would make it easier.\'"\n
    },\n  "Comparison": {\n    "criteria": "Evaluating the similarities or differences between options or scenarios",\n    "examples": "1. \'Comparing both lists, the common times are: 6:00 a.m., 7:15 a.m., 8:30 a.m., etc.\' 2. \'Looking at the options given: $32.30 is the first option.\'"\n
    },\n  "Problem Restatement": {\n    "criteria": "Rephrasing the problem to ensure understanding or focus",\n    "examples": "1. \'Okay, so the problem is about predicting the number of votes candidate A would receive based on a survey.\' 2. \'The question is asking how many years are there in a decade.\'"\n
    },\n  "Formula Application": {\n    "criteria": "Using mathematical formulas or theorems to solve problems",\n    "examples": "1. \'Using the formula for the vertex of a quadratic equation ax² + bx + c, which is at -b/(2a).\' 2. \'Heron\'s formula states that the area is sqrt[s(s - a)(s - b)(s - c)].\'"\n
    },\n  "Error Checking": {\n    "criteria": "Identifying and correcting mistakes in reasoning or calculation",\n    "examples": "1. \'Wait, but in my thinking process above, I concluded that 62 is the correct answer, but then in the final answer, I wrote 72.\' 2. \'Hmm, but let me double-check my steps to make sure I didn\'t make any mistakes.\'"\n
    }\n
}
"""
# ------------------------------------------------------




def main():
    print(f"Loading steps dataset from {STEPS_DATASET_PATH}")
    df = pd.read_csv(STEPS_DATASET_PATH)
    assert "step" in df.columns, "The dataset must contain a 'step' column."

    # Convert the label column to string type before annotation
    if 'label' in df.columns:
        df['label'] = df['label'].astype(str)
    else:
        # Create the column if it doesn't exist
        df['label'] = ''

    # Create a backup of the original file
    backup_path = STEPS_DATASET_PATH.replace(".csv", "_backup.csv")
    df.to_csv(backup_path, index=False)
    print(f"Backup created at {backup_path}")

    steps_to_annotate = df["step"].values.tolist()

    total_steps = len(steps_to_annotate)

    print(f"Found {total_steps} steps that need annotation")

    if total_steps == 0:
        print("No steps need annotation, all steps already have labels.")
        return STEPS_DATASET_PATH

    if EXTRACT_LABELS:
        # Extract a sample of steps for label set generation
        sample_size = min(NO_STEP_SAMPLES_FOR_LABEL_EXTRACTION, total_steps)

        print(f"Generating label set from {sample_size} sample steps...")
        labels = request_set_of_labels(
            steps=steps_to_annotate,
            n_samples=sample_size,
            model=LABEL_EXTRACTOR_MODEL,
        )

        print("Labels extracted:\n", labels)

        os.makedirs("label-sets", exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        labels_file = f"label-sets/labels_{LABEL_EXTRACTOR_MODEL}_{timestamp}.txt"

        with open(labels_file, "w", encoding="utf-8") as f:
            f.write(labels)

        print(f"Labels saved to {labels_file}")
    else:
        # Use predefined labels
        labels = PREDF_LABELS

        print("Using predefined labels.")

    # Create step annotator with the generated label set
    step_annotator = StepAnnotator(
        model=STEP_ANNOTATOR_MODEL, label_set=labels)

    print(f"Annotating {total_steps} steps in batches of {BATCH_SIZE}")

    # progress bar
    progress_bar = tqdm(total=total_steps, desc="Annotating steps")

    for batch_start in range(0, total_steps, BATCH_SIZE):
        
        batch_end = min(batch_start + BATCH_SIZE, total_steps)
        batch_steps = steps_to_annotate[batch_start:batch_end]
        annotations = step_annotator.annotate_steps(batch_steps)
        
        for i, annotation in enumerate(annotations):
            actual_index = batch_start + i
            if actual_index < len(df):
                df.at[actual_index, "label"] = annotation
                progress_bar.update(1)

    progress_bar.close()

    # Save results to original file
    df.to_csv(STEPS_DATASET_PATH, index=False)
    print(f"Annotation complete! Results saved to {STEPS_DATASET_PATH}")
    print(f"All {total_steps} steps have been annotated")

    return STEPS_DATASET_PATH


if __name__ == "__main__":
    main()
