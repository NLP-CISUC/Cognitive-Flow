import time  # Add this import at the top of the file if not already present
import csv
from cognitive_flow_utils.models_and_clients import Models
from cognitive_flow_utils.text_processing_methods import split_into_steps
import pandas as pd
from cognitive_flow_utils.llm_methods import make_request_to_model


def build_prompts_dataset(prompts, ground_truth, output_file):
    """
    Builds a csv dataset with prompt_id, prompt, ground_truth, reasoning, and final_answer columns.
    reasoning and final_answer columns are empty.
    """

    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["prompt_id", "prompt", "ground_truth", "reasoning", "final_answer"]
        )

        for i, (prompt, gt) in enumerate(zip(prompts, ground_truth)):
            writer.writerow([i, prompt, gt, "", ""])

    print(f"Prompts dataset created at {output_file}")


def get_answers_to_prompt_dataset(
    prompt_dataset,
    model: Models = Models.DEEPSEEK_R1_671B,
    temperature=1.0,
    system_prompt: str = "",
):
    """
    Processes a CSV prompt dataset file to get model-generated reasoning and answers.
    """
    import time
    from tqdm import tqdm
    import os

    # Read prompts from CSV file
    df = pd.read_csv(prompt_dataset)
    prompt_column = "prompt"

    # Explicitly set columns to object dtype to handle text content
    if "final_answer" in df.columns:
        df["final_answer"] = df["final_answer"].astype(object)
    else:
        df["final_answer"] = pd.Series(dtype=object)

    if "reasoning" in df.columns:
        df["reasoning"] = df["reasoning"].astype(object)
    else:
        df["reasoning"] = pd.Series(dtype=object)

    # Store results
    results = []

    # Process in batches
    batch_size = 10
    total_prompts = len(df)
    batch_count = (total_prompts + batch_size - 1) // batch_size

    print(f"Processing {total_prompts} prompts in {batch_count} batches")

    # Create progress bar
    progress_bar = tqdm(total=batch_count, desc="Processing batches")

    # Track completion
    processed_count = 0

    # Set checkpoint interval
    checkpoint_interval = 20  # Save every 20 prompts

    model_normalized = model.value.split("/")[-1]

    # Create output filename
    output_base = os.path.splitext(prompt_dataset)[0]
    output_file = f"{output_base}_with_answers_by_{model_normalized}.csv"
    checkpoint_pattern = f"{output_base}_checkpoint_{{}}_{{}}.csv"

    for i in range(0, total_prompts, batch_size):
        # Get current batch
        batch_df = df.iloc[i: min(i + batch_size, total_prompts)]

        # Process each prompt in batch
        for idx, row in batch_df.iterrows():
            try:
                prompt = row[prompt_column]

                # Get completion and reasoning
                completion, reasoning = make_request_to_model(
                    model=model,
                    user_prompt=prompt,
                    temperature=temperature,
                    return_reasoning=True,
                    system_prompt=system_prompt,
                )

                # Store in dataframe
                df.at[idx, "final_answer"] = completion
                df.at[idx, "reasoning"] = reasoning

                # Update counter
                processed_count += 1

            except Exception as e:
                print(f"Error processing prompt {idx}: {str(e)}")
                # Continue with next prompt

            # Save checkpoint periodically
            if processed_count % checkpoint_interval == 0:
                checkpoint_file = checkpoint_pattern.format(
                    processed_count, total_prompts
                )
                df.to_csv(checkpoint_file, index=False)
                print(
                    f"Checkpoint saved: {checkpoint_file} ({processed_count}/{total_prompts})"
                )

        # Update progress bar after each batch
        progress_bar.update(1)
        batch_num = (i // batch_size) + 1
        print(
            f"Completed batch {batch_num}/{batch_count}, total prompts: {processed_count}/{total_prompts}"
        )

    # Close progress bar
    progress_bar.close()

    # Save final results
    df.to_csv(output_file, index=False)
    print(f"Processing complete! Results saved to {output_file}")

    return output_file


def build_steps_dataset(prompts_dataset):
    """
    Builds a csv dataset with prompt_id, step, is_first, is_last and label columns.
    All steps from the same reasoning maintain the same prompt_id.
    Label column is empty.
    """
    # Read the prompts dataset and extract reasonings
    prompt_id_to_steps = {}
    with open(prompts_dataset, "r") as f:
        reader = csv.reader(f)
        headers = next(reader)  # Skip and store headers

        # Determine column indices (in case the structure varies)
        id_idx = 0  # Assuming prompt_id is always in first column
        reasoning_idx = 3  # Assuming reasoning is in 4th column

        for row in reader:
            if len(row) <= reasoning_idx:
                continue  # Skip rows with insufficient columns

            prompt_id = int(row[id_idx])
            reasoning = row[reasoning_idx].strip()

            if reasoning:  # Only process non-empty reasoning
                steps = split_into_steps(reasoning)
                if steps:  # Only add if we have actual steps
                    prompt_id_to_steps[prompt_id] = steps

    # Create the steps dataset
    output_file = prompts_dataset.replace(".csv", "_steps.csv")
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt_id", "step", "is_first", "is_last", "label"])

        for prompt_id, steps in prompt_id_to_steps.items():
            for i, step in enumerate(steps):
                writer.writerow(
                    [
                        prompt_id,  # Keep original prompt_id
                        step.strip(),
                        i == 0,  # is_first
                        i == len(steps) - 1,  # is_last
                        "",  # empty label
                    ]
                )

    print(f"Steps dataset created at {output_file}")
    print(f"Processed {len(prompt_id_to_steps)} unique prompts with reasoning")


def annotate_steps_dataset(
    steps_dataset_path, model, batch_size, temperature, predf_labels=None
):
    """
    Annotates steps in a steps dataset using a step annotator model with batch processing.
    Updates the original steps dataset with annotations.
    """
    from tqdm import tqdm
    import os
    import pandas as pd
    from cognitive_flow_utils.step_annotation import StepAnnotator
    from cognitive_flow_utils.llm_methods import request_set_of_labels

    print(f"Loading steps dataset from {steps_dataset_path}")
    df = pd.read_csv(steps_dataset_path)

    # Create a copy of the original file as backup
    backup_path = steps_dataset_path.replace(".csv", "_backup.csv")
    df.to_csv(backup_path, index=False)
    print(f"Backup created at {backup_path}")

    # Ensure label column is string type
    df["label"] = df["label"].astype(str)

    # Get steps that need annotation (empty label)
    steps_to_annotate = df[df["label"] == ""]
    total_steps = len(steps_to_annotate)

    if total_steps == 0:
        print("No steps need annotation, all steps already have labels.")
        return steps_dataset_path

    labels = predf_labels

    if labels is None:
        # Extract a sample of steps for label set generation
        sample_size = min(200, total_steps)
        step_samples = steps_to_annotate["step"].sample(sample_size).tolist()

        # Request a set of labels based on the step samples
        print(f"Generating label set from {sample_size} sample steps...")
        labels = request_set_of_labels(
            step_samples, n_samples=sample_size, model=model)
        print("Label set generated.")
    else:
        print("Using predefined label set for annotation.")
        print(f"Label set: {labels}")

    # Create step annotator with the generated label set
    step_annotator = StepAnnotator(model=model, label_set=labels)

    print(f"Annotating {total_steps} steps in batches of {batch_size}")

    # Calculate batches
    batch_count = (total_steps + batch_size - 1) // batch_size

    # Create progress bar
    progress_bar = tqdm(total=batch_count, desc="Processing batches")

    # Process in batches
    processed_count = 0
    checkpoint_interval = 100  # Save checkpoint after this many steps

    # Iterate through batches
    for batch_start in range(0, total_steps, batch_size):
        batch_end = min(batch_start + batch_size, total_steps)
        batch_indices = steps_to_annotate.index[batch_start:batch_end]

        # Get steps for this batch
        batch_steps = df.loc[batch_indices, "step"].tolist()

        # Annotate steps in batch
        annotations = step_annotator.annotate_steps(batch_steps)

        # Update the DataFrame with annotations
        for idx, annotation in zip(batch_indices, annotations):
            df.at[idx, "label"] = annotation
            processed_count += 1

            # Save checkpoint periodically
            if processed_count % checkpoint_interval == 0:
                df.to_csv(steps_dataset_path, index=False)
                print(
                    f"Checkpoint saved: {processed_count}/{total_steps} steps processed"
                )

        # Update progress after each batch
        progress_bar.update(1)
        batch_num = (batch_start // batch_size) + 1
        print(
            f"Completed batch {batch_num}/{batch_count}, {processed_count}/{total_steps} steps processed"
        )

        # Pause between batches to avoid rate limiting
        import time

        time.sleep(5)

    # Close progress bar
    progress_bar.close()

    # Save final results
    df.to_csv(steps_dataset_path, index=False)
    print(f"Annotation complete! Results saved to {steps_dataset_path}")
    print(f"Steps annotated: {processed_count}/{total_steps}")

    return steps_dataset_path



def complete_missing_reasoning(
    csv_file_path,
    prompt_ids=None,  # Can be a single ID, list of IDs, or None to process all missing
    model: Models = Models.DEEPSEEK_R1_671B,
    temperature=0.0,
    system_prompt: str = "",
    top_p: float = 0.95,
    min_p: float = 0.0,
    top_k: int = 40,
):
    """
    Completes missing reasoning for specified prompt IDs in a CSV dataset.
    """
    import pandas as pd
    from cognitive_flow_utils.llm_methods import make_request_to_model

    # If prompt_ids is None, identify all prompts with missing reasoning
    if prompt_ids is None:
        df = pd.read_csv(csv_file_path)
        prompt_ids = df[df["reasoning"].isna() | (df["reasoning"] == "")][
            "prompt_id"
        ].tolist()
        print(
            f"Found {len(prompt_ids)} prompts with missing reasoning: {prompt_ids}")

    # Convert single ID to list if needed
    if not isinstance(prompt_ids, list):
        prompt_ids = [prompt_ids]

    # Read the CSV file
    df = pd.read_csv(csv_file_path)

    success_count = 0
    max_retries = 50  # Define maximum number of retries

    for prompt_id in prompt_ids:
        # Check if prompt_id exists in the dataset
        if prompt_id not in df["prompt_id"].values:
            print(f"Error: Prompt ID {prompt_id} not found in the dataset")
            continue

        # Get the row for the specified prompt_id
        row = df.loc[df["prompt_id"] == prompt_id].iloc[0]
        prompt = row["prompt"]

        print(f"Processing prompt ID {prompt_id}...")

        completion = None
        reasoning = None
        retries = 0

        while retries < max_retries:
            try:
                # Get completion and reasoning
                result = make_request_to_model(
                    model=model,
                    user_prompt=prompt,
                    temperature=temperature,
                    return_reasoning=True,
                    system_prompt=system_prompt,
                    top_p=top_p,
                    min_p=min_p,
                    top_k=top_k,
                )

                # Check if result is valid
                if (
                    result is not None
                    and isinstance(result, tuple)
                    and len(result) == 2
                ):
                    completion, reasoning = result
                    if (
                        completion is not None and reasoning is not None
                    ):  # Ensure both are not None
                        print(f"Completion: {completion}")
                        print(f"Reasoning: {reasoning}")
                        break  # Exit retry loop on success
                else:
                    print(
                        f"Warning: Invalid result format for prompt {prompt_id}. Retrying ({retries + 1}/{max_retries})..."
                    )

            except Exception as e:
                print(
                    f"Error during API call for prompt {prompt_id}: {str(e)}. Retrying ({retries + 1}/{max_retries})..."
                )

            retries += 1
            time.sleep(2**retries)  # Exponential backoff

        # If retries exhausted and still no valid result
        if completion is None or reasoning is None:
            print(
                f"Error: Failed to get valid completion and reasoning for prompt {prompt_id} after {max_retries} retries."
            )
            continue  # Skip to the next prompt_id

        # Update the DataFrame
        try:
            df.loc[df["prompt_id"] == prompt_id, "final_answer"] = completion
            df.loc[df["prompt_id"] == prompt_id, "reasoning"] = reasoning

            # Save the updated DataFrame after each successful process
            df.to_csv(csv_file_path, index=False)

            print(f"Successfully updated prompt ID {prompt_id}")
            success_count += 1

        except Exception as e:
            print(f"Error updating DataFrame for prompt {prompt_id}: {str(e)}")

    print(f"Completed {success_count}/{len(prompt_ids)} prompts")
    return success_count
