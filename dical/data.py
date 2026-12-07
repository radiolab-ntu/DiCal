"""MMLU zero-shot prompts in the original test-set order."""

import numpy as np


def mmlu_prompt(row):
    choices = "\n".join(f"{letter}: {answer}" for letter, answer in zip("ABCD", row["choices"]))
    return (
        "Select the correct answer for each of the following questions. "
        "Respond with the letter only:\n"
        f"Question: {row['question']}\n{choices}\nAnswer:"
    )


def load_mmlu():
    from datasets import load_dataset

    data = load_dataset("cais/mmlu", "all", split="test")
    return [mmlu_prompt(row) for row in data], np.asarray(data["answer"])
