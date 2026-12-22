"""Quantize the merged model to 4-bit with AWQ, in a format vLLM can serve.

Usage: python -m training.quantize
"""

import argparse

from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.awq import AWQModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

from hr_agent.config import ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "outputs" / "merged"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "awq-4bit"))
    parser.add_argument("--samples", type=int, default=128)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto")

    # Calibrate on real prompts from the training split, never on golden questions.
    data = load_dataset("json", data_files=str(ROOT / "data" / "train.jsonl"), split="train")
    data = data.select(range(min(args.samples, len(data))))

    def tokenize(row):
        text = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=False)
        return tokenizer(text, truncation=True, max_length=2048, add_special_tokens=False)

    data = data.map(tokenize, remove_columns=data.column_names)
    oneshot(model=model, dataset=data, max_seq_length=2048, num_calibration_samples=len(data),
            recipe=[AWQModifier(),
                    QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])])
    model.save_pretrained(args.output, save_compressed=True)
    tokenizer.save_pretrained(args.output)
    print(f"Saved 4-bit model to {args.output}")


if __name__ == "__main__":
    main()
