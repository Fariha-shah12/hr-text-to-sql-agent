"""Merge the LoRA adapter into the full-precision base model.

Usage: python -m training.merge
"""

import argparse

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

from hr_agent.config import ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default=str(ROOT / "outputs" / "adapter"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "merged"))
    args = parser.parse_args()
    model = AutoPeftModelForCausalLM.from_pretrained(args.adapter, dtype=torch.float16)
    model.merge_and_unload().save_pretrained(args.output)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.output)
    print(f"Saved merged model to {args.output}")


if __name__ == "__main__":
    main()
