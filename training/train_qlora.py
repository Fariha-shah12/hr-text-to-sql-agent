"""Fine-tune a small language model with QLoRA. Needs an NVIDIA GPU.

Usage: python -m training.train_qlora --public-examples 3000
"""

import argparse

import torch
from datasets import concatenate_datasets, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from hr_agent.config import ROOT
from hr_agent.llm import build_messages

PUBLIC_DATASET = "gretelai/synthetic_text_to_sql"  # Apache 2.0


def load_public_examples(count: int, seed: int):
    """General text-to-SQL examples, so the model sees more than the HR templates."""
    data = load_dataset(PUBLIC_DATASET, split="train").shuffle(seed=seed)
    data = data.filter(lambda row: row["sql"].lstrip().upper().startswith(("SELECT", "WITH")))
    return data.select(range(min(count, len(data)))).map(
        lambda row: {"prompt": build_messages(row["sql_context"], row["sql_prompt"]),
                     "completion": [{"role": "assistant", "content": row["sql"].rstrip(";")}]},
        remove_columns=data.column_names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--output", default=str(ROOT / "outputs" / "adapter"))
    parser.add_argument("--public-examples", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-4bit", action="store_true", help="Plain LoRA, for a CPU smoke test")
    args = parser.parse_args()

    files = {name: str(ROOT / "data" / f"{name}.jsonl") for name in ("train", "valid")}
    data = load_dataset("json", data_files=files)
    train = data["train"]
    if args.public_examples:
        public = load_public_examples(args.public_examples, args.seed).cast(train.features)
        train = concatenate_datasets([train, public]).shuffle(seed=args.seed)

    gpu = torch.cuda.is_available()
    bf16 = gpu and torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = (torch.bfloat16 if bf16 else torch.float16) if gpu else torch.float32
    quantization = None if args.no_4bit else BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quantization, dtype=dtype,
        device_map={"": 0} if gpu else None)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=train,
        eval_dataset=data["valid"],
        peft_config=LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                               target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=args.output, num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=8,
            per_device_eval_batch_size=args.batch_size, gradient_checkpointing=True,
            learning_rate=args.learning_rate, lr_scheduler_type="cosine", max_length=2048,
            bf16=bf16, fp16=gpu and not bf16, use_cpu=not gpu, logging_steps=10,
            eval_strategy="epoch", save_strategy="no", seed=args.seed, report_to="none"))
    trainer.train()
    trainer.save_model(args.output)
    print(f"Saved adapter to {args.output}")


if __name__ == "__main__":
    main()
