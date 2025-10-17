import argparse
import os
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    Trainer,
    TrainingArguments,
)
from prompt_dataset import PromptDataset
from utils import get_logger, compute_metrics

logger = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="bert-base-uncased")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--validation_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    args = parser.parse_args()

    logger.info(f"Loading tokenizer for model: {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    logger.info(f"Loading model: {args.model_name_or_path}")
    model = AutoModelForMaskedLM.from_pretrained(args.model_name_or_path)
    
    logger.info("Loading datasets.")
    train_dataset = PromptDataset(
        file_path=args.train_file,
        tokenizer=tokenizer,
        max_length=128
    )
    eval_dataset = PromptDataset(
        file_path=args.validation_file,
        tokenizer=tokenizer,
        max_length=128
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        learning_rate=args.learning_rate,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        do_train=True,
        do_eval=True,
        logging_steps=100,
    )

    logger.info("Initializing Trainer.")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training.")
    trainer.train()

    logger.info("Training complete. Saving model.")
    trainer.save_model(args.output_dir)
    logger.info(f"Model saved to {args.output_dir}")

if __name__ == "__main__":
    main()