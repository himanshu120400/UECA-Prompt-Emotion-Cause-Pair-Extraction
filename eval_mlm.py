import argparse
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForMaskedLM
from ueca_prompt_builder import UECAPromptBuilder
from utils import get_logger, compute_metrics_ecpe

logger = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to the fine-tuned model directory.")
    parser.add_argument("--test_json", type=str, required=True, help="Path to the test JSON file.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for evaluation.")
    args = parser.parse_args()

    logger.info(f"Loading tokenizer and model from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForMaskedLM.from_pretrained(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    prompt_builder = UECAPromptBuilder(tokenizer, max_length=128)
    positive_id = prompt_builder.positive_target_id
    negative_id = prompt_builder.negative_target_id

    all_predictions = []
    all_ground_truths = []

    logger.info(f"Loading and processing test data from {args.test_json}")
    with open(args.test_json, 'r', encoding='utf-8') as f:
        test_documents = json.load(f)

    for doc in tqdm(test_documents, desc="Evaluating Documents"):
        clauses = {c["clause_id"]: c["text"] for c in doc["clauses"]}
        num_clauses = len(clauses)
        if num_clauses < 2: continue

        true_pairs = set((pair["cause"], pair["emotion_clause"]) for pair in doc.get("pairs", []))
        
        prompts_to_eval, ground_truths_for_doc = [], []
        for emotion_id in range(num_clauses):
            for cause_id in range(num_clauses):
                if cause_id == emotion_id: continue
                
                prompt = prompt_builder.template.format(
                    cause_clause=clauses[cause_id],
                    sep_token=tokenizer.sep_token,
                    emotion_clause=clauses[emotion_id],
                    mask_token=tokenizer.mask_token
                )
                prompts_to_eval.append(prompt)
                ground_truths_for_doc.append(1 if (cause_id, emotion_id) in true_pairs else 0)

        for i in range(0, len(prompts_to_eval), args.batch_size):
            batch_prompts = prompts_to_eval[i:i+args.batch_size]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            with torch.no_grad():
                logits = model(**inputs).logits
            
            mask_positions = (inputs.input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)
            for j in range(logits.size(0)):
                mask_logit = logits[j, mask_positions[1][j]]
                prediction = 1 if mask_logit[positive_id] > mask_logit[negative_id] else 0
                all_predictions.append(prediction)
        
        all_ground_truths.extend(ground_truths_for_doc)
        
    logger.info("Evaluation complete. Computing metrics.")
    metrics = compute_metrics_ecpe(all_predictions, all_ground_truths)
    logger.info(f"ECPE Metrics: {metrics}")

if __name__ == "__main__":
    main()