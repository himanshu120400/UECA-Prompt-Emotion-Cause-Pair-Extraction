import random

class UECAPromptBuilder:
    """
    Builds prompts for the Emotion-Cause Pair Extraction (ECPE) task
    with negative sampling to control memory usage.
    """
    def __init__(self, tokenizer, max_length: int, neg_ratio: int = 3):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.neg_ratio = neg_ratio # Ratio of negative to positive samples

        self.template = "{cause_clause} {sep_token} {emotion_clause} The cause {mask_token} ."
        self.positive_target = "is"
        self.negative_target = "not"

        self.positive_target_id = self.tokenizer.convert_tokens_to_ids(self.positive_target)
        self.negative_target_id = self.tokenizer.convert_tokens_to_ids(self.negative_target)

    def build_ecpe_prompts_from_doc(self, document: dict):
        """
        Generates positive and a sampled number of negative prompt examples for a single document.
        """
        prompts = []
        labels = []

        clauses = {c["clause_id"]: c["text"] for c in document["clauses"]}
        num_clauses = len(clauses)
        all_clause_ids = list(clauses.keys())

        if num_clauses < 2:
            return [], []

        for pair in document["pairs"]:
            emotion_clause_id = pair["emotion_clause"]
            cause_clause_id = pair["cause"]

            if emotion_clause_id not in clauses or cause_clause_id not in clauses:
                continue
            
            emotion_clause_text = clauses[emotion_clause_id]
            cause_clause_text = clauses[cause_clause_id]
            
            prompt = self.template.format(
                cause_clause=cause_clause_text,
                sep_token=self.tokenizer.sep_token,
                emotion_clause=emotion_clause_text,
                mask_token=self.tokenizer.mask_token
            )
            prompts.append(prompt)
            labels.append(self.positive_target_id)
            
            possible_negative_ids = [cid for cid in all_clause_ids if cid != cause_clause_id and cid != emotion_clause_id]
            
            if possible_negative_ids:
                num_to_sample = min(self.neg_ratio, len(possible_negative_ids))
                sampled_negative_ids = random.sample(possible_negative_ids, num_to_sample)
                
                for neg_cause_id in sampled_negative_ids:
                    neg_cause_text = clauses[neg_cause_id]
                    neg_prompt = self.template.format(
                        cause_clause=neg_cause_text,
                        sep_token=self.tokenizer.sep_token,
                        emotion_clause=emotion_clause_text,
                        mask_token=self.tokenizer.mask_token
                    )
                    prompts.append(neg_prompt)
                    labels.append(self.negative_target_id)

        return prompts, labels