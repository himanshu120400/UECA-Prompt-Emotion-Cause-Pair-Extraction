import json
from torch.utils.data import Dataset
from ueca_prompt_builder import UECAPromptBuilder

class PromptDataset(Dataset):

    def __init__(self, file_path: str, tokenizer, max_length: int, neg_ratio: int = 3):
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.prompt_builder = UECAPromptBuilder(tokenizer, max_length, neg_ratio)
        
        self.inputs = []
        self.labels = []
        
        self._load_data(file_path)

    def _load_data(self, file_path: str):
        with open(file_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        all_prompts = []
        all_labels = []

        for doc in documents:
            prompts, labels = self.prompt_builder.build_ecpe_prompts_from_doc(doc)
            all_prompts.extend(prompts)
            all_labels.extend(labels)

        print(f"Loaded {len(all_prompts)} prompts from {file_path}")
        
        tokenized_inputs = self.tokenizer(
            all_prompts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        self.input_ids = tokenized_inputs["input_ids"]
        self.attention_mask = tokenized_inputs["attention_mask"]

        self.mlm_labels = self.input_ids.clone()
        
        mask_token_id = self.tokenizer.mask_token_id
        mask_positions = (self.input_ids == mask_token_id).nonzero(as_tuple=True)
        
        self.mlm_labels.fill_(-100)
        
        for i, (row, col) in enumerate(zip(mask_positions[0], mask_positions[1])):
            self.mlm_labels[row, col] = all_labels[i]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.mlm_labels[idx]
        }