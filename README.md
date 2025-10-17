# UECA-Prompt-Simplified: Emotion-Cause Pair Extraction

A simplified and modern implementation of the concepts from the paper "[UECA-Prompt: Universal Prompt for Emotion Cause Analysis](https://aclanthology.org/2022.coling-1.495/)", focused on the task of **Emotion-Cause Pair Extraction (ECPE)** for English text.

This project fine-tunes a BERT-based model to identify causal relationships between clauses in a document by reframing the task as a "fill-in-the-mask" problem.

## Overview

The goal of this project is to take a document composed of multiple clauses and identify which clause is the cause of an emotion expressed in another clause.

Unlike the complex multi-mask approach from the original paper's repository, this project uses a more direct **pair-wise classification** method. For every potential pair of clauses `(clause_A, clause_B)`, we create a prompt and ask the model to predict if `clause_A` is the cause of an emotion in `clause_B`.

**Example Prompt:**

> "[Cause Clause Text] [SEP] [Emotion Clause Text] The cause [MASK] ."

The model is trained to fill the `[MASK]` token with either "**is**" (for a true pair) or "**not**" (for a false pair). This approach simplifies the implementation while remaining true to the spirit of prompt-based fine-tuning.

## Project Structure

[├── data/
│   ├── ueca_train.json       # Training data in structured JSON format
│   ├── ueca_val.json         # Validation data
│   └── ueca_test.json        # Test data
├── results/                  # Output directory for the trained model
├── .venv/                    # Python virtual environment
├── eval_mlm.py               # Script to evaluate the fine-tuned model
├── prompt_dataset.py         # PyTorch Dataset class
├── train_mlm.py              # Main script for training the model
├── ueca_prompt_builder.py    # Logic for creating prompts from data
└── utils.py                  # Utility functions (logging, metrics)]()

## Setup

### 1. Create a Virtual Environment

It is highly recommended to use a stable version of Python (e.g., 3.11) and create a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate  # On Linux/macOS
.\.venv\Scripts\Activate.ps1 # On Windows PowerShell
```

### 2. Install Dependencies

Install all required packages from the `requirements.txt` file.

**Bash**

```
pip install -r requirements.txt
```

## Usage

The project is designed to be run in two main stages: training and evaluation.

### 1. Data Preparation

Ensure your data is in the `data/` directory and follows the structured JSON format used by this project. Each file should be a list of documents, where each document has `clauses` and `pairs` keys.

**Example `ueca_train.json` entry:**

**JSON**

```
[
  {
    "doc_id": "doc_1",
    "clauses": [
      { "clause_id": 0, "text": "Wow, your new car is so cool!" },
      { "clause_id": 1, "text": "Thanks, I'm really happy with it." }
    ],
    "pairs": [
      { "emotion_clause": 1, "cause": 0 }
    ]
  }
]
```

### 2. Train the Model

Run the `train_mlm.py` script, providing the paths to your training and validation files. The trained model and checkpoints will be saved to the `./results` directory by default.

**Bash**

```
python train_mlm.py --train_file data/ueca_train.json --validation_file data/ueca_val.json
```

You can customize training parameters like epochs, batch size, and learning rate directly in the command:

**Bash**

```
python train_mlm.py --train_file data/ueca_train.json --validation_file data/ueca_val.json --num_train_epochs 5 --per_device_train_batch_size 4
```

### 3. Evaluate the Model

After training is complete, run the `eval_mlm.py` script to evaluate the performance of your best model on the test set.

**Bash**

```
python eval_mlm.py --model_path ./results --test_json data/ueca_test.json
```

## Results

The evaluation script will output the final performance metrics for the ECPE task, which are  **Precision** ,  **Recall** , and  **F1-score** . This corresponds to the evaluation performed in Table 2 of the original research paper.

```
ECPE Metrics: {'precision': X.XXXX, 'recall': Y.YYYY, 'f1_score': Z.ZZZZ}
```

The fine-tuned model, tokenizer, and training configuration will be saved in the specified output directory (`./results`).

## Acknowledgments

This project is an implementation of the concepts introduced in the following paper:

* **UECA-Prompt: Universal Prompt for Emotion Cause Analysis.** Xiaopeng Zheng, Zhiyue Liu, et al. **COLING 2022. **
