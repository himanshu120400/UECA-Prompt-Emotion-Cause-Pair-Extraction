import logging
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

def get_logger(name):
    """Initializes a simple logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    return logger

def compute_metrics(eval_pred):
    """Computes perplexity during training to monitor progress."""
    logits, labels = eval_pred
    return {"perplexity": float(np.exp(np.mean(logits)))}

def compute_metrics_ecpe(predictions, ground_truths):
    """Computes Precision, Recall, and F1 for the ECPE task."""
    p, r, f1, _ = precision_recall_fscore_support(ground_truths, predictions, average='binary')
    return {
        "precision": p,
        "recall": r,
        "f1_score": f1
    }