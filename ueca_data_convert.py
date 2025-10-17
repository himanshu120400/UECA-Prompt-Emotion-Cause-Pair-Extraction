import json
import argparse
import re
import os

def convert_recon_qa(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = []

    for i, entry in enumerate(data, start=1):
        context = entry.get("context", "")
        qas = entry.get("qas", [])

        # Split context into clauses (rough approximation)
        # You can adjust this depending on punctuation style
        raw_clauses = re.split(r"(?<=[\.\?\!])\s+", context.strip())
        clauses = [c.strip() for c in raw_clauses if c.strip()]

        clause_objs = [{"clause_id": idx, "text": text} for idx, text in enumerate(clauses)]

        emotion_idxs = set()
        cause_idxs = set()
        pairs = []

        for qa in qas:
            qid = qa.get("id", "")
            impossible = qa.get("is_impossible", True)
            if impossible:
                continue

            # Extract target and cause indices from ID
            # e.g. "utt_7_true_cause_utt_6_span_0"
            match = re.search(r"utt_(\d+)_.*cause_utt_(\d+)", qid)
            if match:
                target_idx = int(match.group(1))
                cause_idx = int(match.group(2))
                emotion_idxs.add(target_idx)
                cause_idxs.add(cause_idx)
                # For UECA format, emotion_clause is the emotion, cause is the cause
                pairs.append({"emotion_clause": target_idx, "cause": cause_idx})

        doc = {
            "doc_id": f"doc_{i}",
            "clauses": clause_objs,
            "pairs": pairs,
        }
        docs.append(doc)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)

    print(f"Converted {len(docs)} RECCON QA items → {output_path}")

def batch_convert(data_folder):
    # Map input files to output files
    file_map = {
        "dailydialog_qa_train_with_context.json": "ueca_train.json",
        "dailydialog_qa_valid_with_context.json": "ueca_val.json",
        "dailydialog_qa_test_with_context.json": "ueca_test.json"
    }
    for in_file, out_file in file_map.items():
        in_path = os.path.join(data_folder, in_file)
        out_path = os.path.join(data_folder, out_file)
        if os.path.exists(in_path):
            convert_recon_qa(in_path, out_path)
        else:
            print(f"File not found: {in_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", required=True, help="Path to data folder containing *_with_context.json files")
    args = parser.parse_args()
    batch_convert(args.data_folder)
