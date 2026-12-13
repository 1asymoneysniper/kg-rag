"""Private stdio worker. Keep this entry point compatible with the model Python."""
import base64
import json
import sys


def main():
    import torch
    from transformers import AutoModel, AutoTokenizer

    config = json.loads(sys.argv[1])
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(config["path"], local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(config["path"], local_files_only=True, trust_remote_code=False)
    model.eval().to(config["device"])
    if model.config.hidden_size != config["dimension"]:
        raise ValueError("configured embedding dimension does not match the model")
    max_length = min(config["max_length"], tokenizer.model_max_length, model.config.max_position_embeddings)

    for line in sys.stdin:
        task = json.loads(line)
        texts = task["texts"]
        if task["query"]:
            texts = [config["query_prefix"] + text for text in texts]
        batch = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if batch["input_ids"].shape[1] > max_length:
            print('{"error":"embedding_input_length"}', flush=True)
            continue
        batch = batch.to(config["device"])
        with torch.inference_mode():
            output = model(**batch).last_hidden_state
            if config["pooling"] == "cls":
                vectors = output[:, 0]
            else:
                mask = batch["attention_mask"].unsqueeze(-1)
                vectors = (output * mask).sum(dim=1) / mask.sum(dim=1)
            if config["normalized"]:
                vectors = torch.nn.functional.normalize(vectors, dim=1)
        raw = vectors.float().cpu().numpy().astype("<f4", copy=False).tobytes()
        print(json.dumps({"vectors": base64.b64encode(raw).decode("ascii")}), flush=True)


if __name__ == "__main__":
    main()
