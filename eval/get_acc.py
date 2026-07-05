import argparse
import json
import re
import random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


def normalize_token(tok: str):
    """
    清洗 token：
    - 去掉 Ġ / ▁ 等 tokenizer 前缀
    - 去掉空白和标点
    - 统一大小写
    """
    tok = tok.replace("Ġ", "").replace("▁", "")
    tok = tok.strip()
    tok = re.sub(r"[^a-zA-Z]", "", tok)
    return tok.lower()


def load_test_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="HF forward test with top-k accuracy")
    parser.add_argument("--ckpt-path", required=True, help="HF checkpoint directory")
    parser.add_argument("--test-data", required=True, help="Test dataset json path")
    parser.add_argument(
        "--dtype",
        default="fp16",
        choices=["fp16", "bf16", "float32"],
        help="Tensor dtype",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=10,
        help="Top-k tokens used for matching",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=1.0,
        help="Ratio of data to use (0 < ratio <= 1.0)",
    )
    args = parser.parse_args()

    # ===== device & dtype =====
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    # ===== tokenizer =====
    tokenizer = AutoTokenizer.from_pretrained(
        args.ckpt_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ===== model =====
    model = AutoModelForCausalLM.from_pretrained(
        args.ckpt_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.to(device)
    model.eval()

    # ===== load test data =====
    test_data = load_test_data(args.test_data)

    # ===== ratio sampling =====
    assert 0 < args.ratio <= 1.0, "ratio must be in (0, 1]"

    if args.ratio < 1.0:
        random.seed(142)  # 保证可复现
        total_len = len(test_data)
        sample_len = max(1, int(total_len * args.ratio))
        test_data = random.sample(test_data, sample_len)
        print(f"Using {sample_len}/{total_len} samples (ratio={args.ratio})")

    correct = 0
    total = 0

    # ===== evaluation loop =====
    pbar = tqdm(test_data, desc="Evaluating", ncols=100)

    for sample in pbar:
        text = sample["content"]
        answer = sample["answer"]
        answer_norm = normalize_token(answer)

        inputs = tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        logits = outputs.logits
        last_token_logits = logits[:, -1, :]
        probs = torch.softmax(last_token_logits, dim=-1)

        topk_probs, topk_ids = torch.topk(probs, k=args.topk, dim=-1)
        topk_tokens = tokenizer.convert_ids_to_tokens(topk_ids[0])

        hit = False
        for tok in topk_tokens:
            tok_norm = normalize_token(tok)
            if tok_norm == "":
                continue

            if answer_norm.startswith(tok_norm):
                hit = True
                break


        if hit:
            correct += 1
        total += 1

        pbar.set_postfix(acc=f"{correct / total:.4f}")

    acc = correct / total if total > 0 else 0.0
    print("\n========== Final Result ==========")
    print(f"Total samples : {total}")
    print(f"Correct       : {correct}")
    print(f"Accuracy      : {acc:.4f}")


if __name__ == "__main__":
    main()
