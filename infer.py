import argparse
import re
import time

import requests
import torch
import transformers


DEFAULT_QUESTION = (
    "Mike Barnett negotiated many contracts including which player that went on "
    "to become general manager of CSKA Moscow of the Kontinental Hockey League?"
)
DEFAULT_MODEL_ID = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo"


class StopOnSequence(transformers.StoppingCriteria):
    def __init__(self, target_sequences, tokenizer):
        self.target_ids = [
            tokenizer.encode(target_sequence, add_special_tokens=False)
            for target_sequence in target_sequences
        ]
        self.target_lengths = [len(target_id) for target_id in self.target_ids]
        self.target_ids = [
            target_id for target_id in self.target_ids if len(target_id) > 0
        ]
        self.target_lengths = [
            length for length in self.target_lengths if length > 0
        ]

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[1] < min(self.target_lengths):
            return False
        for target, target_length in zip(self.target_ids, self.target_lengths):
            target_tensor = torch.as_tensor(target, device=input_ids.device)
            if torch.equal(input_ids[0, -target_length:], target_tensor):
                return True
        return False


def get_query(text):
    pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    matches = pattern.findall(text)
    if matches:
        return matches[-1].strip()
    return None


def search(query, retriever_url, topk):
    payload = {
        "queries": [query],
        "topk": topk,
        "return_scores": True,
    }
    response = requests.post(retriever_url, json=payload, timeout=60)
    response.raise_for_status()
    results = response.json()["result"]

    def passages2string(retrieval_result):
        format_reference = ""
        for idx, doc_item in enumerate(retrieval_result):
            content = doc_item["document"]["contents"]
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx + 1}(Title: {title}) {text}\n"
        return format_reference

    return passages2string(results[0])


def build_prompt(question):
    question = question.strip()
    if question and question[-1] != "?":
        question += "?"
    return f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""


def main():
    parser = argparse.ArgumentParser(description="Run Search-R1 inference.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--retriever-url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {}
    if device.type == "cuda":
        model_kwargs["torch_dtype"] = torch.bfloat16
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_id, **model_kwargs
    )
    model.to(device)
    model.eval()

    prompt = build_prompt(args.question)
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )

    target_sequences = [
        "</search>",
        " </search>",
        "</search>\n",
        " </search>\n",
        "</search>\n\n",
        " </search>\n\n",
        "</answer>",
        " </answer>",
        "</answer>\n",
        " </answer>\n",
        "</answer>\n\n",
        " </answer>\n\n",
    ]
    stopping_criteria = transformers.StoppingCriteriaList(
        [StopOnSequence(target_sequences, tokenizer)]
    )
    curr_search_template = (
        "\n\n{output_text}<information>{search_results}</information>\n\n"
    )

    print("\n\n################# [Start Reasoning + Searching] ##################\n\n")
    print(prompt)

    start_time = time.time()
    search_count = 0
    turns_used = 0
    completed = False

    for turn in range(args.max_turns):
        turns_used = turn + 1
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        attention_mask = torch.ones_like(input_ids)

        generation_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": args.max_new_tokens,
            "stopping_criteria": stopping_criteria,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if args.temperature <= 0:
            generation_kwargs["do_sample"] = False
        else:
            generation_kwargs["do_sample"] = True
            generation_kwargs["temperature"] = args.temperature
            generation_kwargs["top_p"] = args.top_p

        with torch.no_grad():
            outputs = model.generate(**generation_kwargs)

        generated_tokens = outputs[0][input_ids.shape[1]:]
        output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        print(f"\n--- Turn {turn + 1} model output ---")
        print(output_text)

        if "</answer>" in output_text:
            completed = True
            break

        tmp_query = get_query(output_text)
        if tmp_query:
            search_count += 1
            print(f'\nSearching: "{tmp_query}" ...')
            search_results = search(
                tmp_query, args.retriever_url, args.topk
            )
            search_text = curr_search_template.format(
                output_text=output_text,
                search_results=search_results,
            )
            prompt += search_text
            print(search_text)
            continue

        break

    elapsed = time.time() - start_time
    answer_matches = re.findall(r"<answer>(.*?)</answer>", output_text, re.DOTALL)
    final_answer = answer_matches[-1].strip() if answer_matches else None
    print("\n################# [Inference Finished] ##################")
    print(f"completed_with_answer={completed}")
    print(f"final_answer={final_answer}")
    print(f"turns_used={turns_used}")
    print(f"search_calls={search_count}")
    print(f"elapsed_seconds={elapsed:.2f}")


if __name__ == "__main__":
    main()
