# Inference smoke test notes

These notes document a minimal end-to-end check of the Search-R1 inference loop
(`reason -> search -> reason -> answer`) and the supporting changes made for it.

## Motivation

The original `infer.py` had a hard-coded model ID, question, retriever URL, and
an unbounded `while True` loop. It also depended on `device_map="auto"`, which
requires `accelerate`, and only stopped generation on `</search>`. This made it
difficult to test small local models or run repeatable smoke tests.

For a small, reproducible test, this change adds:

- `search_r1/search/local_bm25_server.py`: a dependency-free in-memory BM25
  server exposing the same `POST /retrieve` contract as
  `search_r1/search/retrieval_server.py`. It is intended for small corpora such
  as `example/corpus.jsonl`, not for production retrieval.
- CLI arguments in `infer.py` for model ID, question, retriever URL, top-k,
  generation length, maximum turns, temperature, top-p, and device.
- A maximum-turn guard plus stopping criteria for both `</search>` and
  `</answer>`.
- Final answer extraction and summary metrics:
  `completed_with_answer`, `final_answer`, `turns_used`, `search_calls`, and
  `elapsed_seconds`.
- Explicit device placement without requiring `accelerate`.

## Running the smoke test

Start the local retriever:

```bash
python search_r1/search/local_bm25_server.py \
  --corpus_path example/corpus.jsonl \
  --host 127.0.0.1 \
  --port 8000
```

Run inference with a local model:

```bash
python infer.py \
  --model-id /path/to/SearchR1-qwen2.5-3b-em-ppo \
  --question "In what year was the 4th Airborne Corps formed?" \
  --max-new-tokens 512 \
  --max-turns 3
```

## Test results

The example corpus contains 10 passages. The official
`PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo` model was tested on
three questions:

| Question | Search calls | Final answer | Result |
| --- | ---: | --- | --- |
| In what year was the 4th Airborne Corps formed? | 1 | 1941 | Correct |
| Who was Evan Morris? | 1 | Evan L. Morris | Correct |
| Who designed the dome of Pavia Cathedral? | 1 | Carlo Maciachini | Correct |

Each run used 2 generation turns and completed in roughly 1.7-2.7 seconds on an
RTX 4080 SUPER.

For comparison, `Qwen2.5-0.5B-Instruct` did not follow the tag protocol and
made no retrieval call. `Qwen2.5-1.5B-Instruct` followed the protocol and
searched, but did not reliably extract the answer from retrieved passages.
This indicates that alignment with the Search-R1 interaction format matters more
than Instruct-model size alone.

## Limitations

- `example/corpus.jsonl` is tiny; these tests validate the HTTP contract and
  agent loop, not open-domain retrieval quality.
- The local BM25 server is a lightweight development aid and does not replace
  dense retrieval or the full Wikipedia-index setup.
