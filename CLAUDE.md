# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Search-R1 trains LLMs with RL to interleave reasoning and search-engine calls. It is a fork of an older veRL tree that is vendored directly in `verl/` (installed as the `verl` package, not consumed as an external dependency). Search-R1-specific agent logic lives mainly in `search_r1/llm_agent/generation.py`, with hooks throughout `verl/trainer/` and `verl/workers/`.

Training and retrieval run as separate processes/environments. The RL driver calls a retrieval HTTP server; it never loads the retriever in-process.

## Common commands

Training environment (see README for full dependency pins; key constraints are `vllm<=0.6.3`, `transformers<4.48`, `tensordict<0.6`, PyTorch 2.4):

```bash
pip install -e .
```

Retriever environment (separate conda env, needs `faiss-gpu`, `fastapi`, `uvicorn`, `pyserini` for BM25):

```bash
# Edit paths first: retrieval_launch.sh contains placeholder paths.
bash retrieval_launch.sh

# Prepare datasets (default output: ./data/nq_search)
python scripts/data_process/nq_search.py

# Train / evaluate (inspect hardcoded paths and model names before running)
bash train_ppo.sh
bash train_grpo.sh
bash scripts/nq_hotpotqa/evaluate.sh

# Inference against a running retrieval server
python infer.py
```

`train_grpo.sh` references `$TRAIN_DATA_DIR`/`$TEST_DATA_DIR` even though it defines `DATA_DIR`; check/override these variables. Experiments also provide more complete launchers under `scripts/nq_hotpotqa/`. Multinode training uses Ray and is described in `docs/multinode.md`.

There is currently no test suite or lint configuration. `pytest` and `yapf` are only declared as optional extras in `setup.py`/`pyproject.toml`.

## Architecture

### Training flow

1. `verl/trainer/main_ppo.py` is the Hydra entry point (`python -m verl.trainer.main_ppo`). It selects FSDP or Megatron workers, constructs `RewardManager`, and starts `RayPPOTrainer` from `verl/trainer/ppo/ray_trainer.py`.
2. With `do_search=true`, `RayPPOTrainer.fit()` and `_validate()` replace normal generation with `LLMGenerationManager.run_llm_loop()` from `search_r1/llm_agent/generation.py`.
3. The agent loop calls `actor_rollout_wg.generate_sequences()` once per turn. It trims a model response at `</search>` or `</answer>`, parses `<search>...</search>` / `<answer>...</answer>`, POSTs search queries to `retriever.url`, appends results as `<information>...</information>`, and continues until all samples finish or `max_turns` is reached. A final rollout is generated with searching disabled.
4. The output is a `DataProto` containing the full interleaved trajectory in `responses`, with `prompts`, `input_ids`, `attention_mask`, and `info_mask`. `info_mask` excludes retrieved `<information>` tokens from the actor loss; enable this via `actor_rollout_ref.actor.state_masking=true`. `RayPPOTrainer._create_loss_mask()` copies `info_mask` into `loss_mask`, consumed by `verl/workers/actor/dp_actor.py`.
5. For agent training, `actor_rollout_ref.rollout.n_agent` is the sampling multiplier: the trainer repeats each sample `n_agent` times before running the agent loop. This is distinct from the vanilla rollout field `rollout.n`.
6. Rewards are assigned only at the last valid response token. `qa_em.compute_score_em` is the basic exact-match reward. `verl/trainer/main_ppo_format.py` is an alternate entry point using `qa_em_format.compute_score_em`, which validates the tag sequence and optionally adds format/retrieval shaping scores from `reward_model.*` config.

### Search protocol and reward coupling

The prompt, rollout parser, and reward function share a text protocol: `<think>...</think>`, `<search>...</search>`, `<information>...</information>`, and `<answer>...</answer>`. The prompt text is created in `scripts/data_process/*.py`; `infer.py` duplicates a standalone version. Reward functions parse decoded text in `verl/utils/reward_score/qa_em.py` and `qa_em_format.py`. Changing tags or prompt structure requires keeping all of these in sync.

Dataset parquet rows must contain `data_source`, `prompt`, `ability`, `reward_model.ground_truth`, and `extra_info`. Reward selection in `_select_rm_score_fn()` switches on `data_source` and raises `NotImplementedError` for unlisted sources; QA rewards expect `ground_truth` to be a dict with a `target` list of acceptable answers.

### Retrieval service

All retrieval backends expose the same FastAPI endpoint used by `LLMGenerationManager`: POST `/retrieve` with `{"queries": [...], "topk": N, "return_scores": true}`. Responses are ordered per query and contain `result[q][i]["document"]["contents"]`. The first line of `contents` is treated as the title and the rest as the passage body.

- `search_r1/search/retrieval_server.py`: local BM25/dense index server (flat or ANN via faiss).
- `search_r1/search/retrieval_rerank_server.py`, `rerank_server.py`: retrieval plus reranking variants.
- `search_r1/search/serp_search_server.py`, `google_search_server.py`: online search backends.
- `search_r1/search/index_builder.py` and `build_index.sh`: build local indexes from JSONL corpora (`id`, `contents`).

Because the contract is HTTP-only, switching backends normally only changes `retriever.url`; multi-node setups launch the same retrieval server on every node.

### Generation length controls

`data.max_start_length` bounds the initial prompt kept for rollout, while `data.max_prompt_length` is used as the rolling budget for accumulated assistant turns plus observations; `max_response_length` bounds each generation and `max_obs_length` truncates each retrieved observation. `data.max_prompt_length` also feeds the dataset/padding code, so training launch scripts set it to cover the whole interleaved trajectory rather than just the initial question.
