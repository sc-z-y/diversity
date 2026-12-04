# Third-party components

This repository contains code adapted from, or built on top of, the following
projects. Please consult the upstream repositories for the authoritative
license texts before redistributing.

| Component | Where | Upstream | License |
|---|---|---|---|
| **NoveltyBench** (Zhang et al., 2025) | `eval/novelty-bench/src/run_xeval.py`, `partition.py`, `score_official.py` | https://github.com/yimingzhang/novelty-bench · https://huggingface.co/datasets/yimingzhang/novelty-bench | see upstream repository |
| **IFEval** (Zhou et al., 2023) | `scripts/xeval/ifeval/instruction_following_eval/` | https://github.com/google-research/google-research/tree/master/instruction_following_eval | **Apache-2.0** (headers retained) |
| **G2 / contrastive decoding** (Ruan et al., 2025) | decoding framework inspiration for `modeling/xmodel_entropy.py` | https://github.com/ruanjianhenran/G2 | see upstream repository |
| **Skywork Reward Gemma-2-27B** | default scorer (`score_official.py`) | https://huggingface.co/Skywork/Skywork-Reward-Gemma-2-27B-v0.2 | model license on HF |
| **bge-large-en-v1.5** | `paraphrase_robust.py` | https://huggingface.co/BAAI/bge-large-en-v1.5 | MIT |
| **SSoT** (Misaki, 2026) | prompt-design reference only; no code copied | https://arxiv.org/abs/2510.21150 | — |

## Notes

- The IFEval files retain their original Apache-2.0 copyright headers.
- The NoveltyBench files were adapted to support the SMD runner and the
  multi-stream interface; the upstream license governs the original code.
- The SMD prompts (`eval/ssot_variants.py`) are our own implementation. The
  high-level idea of using a random key is discussed in the paper and
  explicitly attributed to SSoT; the prompt text is not copied from SSoT.
- Model weights and datasets are **not** redistributed here.
