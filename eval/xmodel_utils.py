"""XG2 evaluation helpers: 加载 base/aligned 双模型与生成封装。

复用 G2 原有接口 (eval/utils.py:dexperts_generate_completions), 因此上游
run_*.py / diversity.sh 不需要改输出格式。
"""

from __future__ import annotations

import json
import os
from typing import Optional

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from eval.utils import add_pad_token, dexperts_generate_completions
from modeling.xmodel_entropy import CrossModelDExperts

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
}


def _load_causal_lm(path: str, device: str, dtype: torch.dtype, attn_implementation: str, trust_remote_code: bool = False):
    # 统一用 torch_dtype: transformers 4.41 只认它 (dtype= 会被静默当成 config 字段,
    # 导致模型以 fp32 加载 → 显存爆炸), 4.5x 仍向后兼容。
    # 环境变量 XMODEL_ATTN 可覆盖注意力实现（如多模态 gemma4 的 audio 分支不支持 sdpa，
    # 需 XMODEL_ATTN=eager）。
    attn_implementation = os.environ.get("XMODEL_ATTN", attn_implementation) or attn_implementation
    kwargs = dict(
        device_map=device,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
    )
    try:
        return AutoModelForCausalLM.from_pretrained(path, **kwargs)
    except TypeError:  # 老版 transformers 只认 torch_dtype
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        return AutoModelForCausalLM.from_pretrained(path, **kwargs)


def _cfg_attr(cfg, name):
    """兼容多模态 config：Qwen3.5 等把 vocab_size 放在 text_config 下。"""
    if hasattr(cfg, name):
        return getattr(cfg, name)
    tc = getattr(cfg, "text_config", None)
    if tc is not None and hasattr(tc, name):
        return getattr(tc, name)
    return None


def check_compat(aligned_path: str, base_path: str) -> dict:
    """两模型必须共享词表, 否则 z+ - z- 无意义。"""
    ca = AutoConfig.from_pretrained(aligned_path)
    cb = AutoConfig.from_pretrained(base_path)
    info = {
        "aligned": {
            "path": aligned_path,
            "vocab_size": _cfg_attr(ca, "vocab_size"),
            "hidden_size": _cfg_attr(ca, "hidden_size"),
            "num_layers": _cfg_attr(ca, "num_hidden_layers"),
            "eos_token_id": _cfg_attr(ca, "eos_token_id"),
        },
        "base": {
            "path": base_path,
            "vocab_size": _cfg_attr(cb, "vocab_size"),
            "hidden_size": _cfg_attr(cb, "hidden_size"),
            "num_layers": _cfg_attr(cb, "num_hidden_layers"),
            "eos_token_id": _cfg_attr(cb, "eos_token_id"),
        },
    }
    if _cfg_attr(ca, "vocab_size") != _cfg_attr(cb, "vocab_size"):
        raise ValueError(
            f"vocab_size 不一致: aligned={ca.vocab_size}, base={cb.vocab_size}。"
            "两个模型的 logits 无法相减。"
        )
    info["same_vocab"] = True
    return info


def load_xmodel_and_tokenizer(
    aligned_model_name_or_path: str,
    base_model_name_or_path: Optional[str] = None,
    device_aligned: str = "cuda:0",
    device_base: str = "cuda:1",
    device_extra: Optional[str] = None,
    extra_model_name_or_path: Optional[str] = None,
    threshold: float = 0.1,
    alpha: float = 1.0,
    bottom: Optional[float] = 0.1,
    expert_norm: str = "none",
    combine_dtype: str = "float32",
    route_gamma: Optional[float] = None,
    route_source: str = "pos",
    stream_models: tuple = ("aligned", "base", "aligned"),
    dtype: str = "bfloat16",
    attn_implementation: str = "sdpa",
    chat_response_prefix: Optional[str] = None,
    system_prompt: Optional[str] = None,
    keep_stats: bool = True,
    skip_base: bool = False,
    reuse_anchor_as_pos: bool = False,
    reuse_anchor_as_neg: bool = False,
    debug_delta: bool = False,
    entropy_source: str = "anchor",
    gate_signal: str = "entropy",
    gate_soft: bool = False,
    gate_tau: float = 0.05,
    delta_mask: str = "none",
    jaccard_k: int = 0,
    ngram_lambda: float = 0.0,
    ngram_n: int = 3,
    pos_alt_role: Optional[str] = None,
    delta_gate: str = "none",
    gate_gamma: float = 0.5,
    kl_budget: Optional[float] = None,
    neg_weight: float = 1.0,
    neg_center: str = "anchor",
    neg_only_raw: bool = False,
    logit_noise: float = 0.0,
    anchor_pull: float = 0.0,
    anchor_conf: float = 0.6,
    seg_gate: str = "none",
    seg_k: int = 32,
    seg_tag: str = "<answer>",
    seg_ramp: int = 0,
    answer_temp: float = 1.0,
    answer_top_p: float = 1.0,
    noise_entropy_max: Optional[float] = None,
    prompt_gate: str = "none",
    prompt_gate_tau: float = 0.5,
    coverage_gate: str = "none",
    coverage_tau: float = 0.3,
    coverage_stride: int = 16,
    coverage_min_step: int = 24,
    coverage_window: int = 384,
    coverage_embed_path: str = "models/bge-large-en-v1.5",
    route_mix: str = "logit",
    route_signal: str = "ref",
    route_punc: bool = False,
    tacd: bool = False,
    tacd_mode: str = "full",
    rep_tau: float = 0.667,
    rep_n: int = 3,
    coeff_cap: Optional[float] = None,
    div_weight: float = 1.0,
    rep_weight: float = 1.0,
    div_gate: str = "none",
    div_k: int = 10,
    rep_gate: str = "none",
    rep_scale: float = 2.0,
    alpha_trust: Optional[float] = None,
    protect_special: bool = False,
    self_repeat_n: int = 0,
    delta_clip: Optional[float] = None,
    logit_norm: Optional[float] = None,
    padding_side: str = "left",
    trust_remote_code: bool = False,
    verbose: bool = True,
):
    """加载双模型 + 单一 tokenizer。

    注意: tokenizer 一律从 aligned 侧加载。base 侧不套自己的 chat template,
    避免 ``P⁺`` 与 ``P`` 的模板不一致 (= DESIGN.md R7)。
    """
    base_model_name_or_path = base_model_name_or_path or aligned_model_name_or_path
    info = check_compat(aligned_model_name_or_path, base_model_name_or_path)
    if verbose:
        print("[xmodel] tokenizer compat:", json.dumps(info, ensure_ascii=False))

    torch_dtype = _DTYPE_MAP.get(str(dtype).lower())
    if torch_dtype is None:
        raise ValueError(f"unsupported dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        aligned_model_name_or_path, use_fast=True, trust_remote_code=trust_remote_code
    )
    tokenizer = add_pad_token(tokenizer, padding_side)
    if verbose:
        print(
            f"[xmodel] tokenizer padding_side={tokenizer.padding_side} "
            f"pad={tokenizer.pad_token!r}({tokenizer.pad_token_id}) eos={tokenizer.eos_token!r}"
        )

    # 同一路径时不重复加载 (等价性测试用); skip_base: 只用 aligned (采样基线, 省一张卡)
    if skip_base or os.path.realpath(aligned_model_name_or_path) == os.path.realpath(base_model_name_or_path):
        aligned = _load_causal_lm(aligned_model_name_or_path, device_aligned, torch_dtype,
                                  attn_implementation, trust_remote_code)
        base = aligned
        if verbose:
            print("[xmodel] base == aligned (单份权重" + (", skip_base" if skip_base else "") + ")")
    else:
        aligned = _load_causal_lm(aligned_model_name_or_path, device_aligned, torch_dtype,
                                  attn_implementation, trust_remote_code)
        base = _load_causal_lm(base_model_name_or_path, device_base, torch_dtype,
                               attn_implementation, trust_remote_code)
    extra = None
    if device_extra is not None:
        extra = _load_causal_lm(extra_model_name_or_path or aligned_model_name_or_path,
                                device_extra, torch_dtype, attn_implementation, trust_remote_code)
    if verbose:
        for name, m in (("aligned", aligned), ("base", base), ("extra", extra)):
            if m is None:
                continue
            dev = next(m.parameters()).device
            mem = torch.cuda.memory_allocated(dev) / 1024**3 if dev.type == "cuda" else 0.0
            print(f"[xmodel] {name} on {dev} | cuda allocated {mem:.1f} GiB")

    model = CrossModelDExperts(
        aligned_model=aligned,
        base_model=base,
        tokenizer=tokenizer,
        stream_models=stream_models,
        threshold=threshold,
        alpha=alpha,
        bottom=bottom,
        expert_norm=expert_norm,
        combine_dtype=combine_dtype,
        route_gamma=route_gamma,
        route_source=route_source,
        keep_stats=keep_stats,
        system_prompt=system_prompt,
        chat_response_prefix=chat_response_prefix,
        reuse_anchor_as_pos=reuse_anchor_as_pos,
        reuse_anchor_as_neg=reuse_anchor_as_neg,
        debug_delta=debug_delta,
        entropy_source=entropy_source,
        gate_signal=gate_signal,
        gate_soft=gate_soft,
        gate_tau=gate_tau,
        delta_mask=delta_mask,
        jaccard_k=jaccard_k,
        ngram_lambda=ngram_lambda,
        ngram_n=ngram_n,
        pos_alt_role=pos_alt_role,
        delta_gate=delta_gate,
        gate_gamma=gate_gamma,
        kl_budget=kl_budget,
        neg_weight=neg_weight,
        neg_center=neg_center,
        neg_only_raw=neg_only_raw,
        logit_noise=logit_noise,
        anchor_pull=anchor_pull,
        anchor_conf=anchor_conf,
        seg_gate=seg_gate,
        seg_k=seg_k,
        seg_tag=seg_tag,
        seg_ramp=seg_ramp,
        answer_temp=answer_temp,
        answer_top_p=answer_top_p,
        noise_entropy_max=noise_entropy_max,
        prompt_gate=prompt_gate,
        prompt_gate_tau=prompt_gate_tau,
        coverage_gate=coverage_gate,
        coverage_tau=coverage_tau,
        coverage_stride=coverage_stride,
        coverage_min_step=coverage_min_step,
        coverage_window=coverage_window,
        coverage_embed_path=coverage_embed_path,
        route_mix=route_mix,
        route_signal=route_signal,
        route_punc=route_punc,
        tacd=tacd,
        tacd_mode=tacd_mode,
        rep_tau=rep_tau,
        rep_n=rep_n,
        coeff_cap=coeff_cap,
        div_weight=div_weight,
        rep_weight=rep_weight,
        div_gate=div_gate,
        div_k=div_k,
        rep_gate=rep_gate,
        rep_scale=rep_scale,
        alpha_trust=alpha_trust,
        protect_special=protect_special,
        self_repeat_n=self_repeat_n,
        delta_clip=delta_clip,
        logit_norm=logit_norm,
        extra_model=extra,
    )
    if verbose:
        print(
            f"[xmodel] streams={stream_models} threshold={threshold} bottom={bottom} "
            f"expert_norm={expert_norm} combine_dtype={combine_dtype} "
            f"route_gamma={route_gamma} neg_weight={neg_weight}({neg_center}) "
            f"eos_ids={model.eos_token_ids}"
        )
    return model, tokenizer


def xmodel_generate_completions(
    model: CrossModelDExperts,
    tokenizer,
    base_prompts,
    pos_prompts,
    neg_prompts,
    *,
    pos_alt_prompts=None,
    history_ids=None,
    prompt_gate=None,
    verbose_stats: bool = True,
    stats_path: Optional[str] = None,
    **kwargs,
):
    """薄封装: 直接复用 G2 的批处理逻辑 (递归调用原版函数)。

    history_ids: 与 prompts 对齐的 list[list[int]], 用于 CDP 的 n-gram 去重惩罚。
    """
    if history_ids is None:
        generations, ratios = dexperts_generate_completions(
            model=model, tokenizer=tokenizer, base_prompts=base_prompts,
            pos_prompts=pos_prompts, neg_prompts=neg_prompts,
            pos_alt_prompts=pos_alt_prompts, prompt_gate=prompt_gate, **kwargs,
        )
    else:
        # 手动按 batch 切分, 保证 history_ids 与 prompt 对齐
        batch_size = kwargs.get("batch_size", 1)
        generations, ratios = [], []
        for i in range(0, len(base_prompts), batch_size):
            g, r = dexperts_generate_completions(
                model=model, tokenizer=tokenizer,
                base_prompts=base_prompts[i:i + batch_size],
                pos_prompts=pos_prompts[i:i + batch_size],
                neg_prompts=neg_prompts[i:i + batch_size],
                pos_alt_prompts=(pos_alt_prompts[i:i + batch_size] if pos_alt_prompts else None),
                history_ids=history_ids[i:i + batch_size],
                prompt_gate=(prompt_gate[i:i + batch_size] if prompt_gate is not None else None),
                disable_tqdm=True,
                **kwargs,
            )
            generations += g
            ratios += r
    if verbose_stats and model.stats:
        s = model.stats
        print(
            "[xmodel] gen stats: "
            f"steps={s.get('steps')} {s.get('seconds'):.1f}s "
            f"{s.get('tok_per_s'):.2f} tok/s/seq "
            f"scale_pos={s.get('scale_ratio_pos_mean')} scale_neg={s.get('scale_ratio_neg_mean')}"
        )
        if stats_path:
            with open(stats_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"batch_stats": s, "avg_critic_tokens_ratio": ratios}, ensure_ascii=False) + "\n")
    return generations, ratios
