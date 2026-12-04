"""
XG2: Cross-model Guided Generation.

把 BACo 的 base / aligned 两个 checkpoint 组装进 G2 的对比解码框架。

G2 原版三个角色共享一个模型, 只靠 prompt 区分:
    z_t   = M[P,  Q](x_<t)
    z_t^+ = M[P+, Q, A'_<i](x_<t)
    z_t^- = M[P-, Q, A'_<i](x_<t)
    z     = z_t + alpha_t * (z_t^+ - z_t^-)

XG2 把三个角色分给两个 checkpoint (默认映射, 即 DESIGN.md 的 Variant A):
    z_t   = ALIGNED[P,  Q](x_<t)        # 质量锚
    z_t^+ = BASE   [P+, Q, A'_<i](x_<t) # 多样性 guide (未对齐模型)
    z_t^- = ALIGNED[P-, Q, A'_<i](x_<t) # 去重 guide  (有重复偏置的模型)
    alpha_t = theta if H(softmax(z_t)) >= threshold else 0

额外支持:
  * expert_norm   : 跨模型 logits 尺度校正 (none / temp / l2)
  * route_gamma   : Variant B, BACo 式硬路由 (高不确定 token 直接逃到 base 的候选)
  * combine_dtype : 默认 float32 组合; "model" 模式用于与 G2 原版逐 token 对齐

与原版 DExpertsLlama 的接口保持一致, 因此 eval/utils.py 里
dexperts_generate_completions 可以直接复用。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import (
    LogitsProcessorList,
    PreTrainedTokenizer,
    TopKLogitsWarper,
    TopPLogitsWarper,
)
from transformers.generation.utils import ModelOutput, StoppingCriteriaList


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """token 分布的熵, 逐行 [B]。

    与 G2 原版 (modeling/dexperts_entropy.py) 语义一致, 但在 float32 下计算并
    安全处理 p=0 (避免 0*log(0)=nan)。返回形状 [B]。
    """
    probs = F.softmax(logits.float(), dim=-1)
    log_probs = torch.log(probs.clamp_min(torch.finfo(probs.dtype).tiny))
    return -(probs * log_probs).sum(dim=-1)


@dataclass
class Stream:
    """一路解码流: 一个模型 + 一份 prompt + 一份 KV cache。"""

    name: str                     # "base" | "pos" | "neg"
    model: Any
    input_ids: torch.Tensor
    attention_mask: Optional[torch.Tensor] = None
    sign: float = 0.0             # 在 logits 组合中的符号 (anchor=+1, pos=+1, neg=-1)
    kwargs: Dict[str, Any] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return self.input_ids.device


class CrossModelDExperts:
    """双模型版 G2 (XG2)。"""

    def __init__(
        self,
        aligned_model,
        base_model,
        tokenizer: PreTrainedTokenizer,
        *,
        stream_models: tuple = ("aligned", "base", "aligned"),  # (base, pos, neg)
        threshold: float = 0.1,
        alpha: float = 1.0,
        bottom: Optional[float] = 0.1,
        expert_norm: str = "none",
        combine_dtype: str = "float32",
        route_gamma: Optional[float] = None,
        route_source: str = "pos",
        keep_stats: bool = False,
        system_prompt: Optional[str] = None,
        chat_response_prefix: Optional[str] = None,
        prefill_last_logits_only: bool = True,
        reuse_anchor_as_pos: bool = False,
        reuse_anchor_as_neg: bool = False,
        entropy_source: str = "anchor",
        gate_signal: str = "entropy",   # entropy | jsd  (jsd = JSD(z_anchor, z_pos))
        gate_soft: bool = False,        # 软门控: alpha = theta * sigmoid((s - threshold)/gate_tau)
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
        neg_only_raw: bool = False,   # delta = -z_neg (删掉 anchor 项, 不做中心化)
        debug_delta: bool = False,    # 记录 delta 分解: ||dp||, ||dn||, cos(dp,dn), dp 沿 dn 的投影
        logit_noise: float = 0.0,     # 低熵 token 上的 logit 高斯噪声 std
        anchor_pull: float = 0.0,     # 置信时向 anchor 拉回的比例 gamma
        anchor_conf: float = 0.6,     # 触发拉回的 anchor top-1 概率阈值
        noise_entropy_max: Optional[float] = None,  # 仅当 H < 该值时加噪
        # ---- RG2 (方案 A): 逐 prompt 的「可多样性预算」门控
        #   alpha_t = theta * g_prompt * (token 级门控)
        #   g_prompt 由 modeling/prompt_gate.py 在生成前用 K 条短探针估好, 走 generate(prompt_gate=...)
        #   clamp = 软乘 (g 连续); hard = 硬门 (g >= tau 才干预)
        prompt_gate: str = "none",
        prompt_gate_tau: float = 0.5,
        # ---- SGCD: 结构化分段门控 (structural segment gate)
        #   none      = 全序列均匀干预 (G2/SSoT 原式)
        #   thinking  = 只在 <answer> 之前干预, 答案段 alpha=0
        #   answer    = 只在 <answer> 之内干预 (消融/方向验证)
        #   pre_ans_k = 在 <answer> 前 k 个 token 起关闭 (软收尾)
        seg_gate: str = "none",
        seg_k: int = 32,
        seg_tag: str = "<answer>",
        seg_ramp: int = 0,             # >0: 在标记前 seg_ramp 个 token 内线性衰减 alpha
        answer_temp: float = 1.0,      # 答案段的独立温度 (1.0 = 不改)
        answer_top_p: float = 1.0,     # 答案段的独立 top_p (1.0 = 不改)
        # ---- CG2: 覆盖率调制门控 alpha_t *= gamma_t
        #   gamma_t = sigmoid((tau - d_t) / tau), d_t = 当前前缀到历史答案的最小余弦距离
        #   d 小(正在靠近历史答案) -> gamma→大, 加强干预; d 大(已进入新语义区) -> gamma→小
        coverage_gate: str = "none",          # none | sigmoid
        coverage_tau: float = 0.3,
        coverage_stride: int = 16,            # 每多少个 token 重算一次嵌入
        coverage_min_step: int = 24,          # warmup: 前 N 个 token 用中性 gamma=0.5
        coverage_window: int = 384,           # 前缀嵌入窗口 (token)
        coverage_embed_path: str = "models/bge-large-en-v1.5",
        route_mix: str = "logit",
        route_signal: str = "ref",     # ref=aligned 的 max prob; pos=base 的 max prob (BACo-P)
        route_punc: bool = False,      # BACo-Punc: base top-1 是标点/格式 -> 强制 aligned
        # ---- DACD (Tri-Anchor Contrastive Decoding)
        #   z_final = z_A + a_t*(z_B - z_A) - b_t*(z_D - z_A)
        #   a_t 由熵门控 * 两模型分歧度, b_t 由熵门控 * 历史重复倾向
        # TACD: z_A + a_t(z_B - z_A) - b_t(z_D - z_A)
        #   a_t = alpha_max * 1[H_t >= tau_H]      (熵门控; alpha_max = theta*div_weight)
        #   b_t = beta_max  * 1[R_t >= tau_R]      (3-gram 最大重叠率门控; 独立于熵)
        tacd: bool = False,
        tacd_mode: str = "full",       # full=三锚(3 forward); min=两锚(2 forward, 重复时置零 alpha)
        div_weight: float = 1.0,
        rep_weight: float = 1.0,
        rep_tau: float = 0.667,
        rep_n: int = 3,
        coeff_cap: Optional[float] = None,   # a_t + b_t <= cap
        div_gate: str = "none",
        div_k: int = 10,
        rep_gate: str = "none",
        rep_scale: float = 2.0,
        extra_model: Any = None,   # 3 卡模式: neg 流单独放一张卡（aligned 的第二份副本）
        alpha_trust: Optional[float] = None,   # 信任域: alpha*||delta||_inf <= c*(top1-top2)_anchor
        protect_special: bool = False,         # 采样前把 EOS/BOS/PAD 的 logit 还原为 anchor 值
        self_repeat_n: int = 0,                # >0: 禁止生成段内 (n-1)-gram 的同后继 (自锁阻断)
        delta_clip: Optional[float] = None,     # 对比扰动 alpha*delta 逐 token 绝对预算 (logit)
        logit_norm: Optional[float] = None,     # 目标 logit std: 把 z_ref/z_neg 按 std 缩放到该尺度 (跨模型尺度归一)
    ):
        self.aligned = aligned_model
        self.base = base_model
        self.extra_model = extra_model
        self.alpha_trust = None if alpha_trust is None else float(alpha_trust)
        self.protect_special = bool(protect_special)
        self._trust_clamped = 0
        self.self_repeat_n = max(0, int(self_repeat_n or 0))
        self.delta_clip = None if delta_clip is None else float(delta_clip)
        self.logit_norm = None if logit_norm is None else float(logit_norm)
        self._rep_bans = 0
        self._alpha_trace = []
        self.model = aligned_model          # 兼容 eval/*.py 里的 model.model.generate(...)
        self.tokenizer = tokenizer
        self.stream_models = tuple(stream_models)
        self.threshold = threshold
        self.alpha = alpha
        self.bottom = bottom
        self.expert_norm = expert_norm
        self.combine_dtype = combine_dtype
        self.route_gamma = route_gamma
        self.route_source = route_source
        self.keep_stats = keep_stats
        self.system_prompt = system_prompt
        self.chat_response_prefix = chat_response_prefix
        self.prefill_last_logits_only = prefill_last_logits_only
        self.reuse_anchor_as_pos = reuse_anchor_as_pos
        self.reuse_anchor_as_neg = reuse_anchor_as_neg
        self.entropy_source = entropy_source
        self.gate_signal = gate_signal
        self.gate_soft = gate_soft
        self.gate_tau = gate_tau
        self._gate_sum = 0.0
        self._gate_n = 0
        self._gate_trace = []
        self._geom_cos = []
        self._geom_ratio = []
        self._pull_hits = 0
        self._pull_total = 0
        self._geom_cos_upd = []
        self._geom_upd_rel = []
        self.delta_mask = delta_mask
        self.jaccard_k = jaccard_k
        self.ngram_lambda = ngram_lambda
        self.ngram_n = ngram_n
        self.pos_alt_role = pos_alt_role
        self.delta_gate = delta_gate
        self.gate_gamma = gate_gamma
        self.kl_budget = kl_budget
        # ---- 方法 A: 非对称负项加权  delta = (z_pos - z_anchor) - λ (z_neg - z_anchor)
        #   λ=1 时严格退化为 G2/XG2 的 delta = z_pos - z_neg
        #   λ=0 时只用跨模型(对齐)方向 z_pos - z_anchor
        #   注意: 必须在 anchor 上做中心化。raw 形式 z_pos - λ z_neg 在 λ<1 时
        #   会残留 (1-λ)·z_neg 的主成分(逐 token 的模型偏置), 这不是"削弱负项",
        #   而是把 anchor 分布整体锐化, 会人为压低多样性。
        self.neg_weight = float(neg_weight)
        self.neg_center = neg_center
        self.neg_only_raw = neg_only_raw
        self.debug_delta = bool(debug_delta)
        self._dd_r = 0.0        # sum ||dp|| / ||dn||
        self._dd_cos = 0.0      # sum cos(dp, dn)
        self._dd_proj = 0.0     # sum <dp,dn>/||dn||^2
        self._dd_orth = 0.0     # sum 1 - proj^2*||dn||^2/||dp||^2
        self._dd_steps = 0
        self._dd_topk_jacc = 0.0   # top-20(dp) 与 top-20(dn) 的重合率
        self._dd_hist_pos = 0.0    # top-20(dp) 落在历史 token 上的比例
        self._dd_hist_neg = 0.0    # top-20(dn) 落在历史 token 上的比例
        self._dd_hist_steps = 0
        self.logit_noise = logit_noise
        self.anchor_pull = anchor_pull
        self.anchor_conf = anchor_conf
        # ---- SGCD
        self.seg_gate = str(seg_gate)
        self.seg_k = int(seg_k)
        self.seg_tag = str(seg_tag)
        self.seg_ramp = int(seg_ramp)
        self.answer_temp = float(answer_temp)
        self.answer_top_p = float(answer_top_p)
        self._seg_ids = None
        if self.seg_gate in ("thinking", "answer"):
            try:
                ids = self.tokenizer.encode(self.seg_tag, add_special_tokens=False)
                if len(ids) > 0:
                    self._seg_ids = list(ids)
            except Exception:
                self._seg_ids = None
            if self._seg_ids is None:
                raise ValueError(f"seg_gate={self.seg_gate} 但无法 tokenize 标记 {self.seg_tag!r}")
            print(f"[sgcd] seg_gate={self.seg_gate} tag={self.seg_tag!r} ids={self._seg_ids} "
                  f"ramp={self.seg_ramp} answer_temp={self.answer_temp}")
        self._seg_hits = 0
        self._seg_steps = 0
        self.noise_entropy_max = noise_entropy_max
        # ---- RG2
        self.prompt_gate_mode = str(prompt_gate)
        self.prompt_gate_tau = float(prompt_gate_tau)
        self._pg_t = None
        self._pg_sum = 0.0
        self._pg_steps = 0
        self.coverage_gate = coverage_gate
        self.coverage_tau = float(coverage_tau)
        self.coverage_stride = int(coverage_stride)
        self.coverage_min_step = int(coverage_min_step)
        self.coverage_window = int(coverage_window)
        self.coverage_embed_path = coverage_embed_path
        self._embed_model = None
        self._gamma_cache = None
        self._gamma_step = -1
        self._gamma_sum = 0.0
        self._gamma_sq_sum = 0.0
        self._gamma_steps = 0
        self._af_sum = 0.0
        self._af_steps = 0
        self._cov_d_sum = 0.0
        self._cov_d_steps = 0
        self._delta_norm_sum = 0.0
        self._delta_norm_steps = 0
        self.route_mix = route_mix
        self.route_signal = route_signal
        self.route_punc = bool(route_punc)
        self.tacd = bool(tacd)
        self.tacd_mode = tacd_mode
        self.div_weight = float(div_weight)
        self.rep_weight = float(rep_weight)
        self.rep_tau = float(rep_tau)
        self.rep_n = int(rep_n)
        self.coeff_cap = None if coeff_cap is None else float(coeff_cap)
        self._ent_hist = torch.zeros(51, dtype=torch.long)
        self._ent_count = 0
        self._tacd_tri = None
        self.div_gate = div_gate
        self.div_k = int(div_k)
        self.rep_gate = rep_gate
        self.rep_scale = float(rep_scale)
        self._dacd_a_sum = 0.0
        self._dacd_b_sum = 0.0
        self._dacd_j_sum = 0.0
        self._dacd_r_sum = 0.0
        self._dacd_steps = 0
        self._route_sum = 0.0
        self._route_steps = 0
        self._gate_open_ratio: Optional[float] = None
        self._beta_sum = 0.0
        self._beta_steps = 0
        self._kl_cap_sum = 0.0
        self._kl_cap_steps = 0
        self._content_mask: Optional[torch.Tensor] = None
        self._ngram_penalty: Optional[torch.Tensor] = None
        self._alpha_sum = 0.0
        self._alpha_steps = 0

        self.model.eval()
        self.base.eval()

        # 停止符: 两侧 EOS 都收 (Qwen base 是 <|endoftext|>, instruct 是 <|im_end|>;
        # Llama-3.1 instruct 的 config.eos_token_id 是**列表**, 需要展平)
        def _flat(x):
            if x is None:
                return []
            if isinstance(x, (list, tuple)):
                return [int(e) for e in x if e is not None]
            return [int(x)]

        eos_ids = set()
        for src in (getattr(self.aligned.config, "eos_token_id", None),
                    getattr(self.base.config, "eos_token_id", None),
                    getattr(tokenizer, "eos_token_id", None)):
            eos_ids.update(_flat(src))
        self.eos_token_ids = sorted(eos_ids)
        # 环境变量覆盖 EOS 集合（逗号分隔）。部分多模态模型（如 gemma4）把
        # <turn|>/<|tool_response> 也列进 config.eos_token_id，会导致答案在第一个
        # 段落标记处被截断；可用 XMODEL_EOS=1 只保留真正的 <eos>。
        _eos_env = os.environ.get("XMODEL_EOS", "").strip()
        if _eos_env:
            _ids = [int(x) for x in _eos_env.split(",") if x.strip().isdigit()]
            if _ids:
                self.eos_token_ids = sorted(set(_ids))

        # 尺度统计 (跨模型 numerical 诊断)
        self._scale_ratio_pos: List[float] = []
        self._scale_ratio_neg: List[float] = []
        self._alpha_ratio: List[float] = []
        self.stats: Dict[str, Any] = {}

    # ------------------------------------------------------------------ utils
    @property
    def device(self) -> torch.device:
        return next(self.aligned.parameters()).device

    def _model_for(self, role: str):
        return self.aligned if role == "aligned" else self.base

    def _to_combine_dtype(self, z: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if self.combine_dtype == "model":
            return z.to(dtype=ref.dtype)
        return z.float()

    def _normalize(self, z: torch.Tensor, z_ref: torch.Tensor) -> torch.Tensor:
        """把专家 logits 拉到与 anchor 相近的尺度。"""
        if self.expert_norm == "none":
            return z
        if self.expert_norm == "l2":
            ref_norm = z_ref.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            z_norm = z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return z * (ref_norm / z_norm)
        if self.expert_norm == "temp":
            # 用 std 比作为温度, 只缩放不重排 (保持 argmax 不变)
            ref_std = z_ref.std(dim=-1, keepdim=True).clamp_min(1e-6)
            z_std = z.std(dim=-1, keepdim=True).clamp_min(1e-6)
            return (z - z.mean(dim=-1, keepdim=True)) * (ref_std / z_std) + z_ref.mean(dim=-1, keepdim=True)
        raise ValueError(f"unknown expert_norm: {self.expert_norm}")

    def _embed_texts(self, texts):
        """用 bge 编码, 返回 L2 归一化后的 numpy 数组。"""
        import numpy as np  # noqa: F401
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self._embed_model = SentenceTransformer(self.coverage_embed_path, device=dev)
            self._embed_model.eval()
        with torch.no_grad():
            return self._embed_model.encode(
                list(texts), batch_size=max(1, len(texts)), convert_to_numpy=True,
                normalize_embeddings=True, show_progress_bar=False,
            )

    def _coverage_gamma(self, anchor_ids, step, history_ids, batch_size, device, dtype):
        """CG2: 当前生成前缀到历史答案的最小余弦距离 -> gamma。"""
        import numpy as np
        win = min(step, self.coverage_window)   # 只取最近 N 个 token
        texts = [self.tokenizer.decode(anchor_ids[i, -win:], skip_special_tokens=True)
                 for i in range(batch_size)]
        hist = [self.tokenizer.decode(h, skip_special_tokens=True) for h in history_ids]
        P = self._embed_texts(texts)
        H = self._embed_texts(hist)
        d = 1.0 - (P @ H.T).max(axis=1)                      # [B] 最小余弦距离
        g = 1.0 / (1.0 + np.exp(-(self.coverage_tau - d) / max(self.coverage_tau, 1e-6)))
        self._cov_d_sum += float(d.mean())
        self._cov_d_steps += 1
        return torch.tensor(g, device=device, dtype=dtype).unsqueeze(-1)

    def _is_punct_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """BACo-Punc: 判断 token 是否为标点/格式 token (解码后仅含标点或空白)。"""
        import string
        pset = set(string.punctuation) | set("\n\t\r ")
        out = []
        for i in ids.tolist():
            t = self.tokenizer.decode([i]).strip()
            out.append(len(t) == 0 or all(c in pset for c in t))
        return torch.tensor(out, device=ids.device, dtype=torch.bool)

    def _build_history_ngrams(self, history_ids, n: int = 3):
        """为每个 batch item 预计算历史答案的 n-gram 集合 / 二元组集合 / token 集合。"""
        out = []
        for ids in history_ids:
            grams, pairs, toks = set(), set(), set()
            for i in range(max(0, len(ids) - n + 1)):
                g = tuple(ids[i:i + n])
                grams.add(g)
                toks.update(g)
                for a in range(len(g)):
                    for b in range(a + 1, len(g)):
                        pairs.add(frozenset((g[a], g[b])))
            out.append((grams, pairs, toks))
        return out

    @staticmethod
    def _trigram_overlap_ratio(cur, grams, pairs, toks) -> float:
        """当前窗口与历史 n-gram 的最大重叠率 (位置无关, 取值 0/1/n/.../1)。"""
        if not cur:
            return 0.0
        if cur in grams:
            return 1.0
        for a in range(len(cur)):
            for b in range(a + 1, len(cur)):
                if frozenset((cur[a], cur[b])) in pairs:
                    return 2.0 / 3.0
        for x in cur:
            if x in toks:
                return 1.0 / 3.0
        return 0.0

    def _history_mask(self, history_ids, vocab: int, device) -> torch.Tensor:
        """[B, V] 的 0/1 掩码: 历史答案中出现过的 token。"""
        m = torch.zeros(len(history_ids), vocab, device=device)
        for i, ids in enumerate(history_ids):
            if not ids:
                continue
            t = torch.tensor([j for j in ids if 0 <= j < vocab], device=device, dtype=torch.long)
            if t.numel():
                m[i, t] = 1.0
        return m

    def _prepare_kwargs(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor],
                        **gen_kwargs) -> Dict[str, Any]:
        kw = {k: v for k, v in gen_kwargs.items() if k in ("use_cache", "position_ids")}
        kw.setdefault("use_cache", True)
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask
        # transformers >=4.45 的 prepare_inputs_for_generation 需要显式 cache_position;
        # 4.41 会把它当 **kwargs 忽略, 所以两个版本都能用同一个路径。
        kw["cache_position"] = torch.arange(input_ids.shape[1], device=input_ids.device)
        return kw

    # ------------------------------------------------- CDP: 词表掩码 / n-gram
    def _get_content_mask(self, device: torch.device, dtype: torch.dtype, vocab: int) -> torch.Tensor:
        """近似正交投影: 把 Δ 中"标点/格式/数字/特殊 token"的维度置零。

        这是 QC(质量/格式方向) 投影的轻量替代 —— BACo 的观察是 base 与 aligned 的
        分歧主要落在标点与格式 token 上, 所以直接去掉这些维度。
        """
        if self._content_mask is None:
            import re
            tok = self.tokenizer
            n_vocab = len(tok)
            mask = torch.ones(n_vocab, dtype=torch.bool)
            punct_re = re.compile(r"^[\W_]+$", re.UNICODE)
            digit_re = re.compile(r"^\d+$")
            for i in range(n_vocab):
                s = tok.convert_ids_to_tokens(i)
                if s is None:
                    mask[i] = False
                    continue
                if s.startswith("<|") or s.startswith("<") and s.endswith(">"):
                    mask[i] = False
                    continue
                t = s.replace("Ġ", "").replace("▁", "").strip()
                if not t:
                    mask[i] = False
                elif punct_re.match(t) or digit_re.match(t):
                    mask[i] = False
            kept = int(mask.sum())
            print(f"[cdp] content mask: {kept}/{n_vocab} vocab kept ({kept/n_vocab:.1%})")
            self._content_mask = mask
        mask = self._content_mask
        if mask.numel() != vocab:   # 模型 embedding 可能比 tokenizer 词表大 (padding slots)
            pad = torch.zeros(vocab - mask.numel(), dtype=torch.bool)
            mask = torch.cat([mask, pad])
        return mask.to(device=device)

    def _build_ngram_penalty(self, history_ids, vocab: int, device, dtype) -> torch.Tensor:
        """r_t[y] = 历史 n-gram 中包含 token y 的次数, 归一化到 [0,1]。"""
        b = len(history_ids)
        r = torch.zeros((b, vocab), device=device, dtype=torch.float32)
        n = max(1, self.ngram_n)
        counts = torch.zeros(vocab, device=device, dtype=torch.float32)
        for i, ids in enumerate(history_ids):
            counts.zero_()
            if ids:
                for j in range(len(ids) - n + 1):
                    for t in set(ids[j:j + n]):
                        counts[t] += 1.0
                m = counts.max()
                if m > 0:
                    counts = counts / m
            r[i] = counts
        return r.to(dtype=dtype)

    @staticmethod
    def _jaccard_gate(top_b: torch.Tensor, top_a: torch.Tensor) -> torch.Tensor:
        """[B,k] x [B,k] -> [B] 的 (1 - Jaccard)。"""
        inter = (top_b.unsqueeze(2) == top_a.unsqueeze(1)).any(dim=-1).sum(dim=-1).float()
        union = 2 * top_b.shape[1] - inter
        return 1.0 - inter / union.clamp_min(1)

    @staticmethod
    def _update_kwargs(outputs: Optional[ModelOutput], kwargs: Dict[str, Any]) -> None:
        if outputs is not None and getattr(outputs, "past_key_values", None) is not None:
            kwargs["past_key_values"] = outputs.past_key_values
        if "cache_position" in kwargs:
            # 只追加一个位置
            kwargs["cache_position"] = kwargs["cache_position"][-1:] + 1
        if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
            am = kwargs["attention_mask"]
            kwargs["attention_mask"] = torch.cat([am, am.new_ones((am.shape[0], 1))], dim=-1)

    # ---------------------------------------------------------------- batched
    def _forward_batched(self, group, state, pad_id: int):
        """同一模型、同一设备上的多条流合并成一次 forward（exact）。

        prefill: 左 padding 到同长；decode: 只喂最后一个 token。
        返回 {name: z}（各流自己的设备），并把 batched KV 切片写回 s.kwargs。
        """
        import torch as _torch
        B = state["B"]
        dev = group[0].device
        model = group[0].model

        if state["past"] is None:
            L = max(s.input_ids.shape[1] for s in group)
            ids, masks = [], []
            for s in group:
                n = s.input_ids.shape[1]
                if n < L:
                    pad = _torch.full((B, L - n), pad_id, dtype=s.input_ids.dtype, device=dev)
                    ids.append(_torch.cat([pad, s.input_ids], dim=1))
                    masks.append(_torch.cat([
                        _torch.zeros((B, L - n), dtype=_torch.long, device=dev),
                        _torch.ones((B, n), dtype=_torch.long, device=dev),
                    ], dim=1))
                else:
                    ids.append(s.input_ids)
                    masks.append(_torch.ones((B, n), dtype=_torch.long, device=dev))
            input_ids = _torch.cat(ids, dim=0)
            mask = _torch.cat(masks, dim=0)
            pos = (mask.cumsum(-1) - 1).clamp_min(0)
            out = model.model(input_ids=input_ids, attention_mask=mask,
                              position_ids=pos, use_cache=True, return_dict=True)
            z = model.lm_head(out.last_hidden_state[:, -1:, :])[..., -1, :]
            state["past"] = out.past_key_values
            state["mask"] = mask
        else:
            state["mask"] = _torch.cat(
                [state["mask"], state["mask"].new_ones((state["mask"].shape[0], 1))], dim=-1)
            ids = _torch.cat([s.input_ids[:, -1:] for s in group], dim=0)
            pos = (state["mask"].cumsum(-1) - 1).clamp_min(0)[:, -1:]
            out = model(input_ids=ids, attention_mask=state["mask"],
                        position_ids=pos, past_key_values=state["past"],
                        use_cache=True, return_dict=True)
            z = out.logits[..., -1, :]
            state["past"] = out.past_key_values

        z_map = {}
        _past = state["past"]
        _split = None
        # transformers 5.x: DynamicCache 不能按 batch 切片元组，需用 batch_split
        if _past is not None and hasattr(_past, "batch_split"):
            try:
                _split = _past.batch_split(B)
            except TypeError:
                _split = None
        for i, s in enumerate(group):
            z_map[s.name] = z[i * B:(i + 1) * B]
            if _split is not None:
                s.kwargs["past_key_values"] = _split[i]
            else:
                s.kwargs["past_key_values"] = tuple(t[i * B:(i + 1) * B] for t in _past)
        return z_map

    # ---------------------------------------------------------------- generate
    @torch.inference_mode()
    def generate(
        self,
        base_input_ids: torch.Tensor,
        pos_input_ids: Optional[torch.Tensor] = None,
        neg_input_ids: Optional[torch.Tensor] = None,
        base_attention_mask: Optional[torch.Tensor] = None,
        pos_attention_mask: Optional[torch.Tensor] = None,
        neg_attention_mask: Optional[torch.Tensor] = None,
        pos_alt_input_ids: Optional[torch.Tensor] = None,
        pos_alt_attention_mask: Optional[torch.Tensor] = None,
        theta: Optional[float] = None,
        weight_method: str = "entropy",
        first_n_tokens: Optional[int] = 500,
        max_new_tokens: int = 100,
        do_sample: bool = False,
        top_p: float = 1.0,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        logits_processor: Optional[LogitsProcessorList] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
        return_logits_for_analysis: bool = False,
        history_ids: Optional[List[List[int]]] = None,
        prompt_gate: Optional[Any] = None,
        **kwargs,
    ):
        # ---- vanilla 直通开关: XMODEL_FORCE_VANILLA=1 且 θ=0 时, 绕过双流循环,
        #      用底层 HF generate 复现标准解码。用于二分「循环根因在合并数学还是在
        #      双流 forward/batching」。返回契约与主路径一致 (完整序列 ids)。
        if os.environ.get("XMODEL_FORCE_VANILLA", "0") == "1" and float(theta or 0.0) == 0.0:
            gen_kw = dict(input_ids=base_input_ids,
                          attention_mask=base_attention_mask,
                          do_sample=do_sample,
                          max_new_tokens=max_new_tokens,
                          pad_token_id=self.tokenizer.pad_token_id,
                          eos_token_id=self.eos_token_ids)
            if do_sample:
                gen_kw.update(temperature=temperature, top_p=top_p)
                if top_k:
                    gen_kw["top_k"] = int(top_k)
                if min_p:
                    gen_kw["min_p"] = float(min_p)
            if logits_processor is not None:
                gen_kw["logits_processor"] = logits_processor
            if stopping_criteria is not None:
                gen_kw["stopping_criteria"] = stopping_criteria
            out = self.model.generate(**gen_kw)
            return out, 1.0
        theta = self.alpha if theta is None else theta

        # ---- logits processors (与 G2 原版相同的顺序: 先 top_k/top_p warp, 后 temperature)
        if top_k is not None and top_k > 0:
            if logits_processor is None:
                logits_processor = LogitsProcessorList()
            logits_processor.append(TopKLogitsWarper(top_k=top_k))
        if top_p < 1.0:
            if logits_processor is None:
                logits_processor = LogitsProcessorList()
            logits_processor.append(TopPLogitsWarper(top_p=top_p))
        if min_p is not None and min_p > 0:
            try:
                from transformers import MinPLogitsWarper as _HFMinP
                if logits_processor is None:
                    logits_processor = LogitsProcessorList()
                logits_processor.append(_HFMinP(min_p=min_p))
            except Exception:
                pass  # 老版本 transformers 没有 min_p, 忽略

        # ---- 构造解码流
        ids = {"base": base_input_ids, "pos": pos_input_ids, "neg": neg_input_ids,
               "pos_alt": pos_alt_input_ids}
        masks = {"base": base_attention_mask, "pos": pos_attention_mask, "neg": neg_attention_mask,
                 "pos_alt": pos_alt_attention_mask}
        # reuse_anchor_as_pos/neg: 该路与 anchor 完全同模型同 prompt, 直接复用 anchor 的 logits,
        # 省掉一次 forward (例: 软 BACo 的 z_aligned + a*(z_base - z_aligned) 只需 2 次 forward)
        compute_pos = (pos_input_ids is not None) and not self.reuse_anchor_as_pos
        compute_neg = (neg_input_ids is not None) and not self.reuse_anchor_as_neg
        compute_pos_alt = (pos_alt_input_ids is not None) and (self.pos_alt_role is not None)
        use_guides = compute_pos or compute_neg

        roles = {"base": self.stream_models[0]}
        if use_guides:
            roles["pos"] = self.stream_models[1]
            roles["neg"] = self.stream_models[2]
        if compute_pos_alt:
            roles["pos_alt"] = self.pos_alt_role

        streams: List[Stream] = []
        for name in ("base", "pos", "neg", "pos_alt"):
            if name not in roles:
                continue
            if name == "pos" and not compute_pos:
                continue
            if name == "neg" and not compute_neg:
                continue
            if name == "pos_alt" and not compute_pos_alt:
                continue
            if ids[name] is None:
                continue
            model = self._model_for(roles[name])
            if name == "neg" and self.extra_model is not None:
                model = self.extra_model
            dev = next(model.parameters()).device
            s = Stream(
                name=name,
                model=model,
                input_ids=ids[name].to(dev),
                attention_mask=None if masks[name] is None else masks[name].to(dev),
                sign=0.0 if name == "base" else (1.0 if name == "pos" else -1.0),
                kwargs=self._prepare_kwargs(ids[name].to(dev),
                                            None if masks[name] is None else masks[name].to(dev), **kwargs),
            )
            streams.append(s)

        anchor = streams[0]
        anchor_dev = anchor.device
        batch_size = anchor.input_ids.shape[0]

        # ---- RG2: 逐 prompt 的可多样性预算 g ∈ [0,1] (每行一个)
        self._pg_t = None
        self._pg_sum = 0.0
        self._pg_steps = 0
        if prompt_gate is not None and self.prompt_gate_mode != "none":
            _pg = torch.as_tensor(prompt_gate, dtype=torch.float32, device=anchor_dev).flatten()
            if _pg.numel() == 1:
                _pg = _pg.expand(batch_size)
            if _pg.numel() < batch_size:  # 只给了一部分: 缺的按 1.0 (不抑制)
                _pg = torch.cat([_pg, torch.ones(batch_size - _pg.numel(), device=anchor_dev)])
            self._pg_t = _pg[:batch_size].clamp(0.0, 1.0).unsqueeze(-1)
            if self.prompt_gate_mode == "hard":
                self._pg_t = (self._pg_t >= self.prompt_gate_tau).to(torch.float32)

        # ---- 生成状态
        unfinished = torch.ones(batch_size, dtype=torch.long, device=anchor_dev)
        eos_tensor = torch.tensor(self.eos_token_ids, device=anchor_dev)
        pad_id = self.tokenizer.pad_token_id

        # ---- SGCD: 分段状态。in_seg 表示"已越过 <answer> 标记"
        _prompt_len = anchor.input_ids.shape[1]
        in_seg = torch.zeros(batch_size, dtype=torch.bool, device=anchor_dev)
        _seg_ids_t = (torch.tensor(self._seg_ids, device=anchor_dev)
                      if self._seg_ids is not None else None)
        _ans_temp_t = torch.full((batch_size, 1), self.answer_temp, device=anchor_dev)
        _ans_p_t = torch.full((batch_size, 1), self.answer_top_p, device=anchor_dev)

        analysis: Dict[str, list] = {}
        n_critic_tokens = 0
        n_tokens_total = 0
        t_start = time.time()

        # ---- CDP: n-gram 去重惩罚在拿到 vocab 后惰性构建 (见循环内)
        self._ngram_penalty = None
        self._tacd_tri = None
        if self.tacd and history_ids is not None:
            self._tacd_tri = self._build_history_ngrams(history_ids, self.rep_n)

        # 同一模型的流合并成一次 forward（anchor+pos on aligned, 或 g2 的三条流）。
        # 不同设备上的 group 先启动非 anchor 侧，允许跨卡重叠。
        import os as _os
        _concurrent = _os.environ.get("XMODEL_CONCURRENT", "1") == "1"
        _batch = _os.environ.get("XMODEL_BATCH", "1") == "1"
        groups, _seen = [], {}
        if _batch:
            for s in streams:
                key = (id(s.model), str(s.device))
                if key not in _seen:
                    _seen[key] = []
                    groups.append(_seen[key])
                _seen[key].append(s)
        else:
            groups = [[s] for s in streams]
        if _concurrent:
            groups.sort(key=lambda g: (0 if g[0].device != anchor_dev else 1))
        bg_state = {
            tuple(s.name for s in g): {"past": None, "mask": None, "B": g[0].input_ids.shape[0]}
            for g in groups if len(g) > 1
        }
        batched_names = {s.name for g in groups if len(g) > 1 for s in g}

        for step in range(max_new_tokens):
            # ---------------- 每 group forward（同模型合批，跨卡并发）
            logits: Dict[str, torch.Tensor] = {}
            outs: Dict[str, Optional[ModelOutput]] = {}
            pending: Dict[str, torch.Tensor] = {}
            for g in groups:
                if len(g) == 1:
                    s = g[0]
                    inputs = s.model.prepare_inputs_for_generation(s.input_ids, **s.kwargs)
                    if self.prefill_last_logits_only and s.kwargs.get("past_key_values") is None \
                            and hasattr(s.model, "model") and hasattr(s.model, "lm_head"):
                        core_inputs = {k: v for k, v in inputs.items() if k != "cache_position"}
                        out = s.model.model(**core_inputs, return_dict=True)
                        z = s.model.lm_head(out.last_hidden_state[:, -1:, :])[..., -1, :]
                    else:
                        out = s.model(**inputs, return_dict=True)
                        z = out.logits[..., -1, :]
                    outs[s.name] = out
                    pending[s.name] = z
                else:
                    pending.update(self._forward_batched(
                        g, bg_state[tuple(s.name for s in g)], pad_id))
            # 统一搬回 anchor 设备
            for s in streams:
                logits[s.name] = pending[s.name].to(device=anchor_dev)

            # 对齐词表大小 (理论上两边一致; 防御性截断)
            vocab = logits["base"].shape[-1]
            for k in logits:
                if logits[k].shape[-1] != vocab:
                    logits[k] = logits[k][..., :vocab]

            # CDP: n-gram 惩罚向量 (历史固定, 整条序列只算一次)
            if self.ngram_lambda > 0 and history_ids is not None and self._ngram_penalty is None:
                self._ngram_penalty = self._build_ngram_penalty(
                    history_ids, vocab, anchor_dev, torch.float32)
                print(f"[cdp] ngram penalty: n={self.ngram_n} lambda={self.ngram_lambda} "
                      f"rows={tuple(self._ngram_penalty.shape)}")

            z_ref = logits["base"]
            z_anchor = self._to_combine_dtype(z_ref, z_ref)

            if use_guides:
                if "pos" in logits:
                    z_pos = self._normalize(self._to_combine_dtype(logits["pos"], z_ref), z_anchor)
                else:
                    z_pos = z_anchor          # reuse_anchor_as_pos
                if "neg" in logits:
                    z_neg = self._normalize(self._to_combine_dtype(logits["neg"], z_ref), z_anchor)
                else:
                    z_neg = z_anchor          # reuse_anchor_as_neg

                # ---------------- 几何诊断: P+ 与 P- 的方向关系
                if os.environ.get("XMODEL_TRACE_GEOM") == "1" and "pos" in logits and "neg" in logits:
                    with torch.no_grad():
                        dp = (z_pos - z_anchor).float()
                        dn = (z_neg - z_anchor).float()
                        cs = F.cosine_similarity(dp, dn, dim=-1)
                        rr = dp.norm(dim=-1) / dn.norm(dim=-1).clamp_min(1e-6)
                        self._geom_cos.extend(cs.cpu().tolist())
                        self._geom_ratio.extend(rr.cpu().tolist())
                        du = dp - dn
                        cu = F.cosine_similarity(du, -dn, dim=-1)
                        self._geom_cos_upd.extend(cu.cpu().tolist())
                        self._geom_upd_rel.extend((du.norm(dim=-1) / dn.norm(dim=-1).clamp_min(1e-6)).cpu().tolist())

                # ---------------- alpha_t 门控 (G2 的 selective intervention)
                if weight_method in ("entropy", "switch"):
                    z_for_entropy = logits["pos"] if (self.entropy_source == "pos" and "pos" in logits) else z_ref
                    if self.gate_signal in ("agree", "margin"):
                        # 关系门控：看"两极是否要复读"，而不是单分布的熵
                        with torch.no_grad():
                            a_top = z_ref.argmax(dim=-1)
                            n_top = z_neg.argmax(dim=-1)
                            if self.gate_signal == "agree":
                                signal = (a_top == n_top).to(z_ref.dtype)
                            else:  # margin: 负极相对正极的 logit 优势
                                a_max = z_ref.max(dim=-1).values
                                n_max = z_neg.max(dim=-1).values
                                signal = (n_max - a_max).to(z_ref.dtype)
                                # 可选归一化：margin 的绝对值随模型"自信程度"变化，
                                # 不同模型的 logit 尺度差一个数量级时，同一个 θ 会一边有效一边完全关闭。
                                _mn = os.environ.get("XMODEL_MARGIN_NORM", "").strip().lower()
                                if _mn == "gap":
                                    _t2 = z_ref.topk(2, dim=-1).values
                                    signal = signal / (_t2[..., 0] - _t2[..., 1]).clamp_min(1e-3)
                                elif _mn == "std":
                                    signal = signal / z_ref.std(dim=-1).clamp_min(1e-3)
                    elif self.gate_signal == "jsd":
                        # 跨模型分歧门控: JSD(p_aligned || p_base[P+])，单位 nats
                        with torch.no_grad():
                            p = torch.softmax(z_ref.float(), dim=-1)
                            q = torch.softmax(logits["pos"].float(), dim=-1)
                            m = 0.5 * (p + q)
                            log_m = m.clamp_min(1e-12).log()
                            signal = 0.5 * (
                                (p * (p.clamp_min(1e-12).log() - log_m)).sum(-1)
                                + (q * (q.clamp_min(1e-12).log() - log_m)).sum(-1)
                            )
                        signal = signal.to(z_ref.dtype)
                    else:
                        signal = compute_entropy(z_for_entropy)          # [B]
                    if self.keep_stats:
                        with torch.no_grad():
                            s = signal.detach().float()
                            self._gate_sum += float(s.mean().item())
                            self._gate_n += 1
                            if self.gate_signal == "entropy":
                                idx = (s * 10).long().clamp_(0, 50)
                                self._ent_hist += torch.bincount(idx, minlength=51).cpu()
                                self._ent_count += int(s.numel())
                    _tau = max(float(self.gate_tau), 1e-6)
                    _fix_a = os.environ.get("XSSOT_ALPHA_FIXED", "").strip()
                    if _fix_a:
                        # 消融 -CMG：关闭 margin 门控，用固定 alpha（与主配方的平均有效剂量对齐）
                        alpha = torch.full_like(signal, float(_fix_a))
                    elif weight_method == "entropy":
                        if self.gate_signal == "agree":
                            alpha = signal * float(theta)          # 只在两极同 top-1 时干预
                        elif self.gate_signal == "margin":
                            alpha = float(theta) * torch.sigmoid(signal / max(float(self.gate_tau), 1e-6))
                        elif self.gate_soft:
                            alpha = float(theta) * torch.sigmoid((signal - self.threshold) / _tau)
                        elif self.gate_signal == "jsd":
                            alpha = torch.where(signal >= self.threshold,
                                                torch.full_like(signal, float(theta)),
                                                torch.zeros_like(signal))
                        else:
                            alpha = torch.where(signal < self.threshold,
                                                torch.zeros_like(signal), signal)
                            if self.bottom is not None:
                                alpha = torch.where(signal >= self.bottom,
                                                    torch.full_like(signal, float(theta)), alpha)
                    else:  # switch: 软 BACo, alpha 严格属于 {0, 1}
                        alpha = (signal >= self.threshold).to(signal.dtype)
                    alpha = alpha.unsqueeze(-1)                          # [B,1]
                    if unfinished.any():
                        n_critic_tokens += int((alpha.squeeze(-1) * unfinished).ne(0).sum())
                        n_tokens_total += int(unfinished.sum())
                    if __import__("os").environ.get("XMODEL_TRACE_ALPHA") == "1":
                        self._alpha_trace.append(alpha.squeeze(-1).detach().float().cpu())
                elif weight_method == "alpha":
                    alpha = float(self.alpha)
                elif weight_method == "none":
                    alpha = None
                else:
                    raise ValueError("weight_method must be 'entropy', 'switch', 'alpha' or 'none'")

                # ---------------- delta 分解诊断 (--debug_delta)
                if self.debug_delta and "pos" in logits and not self.reuse_anchor_as_pos \
                        and not self.reuse_anchor_as_neg:
                    with torch.no_grad():
                        _dp = (logits["pos"].to(z_anchor.dtype, copy=False) - z_anchor).float()
                        _dn = (z_neg.to(z_anchor.dtype, copy=False) - z_anchor).float()
                        _np = _dp.norm(dim=-1)
                        _nn = _dn.norm(dim=-1).clamp_min(1e-6)
                        _cos = (_dp * _dn).sum(-1) / (_np.clamp_min(1e-6) * _nn)
                        _proj = (_dp * _dn).sum(-1) / (_nn ** 2)
                        _orth = 1.0 - (_proj ** 2) * (_nn ** 2) / (_np.clamp_min(1e-6) ** 2)
                        _k = 20
                        _tp = _dp.topk(_k, dim=-1).indices
                        _tn = _dn.topk(_k, dim=-1).indices
                        _ov = [len(set(a.tolist()) & set(b.tolist())) / _k
                               for a, b in zip(_tp, _tn)]
                        self._dd_topk_jacc += float(sum(_ov) / max(1, len(_ov)))
                        if history_ids is not None:
                            _hm = self._history_mask(history_ids, _dp.shape[-1], _dp.device)
                            self._dd_hist_pos += float(_hm.gather(1, _tp).mean().item())
                            self._dd_hist_neg += float(_hm.gather(1, _tn).mean().item())
                            self._dd_hist_steps += 1
                        self._dd_r += float((_np / _nn).mean().item())
                        self._dd_cos += float(_cos.mean().item())
                        self._dd_proj += float(_proj.mean().item())
                        self._dd_orth += float(_orth.mean().item())
                        self._dd_steps += 1

                # ---------------- CDP: 掩码投影 + Jaccard 门控 + n-gram 惩罚
                if self.neg_only_raw:
                    delta = -z_neg
                elif self.neg_weight == 1.0:
                    delta = z_pos - z_neg
                elif self.neg_center == "anchor":
                    delta = (z_pos - z_anchor) - self.neg_weight * (z_neg - z_anchor)
                else:  # "none": 原始形式, 仅作对照
                    delta = z_pos - self.neg_weight * z_neg
                if self.keep_stats:
                    with torch.no_grad():
                        self._delta_norm_sum += float(
                            delta.float().norm(dim=-1).mean().item())
                        self._delta_norm_steps += 1
                # ---- 自适应 delta 源: delta = Δ_g2 + β_t·Δ_model
                if "pos_alt" in logits:
                    z_alt = self._to_combine_dtype(logits["pos_alt"], z_ref)
                    z_alt = self._normalize(z_alt, z_anchor)
                    delta_model = z_alt - z_pos
                    if self.delta_gate == "never":
                        beta = 0.0
                    elif self.delta_gate == "always":
                        beta = 1.0
                    elif self.delta_gate == "jaccard":
                        k = min(10, delta.shape[-1])
                        beta = (self._jaccard_gate(
                            logits["pos_alt"].topk(k, dim=-1).indices,
                            logits["pos"].topk(k, dim=-1).indices,
                        ) > self.gate_gamma).to(z_anchor.dtype).unsqueeze(-1)
                    elif self.delta_gate == "norm":
                        b = delta_model.norm(dim=-1, keepdim=True)
                        a = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        beta = ((b / a) > self.gate_gamma).to(z_anchor.dtype)
                    else:
                        beta = 0.0
                    if self.keep_stats or True:
                        with torch.no_grad():
                            bb = beta if torch.is_tensor(beta) else torch.tensor(beta)
                            self._beta_sum += float(bb.float().sum().item())
                            self._beta_steps += int(bb.numel())
                    delta = delta + beta * delta_model
                if self.delta_mask == "content":
                    delta = delta * self._get_content_mask(delta.device, delta.dtype, delta.shape[-1])

                if alpha is None:
                    z_final = z_anchor
                else:
                    if not torch.is_tensor(alpha):
                        alpha = torch.full((batch_size, 1), float(alpha),
                                           device=z_anchor.device, dtype=z_anchor.dtype)
                    # ---- SGCD: 结构化分段门控 (标记之前/之后)
                    if self.seg_gate in ("thinking", "answer"):
                        m = in_seg if self.seg_gate == "answer" else (~in_seg)
                        alpha = alpha * m.to(alpha.dtype).unsqueeze(-1)
                        with torch.no_grad():
                            self._seg_hits += int(m.sum().item())
                            self._seg_steps += int(m.numel())
                    elif self.seg_gate == "head":
                        # 只在前 seg_k 个生成 token 上干预 (方向/角度在这里决定)
                        m = torch.full((batch_size,), step < self.seg_k, device=z_anchor.device)
                        alpha = alpha * m.to(alpha.dtype).unsqueeze(-1)
                        with torch.no_grad():
                            self._seg_hits += int(m.sum().item())
                            self._seg_steps += int(m.numel())
                    if self.jaccard_k > 0 and "pos" in logits:
                        k = min(self.jaccard_k, delta.shape[-1])
                        gate = self._jaccard_gate(
                            logits["pos"].topk(k, dim=-1).indices,
                            logits["neg"].topk(k, dim=-1).indices,
                        ).to(alpha.dtype).unsqueeze(-1)
                        alpha = alpha * gate
                    self._alpha_sum += float(alpha.float().sum().item())
                    self._alpha_steps += int(alpha.numel())
                    # ---- KL 预算门控: alpha_t = min(alpha_t, sqrt(2*eps / Var_p(delta)))
                    if self.kl_budget is not None:
                        p_a = F.softmax(z_anchor.float(), dim=-1)
                        d_ = delta.float()
                        mu_ = (p_a * d_).sum(dim=-1, keepdim=True)
                        var_ = (p_a * (d_ - mu_) ** 2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        cap = (2.0 * self.kl_budget / var_).sqrt()
                        alpha = torch.minimum(alpha.float(), cap).to(z_anchor.dtype)
                        self._kl_cap_sum += float(cap.mean().item())
                        self._kl_cap_steps += 1

                    # ---- CG2: 覆盖率调制 alpha_t *= gamma_t (语义覆盖阀)
                    if self.coverage_gate == "sigmoid" and history_ids is not None:
                        if step < self.coverage_min_step:
                            # warmup: 前缀语义未成形, 用中性 gamma (不能取 1, 否则高 theta 下开头过强)
                            gamma_t = torch.full_like(alpha, 0.5)
                        else:
                            if self._gamma_cache is None or (step - self._gamma_step) >= self.coverage_stride:
                                self._gamma_cache = self._coverage_gamma(
                                    anchor.input_ids, step, history_ids, batch_size,
                                    z_anchor.device, alpha.dtype)
                                self._gamma_step = step
                            gamma_t = self._gamma_cache
                        alpha = alpha * gamma_t
                        self._gamma_sum += float(gamma_t.float().sum().item())
                        self._gamma_sq_sum += float((gamma_t.float() ** 2).sum().item())
                        self._gamma_steps += int(gamma_t.numel())

                    # ---- RG2: 逐 prompt 的可多样性预算门控 alpha_t *= g_prompt
                    if self._pg_t is not None:
                        _g = self._pg_t.to(alpha.dtype)
                        alpha = alpha * _g
                        self._pg_sum += float(_g.float().sum().item())
                        self._pg_steps += int(_g.numel())

                    self._af_sum += float(alpha.float().sum().item())
                    self._af_steps += int(alpha.numel())
                    # ---- 跨模型尺度归一: 把两路 logits 缩放到统一 std 尺度
                    #   Qwen3 的 logit std 是 Qwen2.5 的 ~1.5x、top-1 gap 是 ~24x,
                    #   同一 alpha 在尖锐分布上既翻不动 top-1、又在结构 token 上形成大锤。
                    #   归一化后 ACD 的有效力度与模型族无关, 采样温度也随之自适应。
                    if self.logit_norm is not None:
                        _sa = float(z_ref.float().std())
                        if _sa > 1e-3:
                            _sc = min(self.logit_norm / _sa, 8.0)
                            z_ref = z_ref * _sc
                            z_neg = z_neg * _sc
                            delta = delta * _sc
                    # ---- 信任域: 对比项不得把任何 token 移动超过 anchor 决策裕度的 c 倍
                    if self.alpha_trust is not None:
                        _tr2 = z_ref.topk(2, dim=-1).values
                        _gap = (_tr2[..., 0] - _tr2[..., 1]).clamp_min(1e-3).unsqueeze(-1)
                        _din = delta.abs().max(dim=-1, keepdim=True).values.clamp_min(1e-6)
                        _cap = (self.alpha_trust * _gap / _din).to(alpha.dtype)
                        self._trust_clamped += int((alpha > _cap).sum())
                        alpha = torch.minimum(alpha, _cap)
                    _pert = alpha * delta
                    if self.delta_clip is not None:
                        # 绝对预算: 单个 token 的对比扰动不超过 C logit
                        #   (Qwen3 的 delta 在 EOS/结构 token 上可达 +15, 是复读/跑语的直接来源)
                        _pert = _pert.clamp(-self.delta_clip, self.delta_clip)
                    z_final = z_anchor + _pert

                # ---------------- TACD: 两个独立硬门控
                #   a_t = alpha_max·1[H>=tau_H]   (alpha 已由熵门控给出, 再乘 div_weight)
                #   b_t = beta_max ·1[R>=tau_R]   (3-gram 最大重叠率, 与熵无关)
                if self.tacd and alpha is not None:
                    if not torch.is_tensor(alpha):
                        alpha = torch.full((batch_size, 1), float(alpha),
                                           device=z_anchor.device, dtype=z_anchor.dtype)
                    d_div = z_pos - z_anchor
                    a_t = alpha * self.div_weight
                    if self.tacd_mode == "min":
                        # 两次 forward 版: 重复时直接把 a_t 置零, 不做 d_rep 减法
                        if self._tacd_tri is not None:
                            cur = [tuple(anchor.input_ids[i, -self.rep_n:].tolist()) for i in range(batch_size)]
                            r = torch.tensor(
                                [self._trigram_overlap_ratio(c, *self._tacd_tri[i]) for i, c in enumerate(cur)],
                                device=z_anchor.device, dtype=z_anchor.dtype).unsqueeze(-1)
                            a_t = a_t * (r < self.rep_tau).to(z_anchor.dtype)
                            self._dacd_r_sum += float(r.mean().item())
                            self._dacd_b_sum += float((r >= self.rep_tau).float().mean().item())
                        z_final = z_anchor + a_t * d_div
                        self._dacd_a_sum += float(a_t.float().mean().item())
                        self._dacd_steps += 1
                    else:
                        d_rep = z_neg - z_anchor
                        if self._tacd_tri is not None:
                            cur = [tuple(anchor.input_ids[i, -self.rep_n:].tolist()) for i in range(batch_size)]
                            r = torch.tensor(
                                [self._trigram_overlap_ratio(c, *self._tacd_tri[i]) for i, c in enumerate(cur)],
                                device=z_anchor.device, dtype=z_anchor.dtype).unsqueeze(-1)
                            b_t = (r >= self.rep_tau).to(z_anchor.dtype) * self.rep_weight
                            self._dacd_r_sum += float(r.mean().item())
                        else:
                            b_t = torch.zeros_like(a_t)
                        if self.coeff_cap is not None:
                            ssum = (a_t + b_t).clamp_min(1e-8)
                            scale = torch.clamp(self.coeff_cap / ssum, max=1.0)
                            a_t = a_t * scale
                            b_t = b_t * scale
                        z_final = z_anchor + a_t * d_div - b_t * d_rep
                        self._dacd_a_sum += float(a_t.float().mean().item())
                        self._dacd_b_sum += float(b_t.float().mean().item())
                        self._dacd_steps += 1

                if self.ngram_lambda > 0 and self._ngram_penalty is not None:
                    z_final = z_final - self.ngram_lambda * self._ngram_penalty.to(z_final.dtype)

                # ---------------- Variant B: BACo 式硬路由
                if self.route_gamma is not None:
                    # BACo-P: w=1[ max P_base < gamma ]; BACo-Punc: base 的 top-1 是标点 -> 强制 aligned
                    z_sig = z_pos if self.route_signal == "pos" else z_ref
                    top_prob = F.softmax(z_sig.float(), dim=-1).max(dim=-1).values   # [B]
                    w_bool = top_prob < self.route_gamma
                    if self.route_punc:
                        idx = F.softmax(z_pos.float(), dim=-1).argmax(dim=-1)
                        w_bool = w_bool & (~self._is_punct_ids(idx))
                    w = w_bool.to(z_anchor.dtype).unsqueeze(-1)
                    self._route_sum += float(w.float().sum().item())
                    self._route_steps += int(w.numel())
                    z_route = z_pos if self.route_source == "pos" else z_anchor
                    if self.route_mix == "prob":
                        # BACo 原式: P = w*P_base + (1-w)*P_aligned  (概率空间混合)
                        p_a = F.softmax(z_final.float(), dim=-1)
                        p_b = F.softmax(z_route.float(), dim=-1)
                        p = w * p_b + (1.0 - w) * p_a
                        z_final = torch.log(p.clamp_min(1e-12)).to(z_anchor.dtype)
                    else:
                        z_final = torch.where(w.bool(), z_route, z_final)
            else:
                z_final = z_anchor

            if self.keep_stats and use_guides:
                with torch.no_grad():
                    ref_std = z_anchor.std(dim=-1).mean().clamp_min(1e-6)
                    if "pos" in logits:
                        self._scale_ratio_pos.append(float((z_pos.std(dim=-1).mean() / ref_std).item()))
                    self._scale_ratio_neg.append(float((z_neg.std(dim=-1).mean() / ref_std).item()))

            # ---- 置信度保护的信任域: anchor 很自信时把 final 拉回 anchor
            if self.anchor_pull > 0:
                with torch.no_grad():
                    pa = F.softmax(z_anchor.float(), dim=-1)
                    conf = (pa.max(dim=-1, keepdim=True).values > self.anchor_conf)
                    self._pull_hits += int(conf.sum().item())
                    self._pull_total += int(conf.numel())
                z_final = torch.where(conf,
                                      (1.0 - self.anchor_pull) * z_final + self.anchor_pull * z_anchor,
                                      z_final)

            # ---- logit 微扰: 只在过度自信(低熵)的 token 上加噪声, 打破跨样本塌缩
            if self.logit_noise > 0:
                with torch.no_grad():
                    if self.noise_entropy_max is not None:
                        Hn = compute_entropy(z_final)
                        m = (Hn < self.noise_entropy_max).to(z_final.dtype).unsqueeze(-1)
                    else:
                        m = 1.0
                    z_final = z_final + m * torch.randn_like(z_final) * self.logit_noise

            # ---- 特殊 token 保护（可选）：不让排斥项压低 EOS
            # Qwen3 等模型的 EOS 先验很高，减法会把 EOS 推出候选集，导致停不下来并陷入重复循环。
            # 开启后把 EOS/BOS/PAD 的 logit 恢复为 anchor 原值。
            _protect = bool(self.protect_special) or os.environ.get("XMODEL_PROTECT_SPECIAL", "0") == "1"
            if _protect:
                _pids = getattr(self, "_protect_ids", None)
                if _pids is None:
                    _pids = []
                    for _id in (getattr(self, "eos_token_ids", None) or []):
                        _pids.append(int(_id))
                    for _id in (getattr(self, "pad_token_id", None), getattr(self, "bos_token_id", None),
                                getattr(self.tokenizer, "pad_token_id", None),
                                getattr(self.tokenizer, "bos_token_id", None),
                                getattr(self.tokenizer, "eos_token_id", None)):
                        if isinstance(_id, int):
                            _pids.append(_id)
                    _pids = sorted(set(i for i in _pids if 0 <= i < z_final.shape[-1]))
                    self._protect_ids = _pids
                if _pids:
                    z_final = z_final.clone()
                    z_final[..., _pids] = z_anchor[..., _pids].to(z_final.dtype)

            # ---- temperature / warpers
            next_token_logits = z_final.to(z_ref.dtype if self.combine_dtype == "model" else z_final.dtype)
            if self.answer_temp != 1.0 and self.seg_gate != "none":
                _teff = torch.where(in_seg.unsqueeze(-1), _ans_temp_t,
                                    torch.full_like(_ans_temp_t, float(temperature)))
                next_token_logits = next_token_logits / _teff.to(next_token_logits.dtype)
            elif temperature != 1.0 and temperature > 0:
                next_token_logits = next_token_logits / temperature
            if logits_processor is not None:
                next_token_logits = logits_processor(anchor.input_ids, next_token_logits)

            # ---- 自重复阻断: 已在生成段出现过的 (n-1)-gram 不许再接同一后继
            #   针对 Qwen3 的 "**Answer:**" / "**<answer>**" 自锁 (no_repeat_ngram 的生成段版)
            if self.self_repeat_n >= 2 and (step + 1) >= self.self_repeat_n:
                _n = int(self.self_repeat_n)
                for _i in range(batch_size):
                    if int(unfinished[_i]) == 0:
                        continue
                    _gen = anchor.input_ids[_i, _prompt_len:].tolist()
                    if len(_gen) < _n:
                        continue
                    _key = _gen[-(_n - 1):]
                    _ban = {_gen[_j + _n - 1] for _j in range(len(_gen) - _n + 1)
                            if _gen[_j:_j + _n - 1] == _key}
                    if _ban:
                        _idx = torch.tensor(sorted(_ban), device=next_token_logits.device, dtype=torch.long)
                        next_token_logits[_i, _idx] = float("-inf")
                        self._rep_bans += len(_ban)
            if do_sample:
                probs = F.softmax(next_token_logits.float(), dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(next_token_logits, dim=-1)

            next_tokens = next_tokens * unfinished + pad_id * (1 - unfinished)

            if return_logits_for_analysis:
                analysis.setdefault("tokens", []).append([self.tokenizer.decode(t) for t in next_tokens])
                analysis.setdefault("token_ids", []).append(next_tokens)
                for name, z in logits.items():
                    analysis.setdefault(f"logits_{name}", []).append(z.unsqueeze(1))
                analysis.setdefault("logits_final", []).append(next_token_logits.unsqueeze(1))

            # ---- 所有流同步 append 同一个 token
            for s in streams:
                s.input_ids = torch.cat([s.input_ids, next_tokens[:, None].to(s.device)], dim=-1)
                if s.name not in batched_names:
                    self._update_kwargs(outs[s.name], s.kwargs)

            # ---- SGCD: 更新分段状态 (尾部精确匹配标记 token 序列)
            if _seg_ids_t is not None:
                _n_gen = anchor.input_ids.shape[1] - _prompt_len
                if _n_gen >= _seg_ids_t.numel():
                    _tail = anchor.input_ids[:, -_seg_ids_t.numel():].to(anchor_dev)
                    in_seg = in_seg | (_tail == _seg_ids_t).all(dim=1)

            if stopping_criteria is not None and stopping_criteria(anchor.input_ids, None):
                break

            # finished mask: 命中任意一个 EOS 即结束
            hit = (next_tokens.unsqueeze(1) == eos_tensor.unsqueeze(0)).any(dim=1).long()
            unfinished = unfinished * (1 - hit)

            if unfinished.max() == 0:
                break

        # ---- alpha=0 连续段统计（XMODEL_TRACE_ALPHA=1）
        alpha_run_stats = {}
        if self._alpha_trace:
            import torch as _t
            A = _t.stack(self._alpha_trace, dim=1)          # [B, T]
            runs = []
            for row in (A == 0).tolist():
                c = 0
                for v in row:
                    if v:
                        c += 1
                    elif c:
                        runs.append(c); c = 0
                if c:
                    runs.append(c)
            if runs:
                import statistics as _st
                alpha_run_stats = {
                    "alpha_zero_rate": float((A == 0).float().mean()),
                    "alpha_zero_runs": len(runs),
                    "alpha_zero_run_mean": float(_st.mean(runs)),
                    "alpha_zero_run_p90": float(sorted(runs)[int(0.9 * (len(runs) - 1))]),
                    "alpha_zero_run_max": int(max(runs)),
                    "alpha_zero_frac_in_runs_ge4": float(sum(r for r in runs if r >= 4) / max(1, sum(runs))),
                }

        # ---- 统计
        elapsed = time.time() - t_start
        self.stats = {
            **alpha_run_stats,
            "steps": step + 1,
            "seconds": elapsed,
            "tok_per_s": (batch_size * (step + 1)) / max(elapsed, 1e-6),
            "streams": [s.name for s in streams],
            "stream_models": list(roles.values()),
            "avg_effective_alpha": (self._alpha_sum / self._alpha_steps) if self._alpha_steps else None,
            "pull_ratio": (self._pull_hits / self._pull_total) if self._pull_total else None,
            "anchor_pull": self.anchor_pull,
            "anchor_conf": self.anchor_conf,
            "gate_signal_mean": (self._gate_sum / self._gate_n) if self._gate_n else None,
            "neg_weight": self.neg_weight,
            "dd_ratio_pos_over_neg": (self._dd_r / self._dd_steps) if self._dd_steps else None,
            "dd_cos_pos_neg": (self._dd_cos / self._dd_steps) if self._dd_steps else None,
            "dd_proj_pos_on_neg": (self._dd_proj / self._dd_steps) if self._dd_steps else None,
            "dd_orthogonal_frac_of_pos": (self._dd_orth / self._dd_steps) if self._dd_steps else None,
            "dd_topk_jaccard_pos_neg": (self._dd_topk_jacc / self._dd_steps) if self._dd_steps else None,
            "dd_hist_frac_pos": (self._dd_hist_pos / self._dd_hist_steps) if self._dd_hist_steps else None,
            "dd_hist_frac_neg": (self._dd_hist_neg / self._dd_hist_steps) if self._dd_hist_steps else None,
            "delta_norm_mean": (self._delta_norm_sum / self._delta_norm_steps) if self._delta_norm_steps else None,
            "coverage_gamma_mean": (self._gamma_sum / self._gamma_steps) if self._gamma_steps else None,
            "coverage_gamma_std": (
                max(0.0, self._gamma_sq_sum / self._gamma_steps
                    - (self._gamma_sum / self._gamma_steps) ** 2) ** 0.5
            ) if self._gamma_steps else None,
            "coverage_d_mean": (self._cov_d_sum / self._cov_d_steps) if self._cov_d_steps else None,
            "avg_alpha_final": (self._af_sum / self._af_steps) if self._af_steps else None,
            "trust_clamped_tokens": self._trust_clamped,
            "self_repeat_bans": self._rep_bans,
            "route_ratio": (self._route_sum / self._route_steps) if self._route_steps else None,
            "tacd_alpha_mean": (self._dacd_a_sum / self._dacd_steps) if self._dacd_steps else None,
            "tacd_beta_mean": (self._dacd_b_sum / self._dacd_steps) if self._dacd_steps else None,
            "tacd_div_signal": (self._dacd_j_sum / self._dacd_steps) if (self._dacd_steps and self.div_gate != "none") else None,
            "entropy_mean": (
                float((torch.arange(51, dtype=torch.float32) / 10.0 * self._ent_hist.float()).sum() / self._ent_count)
                if self._ent_count else None
            ),
            **{
                f"entropy_p{q}": (
                    float(torch.nonzero(torch.cumsum(self._ent_hist.float(), 0) / self._ent_count >= q / 100.0)[0]) / 10.0
                    if self._ent_count else None
                )
                for q in (50, 65, 80, 90)
            },
            "tacd_rep_ratio": (self._dacd_r_sum / self._dacd_steps) if self._dacd_steps else None,
            "model_delta_open_ratio": (self._beta_sum / self._beta_steps) if self._beta_steps else None,
            "kl_cap_mean": (self._kl_cap_sum / self._kl_cap_steps) if self._kl_cap_steps else None,
            "seg_gate": self.seg_gate,
            "seg_in_answer_ratio": (self._seg_hits / self._seg_steps) if self._seg_steps else None,
            "prompt_gate_mode": self.prompt_gate_mode,
            "prompt_gate_mean": (self._pg_sum / self._pg_steps) if self._pg_steps else None,
            "prompt_gate_values": (None if self._pg_t is None
                                   else [round(float(x), 4) for x in self._pg_t.squeeze(-1).tolist()]),
            "scale_ratio_pos_mean": (sum(self._scale_ratio_pos) / len(self._scale_ratio_pos))
            if self._scale_ratio_pos else None,
            "scale_ratio_neg_mean": (sum(self._scale_ratio_neg) / len(self._scale_ratio_neg))
            if self._scale_ratio_neg else None,
        }
        avg_critic_tokens_ratio = (
            n_critic_tokens / n_tokens_total if (weight_method in ("entropy", "switch") and n_tokens_total) else 1.0
        )

        if return_logits_for_analysis:
            for k, v in list(analysis.items()):
                if k.startswith("logits"):
                    analysis[k] = torch.cat(v, dim=1)
            return anchor.input_ids, analysis, avg_critic_tokens_ratio

        return anchor.input_ids, avg_critic_tokens_ratio
