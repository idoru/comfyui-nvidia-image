"""LiteCa feature caching for ComfyUI's native MiniMax-H3 (comfy/ldm/minimax/model.py, ComfyUI 0.49).

The method and the math are LiteCa's (vendor/liteca, unmodified: gate basis, Taylor forecast,
test-time correction). This file is only the binding to ComfyUI's H3, replacing upstream's
Diffusers binding (models/minimax_h3/adapter.py) which ComfyUI's packed [tokens, hidden]
layout, in-place gating and chunked MLP do not fit.

Per sampling run:
  * gate trajectories g_l(t) of every block's attention and MLP gate are evaluated for the whole
    sigma schedule (video and text rows at the video timestep, audio rows at the audio timestep),
    and a rank-K temporal basis is taken from them (liteca.core.precision.pooled_reference_basis,
    rank_scope "global" as in upstream's MiniMax-H3 preset);
  * anchor steps (AnchorSchedule: every step < warmup, then every refresh_interval) run the
    blocks natively, and record the stack residual plus K gate-weighted feature banks;
  * skip steps run no block: the last block returns LiteCa's forecast of the stack output from
    the anchors, corrected by the TTC coefficients fitted through the final layer.

Only plain text-to-video+audio at batch size one with one model call per step (CFG 1) is
supported; anything else raises instead of silently producing something different.
"""

import logging

import torch

import comfy.ldm.minimax.model as h3
from comfy.model_prefetch import pause_malloc_graph
from comfy.patcher_extension import WrappersMP

from liteca.config.schema import LiteCaConfig
from liteca.core.calibration import TTCCalibrator
from liteca.core.forecast import Forecaster
from liteca.core.precision import ReferenceForecaster, pooled_reference_basis
from liteca.core.rank_policy import create_rank_policy
from liteca.core.runtime import LiteCaRuntime
from liteca.core.types import AnchorObservation, CacheNode, Query

log = logging.getLogger("liteca_h3")

KEY = "liteca_h3"
_TTC_SAMPLES = 256          # rows per output stream used by the TTC readout, as upstream
_TAGS = 3                   # adaln modality tags: video 0, text 1, audio 2 (h3.SEG_TAG)
_TARGET_KINDS = {"text", "video", "audio"}


def anchor_steps(steps, warmup, refresh):
    """Upstream AnchorSchedule.is_anchor, for reporting."""
    return [s for s in range(steps) if s < warmup or (s - warmup + 1) % refresh == 0]


class _Readout:
    """FinalLayer evaluation and its linearisation on sampled video and audio rows (the TTC target)."""

    def __init__(self, final, t_emb, parts):
        self.final = final
        shift, scale = final.adaln_proj(t_emb)
        self.parts = [(rows, head, shift[t].float(), scale[t].float()) for rows, head, t in parts]

    def _norm_weight(self, like):
        w = self.final.norm.weight
        return None if w is None else comfy_cast(w, like)

    def evaluate(self, hidden):
        out = []
        for rows, head, shift, scale in self.parts:
            x = self.final.norm(hidden.index_select(0, rows))
            out.append(head(x.float() * (1.0 + scale) + shift).float().flatten())
        return torch.cat(out)

    def jvp_at(self, full_hidden, direction):
        out = []
        eps = self.final.norm.eps or torch.finfo(torch.float32).eps
        for rows, head, _, scale in self.parts:
            h = full_hidden.index_select(0, rows).float()
            v = direction.index_select(0, rows).float()
            rms = torch.sqrt((h * h).mean(-1, keepdim=True) + eps)
            unit = h / rms
            tangent = (v - unit * (unit * v).mean(-1, keepdim=True)) / rms
            w = self._norm_weight(tangent)
            if w is not None:
                tangent = tangent * w
            t = tangent * (1.0 + scale)
            # linear part of the head: head(t) - head(0), so quantised/offloaded weights stay ComfyUI's business
            out.append((head(t) - head(torch.zeros_like(t[:1]))).float().flatten())
        return torch.cat(out)


def comfy_cast(weight, like):
    import comfy.model_management as mm
    return mm.cast_to(weight, dtype=torch.float32, device=like.device)


class _Run:
    """State of one sampling run."""

    def __init__(self, cfg, model, sigmas, transformer_options):
        self.cfg = cfg
        self.model = model
        self.sigmas = sigmas[:-1].float().cpu()
        self.steps = len(self.sigmas)
        self.step = -1
        self.runtime = _runtime(cfg)
        self.basis = None         # (coordinates [T, K], weights[feature][k] -> [3, hidden])
        self.anchor = True
        self.hidden_in = None
        self.banks = ()
        self.feature = 0
        self.tag_runs = None      # [(a, b, tag)] contiguous token runs per modality tag
        self.full_steps = 0
        self.shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", model.sigma_shift_video))
        self.shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", model.sigma_shift_audio))

    # --- schedule -------------------------------------------------------------------------
    def begin_step(self, timestep):
        sigma = float(timestep.flatten()[0]) / 1000.0
        step = int((self.sigmas - sigma).abs().argmin())
        if abs(float(self.sigmas[step]) - sigma) > 1e-4 * max(1.0, sigma) or step != self.step + 1:
            raise RuntimeError("LiteCa-H3 needs exactly one model call per sampler step "
                               "(CFG 1, a one-evaluation sampler such as euler or res_multistep); "
                               "got sigma %.6f at step %d" % (sigma, self.step + 1))
        self.step = step
        self.anchor = step < self.cfg.warmup_steps or (step - self.cfg.warmup_steps + 1) % self.cfg.refresh_interval == 0
        self.feature = 0
        self.full_steps += self.anchor

    def query(self):
        coords = self.basis[0]
        return Query(self.step, coords[self.step])

    # --- gate basis -----------------------------------------------------------------------
    def build_basis(self, device, dtype):
        m = self.model
        sigma_v = self.sigmas.clamp(min=1e-6)
        t_v = (1.0 - sigma_v).tolist()
        t_a = (1.0 - h3.time_shift_sigma(sigma_v, self.shift_v, self.shift_a)).tolist()
        emb_v = m._time_embedding(t_v, device, dtype)
        emb_a = m._time_embedding(t_a, device, dtype)
        groups = [[], [], []]   # video, text, audio: [T, 2L, hidden] each
        for block in m.blocks:
            cv = block.adaln_proj(emb_v)
            ca = block.adaln_proj(emb_a)
            for index in (2, 5):    # gate_msa, gate_mlp
                groups[0].append(cv[index][0::_TAGS].float())
                groups[1].append(cv[index][1::_TAGS].float())
                groups[2].append(ca[index][2::_TAGS].float())
        tables = tuple(torch.stack(g, dim=1) for g in groups)
        coords, weights = pooled_reference_basis(tables, self.cfg.gate_rank)
        # weights: per tag [K, 2L, hidden] -> per feature, per k: [3, hidden] (row = tag)
        packed = torch.stack(weights, dim=2)
        per_feature = tuple(tuple(k.to(dtype) for k in f.unbind(0)) for f in packed.unbind(1))
        self.basis = (coords.float(), per_feature)

    # --- anchor capture ---------------------------------------------------------------------
    def set_tags(self, mod_segments):
        runs = []
        for a, b, row in mod_segments:
            if not isinstance(row, int):
                raise RuntimeError("LiteCa-H3 does not support per-token (masked) modulation rows")
            runs.append((a, b, row % _TAGS))
        self.tag_runs = runs

    def capture(self, feature):
        if not self.banks:
            return
        weights = self.basis[1][self.feature]
        for bank, w in zip(self.banks, weights):
            for a, b, tag in self.tag_runs:
                bank[a:b].addcmul_(feature[a:b], w[tag].to(bank.dtype))
        self.feature += 1


def _runtime(cfg):
    forecaster = Forecaster(method=cfg.forecast, max_order=cfg.max_order,
                            warmup_steps=cfg.warmup_steps, ema_alpha=cfg.ema_alpha)
    # upstream's MiniMax-H3 binding uses the "packed" reference precision and a float32 Gram
    reference = ReferenceForecaster(forecaster, "packed")
    return LiteCaRuntime(
        config=cfg, forecaster=reference, reconstruct=reference.reconstruct,
        calibrator=TTCCalibrator(bounds=cfg.coefficient_bounds, ridge=cfg.ridge, gram_dtype=torch.float32),
        rank_policy=create_rank_policy(cfg.rank_policy, mode=cfg.auto_rank_mode, tolerance=cfg.rank_tolerance))


def _block_forward(run, block, x, t_emb, mod_segments, rope_freqs, transformer_options, attention):
    """h3.DiTBlock.forward (ComfyUI 0.49.2), recording the attention and MLP outputs on anchor steps."""
    attention = block.attn if attention is None else attention
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
    h = h3._mod_scale_shift(block.norm1(x), shift_msa, scale_msa, mod_segments)
    a = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
    run.capture(a)
    x = h3._mod_gate(x, gate_msa, a, mod_segments)
    del a
    h = h3._mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments)
    if h.shape[0] <= h3.MLP_CHUNK_TOKENS:
        h = block.mlp(h)
    else:
        for hs in h.tensor_split(2):
            hs.copy_(block.mlp(hs))
    run.capture(h)
    return h3._mod_gate(x, gate_mlp, h, mod_segments)


class LiteCaH3:
    def __init__(self, cfg):
        self.cfg = cfg
        self.run = None
        self.last = None    # summary of the last finished run, for logging

    # SAMPLER_SAMPLE: one sampling run
    def sampler_sample(self, executor, guider, sigmas, extra_args, callback, noise, *args, **kwargs):
        model = guider.model_patcher.get_model_object("diffusion_model")
        if type(model) is not h3.MiniMaxH3Model:
            raise RuntimeError("LiteCa-H3 needs ComfyUI's native MiniMax-H3 video model")
        to = extra_args.get("model_options", {}).get("transformer_options", {})
        self.run = _Run(self.cfg, model, sigmas, to)
        try:
            out = executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)
            if self.run.step != self.run.steps - 1:
                raise RuntimeError("sampler stopped at step %d of %d" % (self.run.step + 1, self.run.steps))
            log.info("LiteCa-H3: %d of %d steps computed in full (rank %d, warmup %d, refresh %d), TTC coefficients %s",
                     self.run.full_steps, self.run.steps, self.cfg.gate_rank, self.cfg.warmup_steps,
                     self.cfg.refresh_interval, tuple(round(c, 3) for c in self.run.runtime.coefficients))
            self.last = (self.run.full_steps, self.run.steps)
            return out
        finally:
            self.run = None     # drops history, banks and basis

    # DIFFUSION_MODEL: one denoiser call
    def diffusion_model(self, executor, x, timestep, context, transformer_options, *args, **kwargs):
        run = self.run
        if run is None:
            raise RuntimeError("LiteCa-H3 model called outside a sampling run")
        payload = kwargs.get("minimax_payload") or {}
        if (x[0].shape[0] != 1 or transformer_options.get("cond_or_uncond", [0]) != [0]
                or kwargs.get("denoise_mask") is not None or kwargs.get("audio_denoise_mask") is not None
                or payload.get("keyframes") or payload.get("refs")):
            raise RuntimeError("LiteCa-H3 supports plain text-to-video+audio at batch size 1 with CFG 1 "
                               "(no keyframes, references or masks)")
        run.begin_step(timestep)
        try:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        finally:
            run.hidden_in = None
            run.banks = ()

    # patches_replace["dit"][("double_block", i)]
    def block(self, index):
        def replace(args, extra):
            run = self.run
            x = args["img"]
            if run is None:
                return extra["original_block"](args)
            model, last = run.model, index == len(run.model.blocks) - 1
            # H3's forward records its allocations as a malloc graph that is replayed every step; the
            # cache outlives a step, so everything LiteCa allocates is kept out of the graph.
            if index == 0:
                layout = args["layout"]
                if any(kind not in _TARGET_KINDS for _, _, kind in layout.segments):
                    raise RuntimeError("LiteCa-H3 supports text-to-video+audio only")
                run.set_tags(args["mod_segments"])
                with pause_malloc_graph():
                    if run.basis is None:
                        run.build_basis(x.device, x.dtype)
                    run.hidden_in = x.clone()   # blocks update the stream in place
                    if run.anchor and run.cfg.gate_rank:
                        run.banks = tuple(torch.zeros_like(x) for _ in range(run.cfg.gate_rank))
            if not run.anchor:
                if not last:
                    return {"img": x}
                with pause_malloc_graph():
                    pred = run.runtime.predict_skip(run.query(), run.hidden_in).to(x.dtype)
                return {"img": pred}
            out = _block_forward(run, model.blocks[index], x, args["t_emb"], args["mod_segments"],
                                 args["rope_freqs"], args["transformer_options"], args.get("attention"))
            if last:
                with pause_malloc_graph():
                    self._commit_anchor(run, out, args)
            return {"img": out}
        return replace

    def _commit_anchor(self, run, full, args):
        if run.banks and run.feature != 2 * len(run.model.blocks):
            raise RuntimeError("LiteCa-H3 captured %d of %d features" % (run.feature, 2 * len(run.model.blocks)))
        residual = (full.float() - run.hidden_in.float()).to(full.dtype)
        query = run.query()
        node = CacheNode(run.step, query.alpha, residual, run.banks)
        readout = None
        if run.cfg.gate_rank and run.cfg.correction == "ttc":
            readout = self._readout(run, args)
        update = run.runtime.prepare_anchor(query, run.hidden_in, AnchorObservation(full, node), readout)
        run.runtime.commit(update)

    @staticmethod
    def _readout(run, args):
        segments = {kind: (a, b) for a, b, kind in args["layout"].segments}
        rows_of = {a: row for a, _, row in args["mod_segments"]}
        final = run.model.final_layer
        parts = []
        for kind, head in (("video", final.video_out), ("audio", final.audio_out)):
            if kind not in segments or head is None:
                continue
            a, b = segments[kind]
            n = b - a
            rows = a + torch.linspace(0, n - 1, min(n, _TTC_SAMPLES), device=args["img"].device).long()
            parts.append((rows, head, rows_of[a] // _TAGS))
        if final.pdd_steps != 1:
            raise RuntimeError("LiteCa-H3 TTC readout does not support PDD heads")
        return _Readout(final, args["t_emb"], parts)


def patch(model, gate_rank=3, warmup_steps=8, refresh_interval=5, forecast="taylor", max_order=1,
          correction="ttc"):
    """Return a clone of MODEL that samples with LiteCa (defaults: upstream's MiniMax-H3 preset)."""
    if model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, KEY):
        raise RuntimeError("LiteCa-H3 is already applied to this model")
    diffusion = model.get_model_object("diffusion_model")
    if type(diffusion) is not h3.MiniMaxH3Model:
        raise RuntimeError("LiteCa-H3 needs ComfyUI's native MiniMax-H3 video model, not %s" % type(diffusion).__name__)
    if diffusion.final_layer.pdd_steps != 1:
        raise RuntimeError("LiteCa-H3 does not support PDD (few-step distilled) heads")
    replace = model.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    if any(key[0] == "double_block" for key in replace):
        raise RuntimeError("another patch already replaces MiniMax-H3 blocks; LiteCa-H3 cannot be combined with it")
    cfg = LiteCaConfig(gate_rank=gate_rank, rank_scope="global", forecast=forecast, max_order=max_order,
                       warmup_steps=warmup_steps, refresh_interval=refresh_interval, correction=correction)
    state = LiteCaH3(cfg)
    m = model.clone()
    m.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, KEY, state.sampler_sample)
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, KEY, state.diffusion_model)
    for i in range(len(diffusion.blocks)):
        m.set_model_patch_replace(state.block(i), "dit", "double_block", i)
    return m
