"""Three-stage SelfLift sampler nodes.

Generalizes the two-stage SelfLift transition to consecutive low -> mid -> target
resolution stages. Each transition reuses the previous stage's final denoiser
evaluation (Eq. 3), lifts it with the Artifact-Aware Consistency Lift, and
re-noises it at that evaluation's sigma, so the total NFE equals the schedule's
step count. The existing two-stage nodes in nodes.py are independent of this
module.
"""

import logging
import os

import torch

import comfy.model_management
import comfy.model_sampling
import comfy.model_patcher
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview

from . import selflift
from . import h3_upscaler
from . import h3_tiling
from .diagnostics import log_memory
from .nodes import (_StageTimer, _upscaler_input, _streams, _pack, _validate_latent_input,
                    _mask_blend_fn, _euler_step, _resize_keyframes, _debug_dump)


def _validate_sampling(model_sampling, sampler):
    """Any sampler is accepted; every stage uses the same one.

    The transition needs only the clean prediction of a stage's last evaluation:
    re-noising the lifted endpoint at that evaluation's sigma and taking its Euler
    step to the next sigma equals re-noising it directly at the next sigma, so the
    next stage starts from an ordinary noisy latent that any sampler can continue.
    Multistep history restarts at each stage, as with split-sigma workflows.
    """
    if not isinstance(model_sampling, comfy.model_sampling.CONST):
        raise ValueError("SelfLift requires a rectified-flow model")
    if not isinstance(sampler, comfy.samplers.Sampler):
        raise ValueError("SelfLift: the sampler input is not a ComfyUI sampler")


def _validate_sigmas(sigmas):
    if sigmas.ndim != 1 or not sigmas.is_floating_point():
        raise ValueError("SelfLift: sigmas must be a one-dimensional floating-point tensor")
    if not torch.isfinite(sigmas).all() or (sigmas < 0).any():
        raise ValueError("SelfLift: sigmas must be finite and nonnegative")


def _validate_schedule(sigmas, stage_steps):
    """stage_steps: denoiser evaluations per stage, in order; they must cover the schedule."""
    _validate_sigmas(sigmas)
    if sigmas.numel() < 2:
        return
    total = sigmas.numel() - 1
    if any(not isinstance(n, int) or n < 1 for n in stage_steps) or sum(stage_steps) != total:
        raise ValueError(f"SelfLift: stage steps {list(stage_steps)} must each be at least 1 and sum to the {total} schedule steps")
    if (sigmas[1:] > sigmas[:-1]).any():
        raise ValueError("SelfLift: sigmas must be non-increasing")
    if (sigmas[:-1] <= 0).any():
        raise ValueError("SelfLift: only the final sigma may be zero")
    boundary = 0
    for n in stage_steps[:-1]:
        boundary += n
        if sigmas[boundary] >= 1:
            raise ValueError(f"SelfLift: the starting sigma of a later stage (schedule step {boundary}) must be less than 1")


def _stage_names(count):
    if count == 1:
        return ["sampling"]
    if count == 2:
        return ["low_resolution", "high_resolution"]
    if count == 3:
        return ["low_resolution", "mid_resolution", "high_resolution"]
    return [f"stage_{i + 1}" for i in range(count)]


def three_stage_plan(sigmas, lowres_scale, midres_scale, mid_steps, high_steps):
    """Map (mid_steps, high_steps), counted from the end of the schedule, to stages.

    A zero-step stage is skipped; mid_steps=high_steps=0 is ordinary sampling at the
    target size. The final stage always runs at the latent_image size.
    """
    total = sigmas.numel() - 1
    if mid_steps < 0 or high_steps < 0:
        raise ValueError("SelfLift: mid_steps and high_steps must be nonnegative")
    if mid_steps == 0 and high_steps == 0:
        return [(1.0, total)]
    if high_steps == 0:
        raise ValueError("SelfLift: high_steps=0 with mid_steps>0 would end below the target size; "
                         "set mid_steps=0 for a two-stage run or give the final stage at least one step")
    low_steps = total - mid_steps - high_steps
    if low_steps < 1:
        raise ValueError(f"SelfLift: mid_steps {mid_steps} + high_steps {high_steps} leave no low-resolution step "
                         f"in a {total}-step schedule")
    if mid_steps > 0 and lowres_scale > midres_scale:
        raise ValueError("SelfLift: lowres_scale must not exceed midres_scale")
    stages = [(lowres_scale, low_steps)]
    if mid_steps > 0:
        stages.append((midres_scale, mid_steps))
    stages.append((1.0, high_steps))
    return stages


def multistage_sample(model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                      stages, rho, w_min, w_max, latent_upsample, latent_lifter=None,
                      highres_tiling=False, model_hires=None, audio_renoise=False, cfg_hires=None):
    """Run the sampling schedule in consecutive resolution stages.

    stages: [(spatial_scale, steps), ...] relative to the latent_image size; the last
    stage runs at the latent_image size whatever its scale. Each transition reuses the
    previous stage's final denoiser evaluation as the clean-endpoint prediction, lifts
    it with the Artifact-Aware Consistency Lift, re-noises it at that evaluation's sigma,
    and completes the Euler interval without another evaluation, preserving NFE.
    Stage 1 runs `model` at `cfg`; later stages run `model_hires` (if given) at
    `cfg_hires` (if given, else `cfg`).
    """
    stage_steps = [n for _, n in stages]
    _validate_schedule(sigmas, stage_steps)
    if sigmas.numel() < 2:
        return latent_image
    for scale, _ in stages[:-1]:
        if not 0.25 <= scale <= 1.0:
            raise ValueError("SelfLift: stage scales must be between 0.25 and 1")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("SelfLift: rho must be between 0 and 1")
    if not 0.0 <= w_min <= w_max <= 1.0:
        raise ValueError("SelfLift: weights must satisfy 0 <= w_min <= w_max <= 1")
    noise_mask = _validate_latent_input(latent_image)
    if highres_tiling and noise_mask is not None:
        raise ValueError("SelfLift: noise_mask is not compatible with highres_tiling")

    model_sampling = model.get_model_object("model_sampling")
    _validate_sampling(model_sampling, sampler)

    streams, nested = _streams(comfy.sample.fix_empty_latent_channels(
        model, latent_image["samples"], latent_image.get("downscale_ratio_spacial", None),
        latent_image.get("downscale_ratio_temporal", None)))
    hires_base = model_hires if model_hires is not None else model
    video = streams[0].ndim == 5
    if video:
        b, c, t, H, W = streams[0].shape
    else:
        b, c, H, W = streams[0].shape
        t = None
    count = len(stages)
    sizes = [(max(2, round(H * scale / 2) * 2), max(2, round(W * scale / 2) * 2)) for scale, _ in stages[:-1]]
    sizes.append((H, W))
    shapes = [(b, c, t, h, w) if video else (b, c, h, w) for h, w in sizes]
    boundaries = [sum(stage_steps[:i + 1]) for i in range(count - 1)]
    names = _stage_names(count)
    logging.info("[SelfLift plan] stages=%s target_latent=%s nfe=%s transitions=%s "
                 "rho=%.4f weights=(%.4f, %.4f) direct_lift=%s pixel_anchor=%s cfg=%.4f cfg_hires=%.4f mask=%s hires_model=%s",
                 shapes, tuple(streams[0].shape), stage_steps,
                 [f"{sizes[i][0]}x{sizes[i][1]}->{sizes[i + 1][0]}x{sizes[i + 1][1]} "
                  f"sigma_prediction={sigmas[k - 1].item():.8g} sigma_resume={sigmas[k].item():.8g}"
                  for i, k in enumerate(boundaries)],
                 rho, w_min, w_max,
                 "skipped" if rho == 1.0 and w_min == 1.0 else "external" if latent_lifter is not None else latent_upsample,
                 rho > 0.0 and w_max > 0.0, cfg, cfg if cfg_hires is None else cfg_hires,
                 "none" if noise_mask is None else f"{tuple(noise_mask.shape)}",
                 "custom" if model_hires is not None else "same")

    device = comfy.model_management.intermediate_device()
    source_video = streams[0].to(device)
    audio_streams = [s.to(device) for s in streams[1:]]
    del streams

    def resize_video(x, hw):
        if tuple(x.shape[-2:]) == tuple(hw):
            return x
        if video:
            return torch.nn.functional.interpolate(x.float(), size=(t,) + tuple(hw), mode="trilinear",
                                                   align_corners=False).to(dtype=x.dtype)
        return torch.nn.functional.interpolate(x.float(), size=hw, mode="bilinear",
                                               align_corners=False).to(dtype=x.dtype)

    m_full = None
    if noise_mask is not None:
        m_full = noise_mask.expand(b, 1, t, H, W) if video and noise_mask.shape[2] == 1 and t > 1 else noise_mask

    def resize_mask(hw):
        if m_full is None or tuple(hw) == (H, W):
            return m_full
        h, w = hw
        if video:
            m = torch.nn.functional.interpolate(
                m_full.reshape(b * t, 1, H, W).float(), size=(h, w), mode="bilinear", align_corners=False
            ).reshape(b, 1, t, h, w)
        else:
            m = torch.nn.functional.interpolate(m_full.float(), size=(h, w), mode="bilinear", align_corners=False)
        return m.clamp(0.0, 1.0)

    def masked_model(base, video_anchor, m):
        # pin the unmasked region to the clean anchor via a post-CFG x0 blend;
        # ComfyUI's denoise_mask path is unusable here: the resume latent of a later
        # stage deliberately carries noise, which would contaminate its anchor
        if m is None:
            return base
        patched = base.clone()
        if nested:
            flat_mask = m.reshape(b, 1, -1).repeat(1, 1, c).to(video_anchor.device)
            flat_anchor = video_anchor.reshape(b, 1, -1)
            for s in audio_streams:
                flat_mask = torch.cat([flat_mask, torch.ones_like(s.reshape(b, 1, -1))], dim=-1)
                flat_anchor = torch.cat([flat_anchor, s.reshape(b, 1, -1)], dim=-1)
            hook = _mask_blend_fn(flat_anchor, flat_mask)
        else:
            hook = _mask_blend_fn(video_anchor, m)
        patched.model_options = comfy.model_patcher.set_model_options_post_cfg_function(patched.model_options, hook)
        return patched

    total_steps = sigmas.shape[-1] - 1
    callback = latent_preview.prepare_callback(model, total_steps)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    latent_format = model.get_model_object("latent_format")
    resolution_scale = getattr(latent_format, "spacial_downscale_ratio", 1)

    stage_latent = _pack([resize_video(source_video, sizes[0])] + audio_streams, nested)
    stage_noise = comfy.sample.prepare_noise(stage_latent, seed, latent_image.get("batch_index", None))
    start = 0
    out = None
    for i, (stage_hw, steps) in enumerate(zip(sizes, stage_steps)):
        final = i == count - 1
        end = start + steps
        anchor = resize_video(source_video, stage_hw)
        mask = resize_mask(stage_hw)
        base = model if i == 0 else hires_base
        if highres_tiling and i > 0:
            base = h3_tiling.tiled_model(base, [shapes[i]] + [tuple(s.shape) for s in audio_streams])
        stage_model = masked_model(base, anchor, mask)
        if video and not final:  # keyframe cond latents share the generation grid on MiniMax H3
            stage_positive = _resize_keyframes(positive, *stage_hw)
            stage_negative = _resize_keyframes(negative, *stage_hw)
        else:
            stage_positive, stage_negative = positive, negative

        transition = {}
        evaluations = 0

        def stage_callback(step, x0, x, total, start=start, steps=steps, final=final, name=names[i]):
            nonlocal evaluations
            step = evaluations
            evaluations += 1
            if evaluations > steps:
                raise RuntimeError(f"SelfLift: too many {name} callbacks for the schedule")
            preview_x0 = x0
            if not final:
                if step == steps - 1:
                    transition["state"] = x
                    transition["x0"] = x0
                # Preview decoders expect the target grid.  Decode a temporary lifted
                # preview while keeping the sampler state at its true resolution.
                if video:
                    preview_streams, preview_nested = _streams(x0)
                    preview_video = torch.nn.functional.interpolate(
                        preview_streams[0].float(), size=(t, H, W), mode="trilinear", align_corners=False
                    ).to(preview_streams[0].dtype)
                    preview_x0 = _pack([preview_video] + preview_streams[1:], preview_nested)
                    del preview_video, preview_streams
                elif x0.ndim == 4:
                    preview_x0 = torch.nn.functional.interpolate(
                        x0.float(), size=(H, W), mode="bilinear", align_corners=False
                    ).to(x0.dtype)
                x = preview_x0
            result = callback(start + step, preview_x0, x, total_steps)
            del preview_x0
            timer.mark(f"step {step + 1}/{steps}" + (" (includes setup)" if step == 0 else ""))
            return result

        if highres_tiling and i > 0:
            logging.info("[SelfLift plan] automatic tiling enabled for %s; preparation selects the tile count", names[i])
        timer = _StageTimer(names[i], stage_model.load_device, stage_hw, resolution_scale)
        log_memory(f"{names[i]} start", stage_model.load_device)
        # A non-final stage's last sampler update is discarded and rebuilt after the transition.
        stage_cfg = cfg if i == 0 or cfg_hires is None else cfg_hires
        sampled = comfy.samplers.sample(stage_model, stage_noise, stage_positive, stage_negative, stage_cfg,
                                        stage_model.load_device, sampler, sigmas[start:end + 1],
                                        stage_model.model_options, latent_image=stage_latent,
                                        callback=stage_callback, disable_pbar=disable_pbar, seed=seed)
        if evaluations != steps:
            raise RuntimeError(f"SelfLift: expected {steps} {names[i]} callbacks, received {evaluations}; check sampler wrappers")
        del stage_latent, stage_noise, stage_positive, stage_negative, stage_model
        if final:
            out = sampled
            timer.finish()
            log_memory(f"{names[i]} end", model.load_device)
            break
        del sampled
        timer.finish()
        log_memory(f"{names[i]} end", model.load_device)

        next_hw = sizes[i + 1]
        label = "transition" if count == 2 else f"transition_{i + 1}"
        transition_timer = _StageTimer(label, model.load_device, next_hw, resolution_scale)
        low_streams, nested = _streams(transition.pop("state"))
        x0_streams, _ = _streams(transition.pop("x0"))
        sigma_k = sigmas[end - 1]
        sigma_next = sigmas[end]
        auxiliary_next = [_euler_step(state.to(device), denoised.to(device), sigma_k, sigma_next)
                          for state, denoised in zip(low_streams[1:], x0_streams[1:])]
        audio_x0 = [denoised.to(device) for denoised in x0_streams[1:]] if audio_renoise else []
        z0_low_vae = latent_format.process_out(x0_streams[0].float()).to(device)
        del low_streams, x0_streams
        transition_timer.mark("prepare_endpoint")
        log_memory(f"{label} endpoint_ready", model.load_device)

        # Artifact-Aware Consistency Lift (Eqs. 4-9); skip branches the weights discard
        need_pix = rho > 0.0 and w_max > 0.0
        need_lat = not (rho >= 1.0 and w_min >= 1.0 and w_max >= 1.0)
        z_lat_vae, z_pix_vae = selflift.paired_lifts(
            z0_low_vae, vae, next_hw, latent_upsample, latent_lifter,
            need_lat=need_lat, need_pix=need_pix)
        transition_timer.mark("paired_lifts")
        log_memory(f"{label} lifts_ready", model.load_device)
        z_lat = latent_format.process_in(z_lat_vae) if z_lat_vae is not None else None
        z_pix = latent_format.process_in(z_pix_vae) if z_pix_vae is not None else None
        next_mask = resize_mask(next_hw)
        z0_high = selflift.artifact_aware_consistency_lift(z_lat, z_pix, rho, w_min, w_max, mask=next_mask)
        if next_mask is not None:
            # restore the keep-region with the true original instead of any lifted estimate
            m_cast = next_mask.to(device=z0_high.device, dtype=z0_high.dtype)
            z0_high = z0_high * m_cast + resize_video(source_video, next_hw).to(z0_high) * (1.0 - m_cast)
        if os.environ.get("SELFLIFT_DEBUG", "0") == "1":
            prefix = "" if count == 2 else f"t{i + 1}_"
            _debug_dump(vae, {
                prefix + "z0_low": z0_low_vae,
                prefix + "z_lat": z_lat_vae,
                prefix + "z_pix": z_pix_vae,
                prefix + "z0_high": latent_format.process_out(z0_high),
            })
        z0_high = z0_high.to(device)
        del z0_low_vae, z_lat_vae, z_pix_vae, z_lat, z_pix
        transition_timer.mark("correction_and_debug")
        log_memory(f"{label} correction_ready", model.load_device)

        # Re-noise the corrected endpoint at the sigma of the reused model evaluation,
        # then complete that Euler interval without another denoiser call.
        # The video noise is drawn first from the generator, so it is the same with or
        # without audio_renoise.
        noise_streams, _ = _streams(comfy.sample.prepare_noise(
            _pack([z0_high] + audio_x0, nested and bool(audio_x0)), (seed + i + 1) % (1 << 64),
            latent_image.get("batch_index", None)))
        video_noise = noise_streams[0].to(z0_high)
        video_state = model_sampling.noise_scaling(sigma_k, video_noise, z0_high)
        if audio_x0:
            # audio_renoise: replace the audio state's own noise with fresh noise of the same
            # level, i.e. re-noise the clean audio prediction directly at sigma_next
            auxiliary_next = [model_sampling.noise_scaling(sigma_next, n.to(x0), x0)
                              for n, x0 in zip(noise_streams[1:], audio_x0)]
        next_streams = [_euler_step(video_state, z0_high, sigma_k, sigma_next)] + auxiliary_next
        del z0_high, video_noise, video_state, auxiliary_next, noise_streams, audio_x0
        resume_streams = [model_sampling.inverse_noise_scaling(sigma_next, s) for s in next_streams]
        stage_latent = model.model.process_latent_out(_pack(resume_streams, nested))
        stage_noise = _pack([torch.zeros_like(s) for s in resume_streams], nested)
        del next_streams, resume_streams
        transition_timer.mark("renoise")
        transition_timer.finish()
        log_memory(f"{label} end", model.load_device)
        start = end

    result = latent_image.copy()
    result["samples"] = out.to(device=comfy.model_management.intermediate_device(),
                                dtype=comfy.model_management.intermediate_dtype())
    return result


def _stage_inputs(lowres_default, midres_default, mid_default, high_default):
    return {
        "lowres_scale": ("FLOAT", {"default": lowres_default, "min": 0.25, "max": 1.0, "step": 0.01,
                                   "tooltip": "Side-length scale of stage 1 relative to latent_image (area ratio = scale²; e.g. 1.5 MP of a 9 MP target is 0.41)."}),
        "midres_scale": ("FLOAT", {"default": midres_default, "min": 0.25, "max": 1.0, "step": 0.01,
                                   "tooltip": "Side-length scale of stage 2 relative to latent_image (e.g. 4 MP of a 9 MP target is 0.67). Ignored when mid_steps is 0."}),
        "mid_steps": ("INT", {"default": mid_default, "min": 0, "max": 10000,
                              "tooltip": "Schedule steps run at midres_scale, taken from the end of the sigmas before high_steps. 0 skips the mid stage (two-stage SelfLift)."}),
        "high_steps": ("INT", {"default": high_default, "min": 0, "max": 10000,
                               "tooltip": "Final schedule steps run at the latent_image size. Stage 1 runs the remaining steps. mid_steps = high_steps = 0 is ordinary sampling at the target size."}),
    }


_CFG_HIRES = ("FLOAT", {"default": 1.0, "min": -1.0, "max": 100.0, "step": 0.1, "round": 0.01,
                       "tooltip": "CFG for the mid and high stages. Default 1.0 suits a distilled/turbo model_hires; set -1 to use `cfg` for every stage. Stage 1 always uses `cfg`."})

_MODEL_HIRES = ("MODEL", {"tooltip": "Optional: model used for the mid and high stages instead of `model` (e.g. a different checkpoint or LoRA stack). Must share the same architecture and latent format. Stage 1 always runs on `model`."})


class SelfLift3StageImageSampler:
    """Three-stage SelfLift-zero for compatible rectified-flow image backbones."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "vae": ("VAE", {"tooltip": "VAE used for the pixel re-encode anchor at each resolution transition."}),
            "latent_image": ("LATENT", {"tooltip": "Target-resolution latent defining the output size. Existing latent content and noise masks are accepted."}),
            "sampler": ("SAMPLER", {"tooltip": "Any sampler, shared by all stages. SelfLift reuses each stage's last prediction, so a transition adds no model call. Samplers that make one model call per step keep the NFE equal to the step count."}),
            "sigmas": ("SIGMAS", {"tooltip": "Full schedule (e.g. BasicScheduler with all steps); the stages split it."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            **_stage_inputs(0.41, 0.67, 3, 2),
            "rho": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Fraction of locations corrected toward the pixel-VAE anchor at each transition. Paper: 0.4 for FLUX.2-Klein, 0.3 for Z-Image-Turbo."}),
            "w_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "latent_upsample": (["nearest", "bilinear"], {"default": "nearest", "tooltip": "Interpolation for the direct latent lift (paper: nearest)."}),
        }, "optional": {
            "model_hires": _MODEL_HIRES,
            "cfg_hires": _CFG_HIRES,
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "selflift"

    def sample(self, model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
               lowres_scale, midres_scale, mid_steps, high_steps, rho, w_min, w_max, latent_upsample, model_hires=None,
               cfg_hires=1.0):
        _validate_sigmas(sigmas)
        if sigmas.numel() < 2:
            return (latent_image,)
        stages = three_stage_plan(sigmas, lowres_scale, midres_scale, mid_steps, high_steps)
        return (multistage_sample(model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                                  stages, rho, w_min, w_max, latent_upsample, model_hires=model_hires,
                                  cfg_hires=None if cfg_hires < 0 else cfg_hires),)


class SelfLift3StageH3Sampler:
    """Three-stage SelfLift for MiniMax H3 audio-video latents."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "vae": ("VAE", {"tooltip": "Video VAE used for the pixel re-encode anchor at each resolution transition."}),
            "latent_image": ("LATENT", {"tooltip": "Target-resolution H3 AV latent defining size and duration. Existing latent content and noise masks are accepted."}),
            "sampler": ("SAMPLER", {"tooltip": "Any sampler, shared by all stages. SelfLift reuses each stage's last prediction, so a transition adds no model call. Samplers that make one model call per step keep the NFE equal to the step count."}),
            "sigmas": ("SIGMAS", {"tooltip": "Full schedule (e.g. BasicScheduler with all steps); the stages split it."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            **_stage_inputs(0.5, 0.75, 2, 2),
            "rho": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Fraction of highest-risk locations corrected toward the pixel-VAE anchor at each transition. 0 uses only the external latent upscaler and skips the VAE round trip. For SelfLift-zero with upscaler_model=none, start near 0.6."}),
            "w_min": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            "w_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "upscaler_model": _upscaler_input(),
        }, "optional": {
            "model_hires": _MODEL_HIRES,
            "cfg_hires": _CFG_HIRES,
            "highres_tiling": ("BOOLEAN", {"default": False, "label_on": "High-resolution tiling: on", "label_off": "High-resolution tiling: off", "tooltip": "Experimental: select 1–8 spatial tiles from available memory for the mid and high stages. Audio input and references remain complete; only the first tile's audio prediction is retained."}),
            "upscaler_unload": ("BOOLEAN", {"default": True, "label_on": "Unload after upscale: on", "label_off": "Unload after upscale: off", "tooltip": "Unload the external H3 upscaler from VRAM after each lift, before the next stage loads."}),
            "upscaler_sharpness": ("INT", {"default": 1, "min": 1, "max": 6, "tooltip": "2D upscaler sharpness tier: 1 is most faithful, 6 is sharpest. Ignored by the 3D upscaler."}),
            "audio_renoise": ("BOOLEAN", {"default": False, "label_on": "Audio re-noise: on", "label_off": "Audio re-noise: off", "tooltip": "At each transition, re-noise the audio's clean prediction with fresh noise at the next stage's sigma instead of continuing the audio's own sampling path. On matches a manual split-sigma flow that re-noises the whole AV latent; off keeps the audio trajectory deterministic. Video is unaffected."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "selflift"

    def sample(self, model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
               lowres_scale, midres_scale, mid_steps, high_steps, rho, w_min, w_max, upscaler_model,
               model_hires=None, highres_tiling=False, upscaler_unload=True, upscaler_sharpness=1,
               audio_renoise=False, cfg_hires=1.0):
        _validate_sigmas(sigmas)
        if sigmas.numel() < 2:
            return (latent_image,)
        stages = three_stage_plan(sigmas, lowres_scale, midres_scale, mid_steps, high_steps)
        lifter = None
        if len(stages) > 1:
            if rho == 0.0 and upscaler_model == "none":
                raise ValueError(
                    "SelfLift H3: rho=0 with upscaler_model=none disables both SelfLift-zero correction "
                    "and external latent upscaling; choose rho>0 or select an external H3 upscaler."
                )
            if upscaler_model != "none":
                if rho > 0.0 and w_max > 0.0:
                    logging.warning("SelfLift H3: rho > 0 with an external upscaler is a hybrid experiment")
                lifter = lambda z, hw: h3_upscaler.learned_latent_lift(z, hw, upscaler_model, force_unload=upscaler_unload,
                                                                       sharpness=upscaler_sharpness)
        return (multistage_sample(model, positive, negative, vae, latent_image, sampler, sigmas, seed, cfg,
                                  stages, rho, w_min, w_max, "nearest", latent_lifter=lifter,
                                  highres_tiling=highres_tiling, model_hires=model_hires,
                                  audio_renoise=audio_renoise, cfg_hires=None if cfg_hires < 0 else cfg_hires),)


NODE_CLASS_MAPPINGS = {
    "SelfLift3StageImageSampler": SelfLift3StageImageSampler,
    "SelfLift3StageH3Sampler": SelfLift3StageH3Sampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SelfLift3StageImageSampler": "SelfLift 3-Stage Sampler (Image)",
    "SelfLift3StageH3Sampler": "SelfLift 3-Stage Sampler (MiniMax H3)",
}
