from typing import Callable, Optional, Tuple, Union
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from tqdm import tqdm
import numpy as np

from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps


FieldProjector = Callable[..., torch.Tensor]


def _flowedit_progress(T_steps: int, n_min: int, n_max: int) -> dict[int, float]:
    """Map direct-FlowEdit timestep indices to normalized early-to-late progress."""
    active = [
        i for i in range(T_steps)
        if T_steps - i <= n_max and T_steps - i > n_min
    ]
    if not active:
        return {}
    if len(active) == 1:
        return {active[0]: 0.0}
    return {index: position / (len(active) - 1) for position, index in enumerate(active)}


def _randn_like_views(x: torch.Tensor, shared: bool) -> torch.Tensor:
    if not shared or x.shape[0] == 1:
        return torch.randn_like(x)
    return torch.randn_like(x[:1]).expand_as(x).clone()


def _encode_target_prompt(pipe, tar_prompt, device):
    """Encode a shared target prompt (str) or a per-view list/tuple of prompts.

    Returns ``(embeds, pooled, text_ids)``.  A ``str`` reproduces the original single
    ``encode_prompt`` call exactly (backward compatible); a per-view list encodes each
    prompt and stacks the embeddings on dim 0 (one row per view).
    """
    if isinstance(tar_prompt, (list, tuple)):
        embeds, pooled, text_ids = [], [], None
        for view_prompt in tar_prompt:
            e, pe, text_ids = pipe.encode_prompt(prompt=view_prompt, prompt_2=None, device=device)
            embeds.append(e)
            pooled.append(pe)
        return torch.cat(embeds, dim=0), torch.cat(pooled, dim=0), text_ids
    return pipe.encode_prompt(prompt=tar_prompt, prompt_2=None, device=device)


def _apply_repaint(zt_edit, reference, mask):
    """RePaint-style hard conditioning: covered region tracks ``reference``, rest is free.

    ``mask`` in ``[0, 1]`` (soft/dilated at seams) blends the clean-space edit state
    toward the warped-condition latent.  A mask of all zeros returns ``zt_edit``
    unchanged (exact no-op → an unconditioned trajectory).
    """
    mask = mask.to(zt_edit.dtype)
    return mask * reference.to(zt_edit.dtype) + (1.0 - mask) * zt_edit



def scale_noise(
    scheduler,
    sample: torch.FloatTensor,
    timestep: Union[float, torch.FloatTensor],
    noise: Optional[torch.FloatTensor] = None,
) -> torch.FloatTensor:
    """
    Foward process in flow-matching

    Args:
        sample (`torch.FloatTensor`):
            The input sample.
        timestep (`int`, *optional*):
            The current timestep in the diffusion chain.

    Returns:
        `torch.FloatTensor`:
            A scaled input sample.
    """
    # if scheduler.step_index is None:
    scheduler._init_step_index(timestep)

    sigma = scheduler.sigmas[scheduler.step_index]
    sample = sigma * noise + (1.0 - sigma) * sample

    return sample


# for flux
def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.16,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu



def calc_v_sd3(pipe, src_tar_latent_model_input, src_tar_prompt_embeds, src_tar_pooled_prompt_embeds, src_guidance_scale, tar_guidance_scale, t):
    # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
    timestep = t.expand(src_tar_latent_model_input.shape[0])
    # joint_attention_kwargs = {}
    # # add timestep to joint_attention_kwargs
    # joint_attention_kwargs["timestep"] = timestep[0]
    # joint_attention_kwargs["timestep_idx"] = i


    with torch.no_grad():
        # # predict the noise for the source prompt
        noise_pred_src_tar = pipe.transformer(
            hidden_states=src_tar_latent_model_input,
            timestep=timestep,
            encoder_hidden_states=src_tar_prompt_embeds,
            pooled_projections=src_tar_pooled_prompt_embeds,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]

        # perform guidance source
        if pipe.do_classifier_free_guidance:
            src_noise_pred_uncond, src_noise_pred_text, tar_noise_pred_uncond, tar_noise_pred_text = noise_pred_src_tar.chunk(4)
            noise_pred_src = src_noise_pred_uncond + src_guidance_scale * (src_noise_pred_text - src_noise_pred_uncond)
            noise_pred_tar = tar_noise_pred_uncond + tar_guidance_scale * (tar_noise_pred_text - tar_noise_pred_uncond)

    return noise_pred_src, noise_pred_tar



def calc_v_flux(pipe, latents, prompt_embeds, pooled_prompt_embeds, guidance, text_ids, latent_image_ids, t):
    # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
    timestep = t.expand(latents.shape[0])
    # joint_attention_kwargs = {}
    # # add timestep to joint_attention_kwargs
    # joint_attention_kwargs["timestep"] = timestep[0]
    # joint_attention_kwargs["timestep_idx"] = i


    with torch.no_grad():
        # # predict the noise for the source prompt
        noise_pred = pipe.transformer(
            hidden_states=latents,
            timestep=timestep / 1000,
            guidance=guidance,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids,
            pooled_projections=pooled_prompt_embeds,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]

    return noise_pred



@torch.no_grad()
def FlowEditSD3(pipe,
    scheduler,
    x_src,
    src_prompt,
    tar_prompt,
    negative_prompt,
    T_steps: int = 50,
    n_avg: int = 1,
    src_guidance_scale: float = 3.5,
    tar_guidance_scale: float = 13.5,
    n_min: int = 0,
    n_max: int = 15,
    field_projector: Optional[FieldProjector] = None,
    shared_noise: bool = False,
    view_batch_size: Optional[int] = None,
    retain_mc_candidates: bool = False,
    state_projector: Optional[Callable[[torch.Tensor, float], torch.Tensor]] = None,):

    device = x_src.device

    timesteps, T_steps = retrieve_timesteps(scheduler, T_steps, device, timesteps=None)

    num_warmup_steps = max(len(timesteps) - T_steps * scheduler.order, 0)
    pipe._num_timesteps = len(timesteps)
    pipe._guidance_scale = src_guidance_scale
    
    # src prompts
    (
        src_prompt_embeds,
        src_negative_prompt_embeds,
        src_pooled_prompt_embeds,
        src_negative_pooled_prompt_embeds,
    ) = pipe.encode_prompt(
        prompt=src_prompt,
        prompt_2=None,
        prompt_3=None,
        negative_prompt=negative_prompt,
        do_classifier_free_guidance=pipe.do_classifier_free_guidance,
        device=device,
    )

    # tar prompts
    pipe._guidance_scale = tar_guidance_scale
    (
        tar_prompt_embeds,
        tar_negative_prompt_embeds,
        tar_pooled_prompt_embeds,
        tar_negative_pooled_prompt_embeds,
    ) = pipe.encode_prompt(
        prompt=tar_prompt,
        prompt_2=None,
        prompt_3=None,
        negative_prompt=negative_prompt,
        do_classifier_free_guidance=pipe.do_classifier_free_guidance,
        device=device,
    )

    # CFG prep
    src_tar_prompt_embeds = torch.cat([src_negative_prompt_embeds, src_prompt_embeds, tar_negative_prompt_embeds, tar_prompt_embeds], dim=0)
    src_tar_pooled_prompt_embeds = torch.cat([src_negative_pooled_prompt_embeds, src_pooled_prompt_embeds, tar_negative_pooled_prompt_embeds, tar_pooled_prompt_embeds], dim=0)
    
    # initialize our ODE Zt_edit_1=x_src
    zt_edit = x_src.clone()
    progress_by_step = _flowedit_progress(T_steps, n_min, n_max)

    for i, t in tqdm(enumerate(timesteps)):
        
        if T_steps - i > n_max:
            continue
        
        t_i = t/1000
        if i+1 < len(timesteps): 
            t_im1 = (timesteps[i+1])/1000
        else:
            t_im1 = torch.zeros_like(t_i).to(t_i.device)
        
        if T_steps - i > n_min:

            # Calculate the average of the V predictions
            V_delta_avg = torch.zeros_like(x_src)
            candidate_fields = [] if retain_mc_candidates else None
            for k in range(n_avg):

                fwd_noise = _randn_like_views(x_src, shared_noise)
                
                zt_src = (1-t_i)*x_src + (t_i)*fwd_noise

                zt_tar = zt_edit + zt_src - x_src

                batch_size = view_batch_size or x_src.shape[0]
                for start in range(0, x_src.shape[0], batch_size):
                    stop = min(start + batch_size, x_src.shape[0])
                    src_chunk, tar_chunk = zt_src[start:stop], zt_tar[start:stop]
                    chunk_views = stop - start
                    latent_input = torch.cat([src_chunk, src_chunk, tar_chunk, tar_chunk])
                    prompt_input = src_tar_prompt_embeds.repeat_interleave(chunk_views, dim=0)
                    pooled_input = src_tar_pooled_prompt_embeds.repeat_interleave(chunk_views, dim=0)
                    Vt_src, Vt_tar = calc_v_sd3(
                        pipe, latent_input, prompt_input, pooled_input,
                        src_guidance_scale, tar_guidance_scale, t,
                    )
                    delta = Vt_tar - Vt_src
                    V_delta_avg[start:stop] += delta / n_avg
                    if candidate_fields is not None:
                        if start == 0:
                            candidate_fields.append(torch.empty_like(x_src))
                        candidate_fields[-1][start:stop] = delta

            if field_projector is not None:
                if candidate_fields is None:
                    V_delta_avg = field_projector(V_delta_avg, progress_by_step[i])
                else:
                    V_delta_avg = field_projector(
                        V_delta_avg, progress_by_step[i], torch.stack(candidate_fields)
                    )

            # propagate direct ODE
            zt_edit = zt_edit.to(torch.float32)

            zt_edit = zt_edit + (t_im1 - t_i) * V_delta_avg

            zt_edit = zt_edit.to(V_delta_avg.dtype)

            # Canonical state-space consensus on the accumulated displacement D = z_k - z_0.
            if state_projector is not None:
                z0 = x_src.to(torch.float32)
                displacement = zt_edit.to(torch.float32) - z0
                displacement = state_projector(displacement, progress_by_step[i])
                zt_edit = (z0 + displacement).to(V_delta_avg.dtype)

        else: # i >= T_steps-n_min # regular sampling for last n_min steps

            if i == T_steps-n_min:
                # initialize SDEDIT-style generation phase
                fwd_noise = _randn_like_views(x_src, shared_noise)
                xt_src = scale_noise(scheduler, x_src, t, noise=fwd_noise)
                xt_tar = zt_edit + xt_src - x_src
                
            Vt_tar = torch.empty_like(xt_tar)
            batch_size = view_batch_size or x_src.shape[0]
            for start in range(0, x_src.shape[0], batch_size):
                stop = min(start + batch_size, x_src.shape[0])
                chunk = xt_tar[start:stop]
                chunk_views = stop - start
                latent_input = torch.cat([chunk, chunk, chunk, chunk])
                prompt_input = src_tar_prompt_embeds.repeat_interleave(chunk_views, dim=0)
                pooled_input = src_tar_pooled_prompt_embeds.repeat_interleave(chunk_views, dim=0)
                _, Vt_tar[start:stop] = calc_v_sd3(
                    pipe, latent_input, prompt_input, pooled_input,
                    src_guidance_scale, tar_guidance_scale, t,
                )

            xt_tar = xt_tar.to(torch.float32)

            prev_sample = xt_tar + (t_im1 - t_i) * (Vt_tar)

            prev_sample = prev_sample.to(Vt_tar.dtype)

            xt_tar = prev_sample
        
    return zt_edit if n_min == 0 else xt_tar



@torch.no_grad()
def FlowEditFLUX(pipe,
    scheduler,
    x_src,
    src_prompt,
    tar_prompt,
    negative_prompt,
    T_steps: int = 28,
    n_avg: int = 1,
    src_guidance_scale: float = 1.5,
    tar_guidance_scale: float = 5.5,
    n_min: int = 0,
    n_max: int = 24,
    field_projector: Optional[FieldProjector] = None,
    shared_noise: bool = False,
    view_batch_size: Optional[int] = None,
    semantic_controller=None,
    target_guidance_schedule: Optional[Callable[[float], float]] = None,
    retain_mc_candidates: bool = False,
    state_projector: Optional[Callable[[torch.Tensor, float], torch.Tensor]] = None,
    commit_index: Optional[int] = None,
    resume: Optional[dict] = None,
    repaint: Optional[dict] = None,
    warped_noise=None,
    endpoint_guidance_fn: Optional[Callable] = None,
    step_probe: Optional[Callable] = None,
    phase_lock: Optional[Callable] = None,
    state_filter: Optional[Callable] = None,):

    device = x_src.device
    orig_height, orig_width = x_src.shape[2]*pipe.vae_scale_factor//2, x_src.shape[3]*pipe.vae_scale_factor//2
    num_channels_latents = pipe.transformer.config.in_channels // 4

    pipe.check_inputs(
        prompt=src_prompt,
        prompt_2=None,
        height=orig_height,
        width=orig_width,
        callback_on_step_end_tensor_inputs=None,
        max_sequence_length=512,
    )

    x_src, latent_src_image_ids = pipe.prepare_latents(batch_size= x_src.shape[0], num_channels_latents=num_channels_latents, height=orig_height, width=orig_width, dtype=x_src.dtype, device=x_src.device, generator=None,latents=x_src)
    x_src_packed = pipe._pack_latents(x_src, x_src.shape[0], num_channels_latents, x_src.shape[2], x_src.shape[3])
    latent_tar_image_ids = latent_src_image_ids
    latent_h, latent_w = x_src.shape[2], x_src.shape[3]

    def _draw_forward_noise():
        # N0 (plan §3i): geometry-consistent warped noise replaces the shared CRN draw
        # per active step / MC sample. Sampled in the spatial latent domain, then packed.
        if warped_noise is not None and getattr(warped_noise, "enabled", False):
            spatial = warped_noise.sample_spatial(num_channels_latents, device, x_src_packed.dtype)
            return pipe._pack_latents(spatial, spatial.shape[0], num_channels_latents, latent_h, latent_w)
        return _randn_like_views(x_src_packed, shared_noise)

    # 5. Prepare timesteps
    sigmas = np.linspace(1.0, 1 / T_steps, T_steps)
    image_seq_len = x_src_packed.shape[1]
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.base_image_seq_len,
        scheduler.config.max_image_seq_len,
        scheduler.config.base_shift,
        scheduler.config.max_shift,
    )
    timesteps, T_steps = retrieve_timesteps(
        scheduler,
        T_steps,
        device,
        timesteps=None,
        sigmas=sigmas,
        mu=mu,
        )
    
    num_warmup_steps = max(len(timesteps) - T_steps * pipe.scheduler.order, 0)
    pipe._num_timesteps = len(timesteps)

    
    # src prompts
    (
        src_prompt_embeds,
        src_pooled_prompt_embeds,
        src_text_ids,

    ) = pipe.encode_prompt(
        prompt=src_prompt,
        prompt_2=None,
        device=device,
    )

    # tar prompts (shared string, or a per-view list of prompts -> encode each, stack)
    pipe._guidance_scale = tar_guidance_scale
    tar_prompt_embeds, tar_pooled_prompt_embeds, tar_text_ids = _encode_target_prompt(
        pipe, tar_prompt, device
    )

    if x_src_packed.shape[0] > 1:
        src_prompt_embeds = src_prompt_embeds.expand(x_src_packed.shape[0], -1, -1)
        src_pooled_prompt_embeds = src_pooled_prompt_embeds.expand(x_src_packed.shape[0], -1)
        if src_text_ids.shape[0] == 1:
            src_text_ids = src_text_ids.expand(x_src_packed.shape[0], -1, -1)
        # A single shared target prompt expands to all views (old behavior, bit-identical);
        # a per-view list is already stacked and must match the view count.
        if tar_prompt_embeds.shape[0] == 1:
            tar_prompt_embeds = tar_prompt_embeds.expand(x_src_packed.shape[0], -1, -1)
            tar_pooled_prompt_embeds = tar_pooled_prompt_embeds.expand(x_src_packed.shape[0], -1)
            tar_text_ids = tar_text_ids.expand(x_src_packed.shape[0], -1, -1)
        elif tar_prompt_embeds.shape[0] != x_src_packed.shape[0]:
            raise ValueError(
                f"per-view target prompts ({tar_prompt_embeds.shape[0]}) must match "
                f"the number of views ({x_src_packed.shape[0]})"
            )

    # handle guidance
    if pipe.transformer.config.guidance_embeds:
        src_guidance = torch.tensor([src_guidance_scale], device=device)
        src_guidance = src_guidance.expand(x_src_packed.shape[0])
        tar_guidance = torch.tensor([tar_guidance_scale], device=device)
        tar_guidance = tar_guidance.expand(x_src_packed.shape[0])
    else:
        src_guidance = None
        tar_guidance = None

    # initialize our ODE Zt_edit_1=x_src
    zt_edit = x_src_packed.clone()
    progress_by_step = _flowedit_progress(T_steps, n_min, n_max)

    # Stage C best-of-K: resume a checkpointed trajectory (winner) deterministically.
    if resume is not None:
        zt_edit = resume["zt_edit"].to(zt_edit.device, zt_edit.dtype)
        torch.set_rng_state(resume["cpu_rng"])
        if resume.get("cuda_rng") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(resume["cuda_rng"], device)

    for i, t in tqdm(enumerate(timesteps)):

        if T_steps - i > n_max:
            continue

        # best-of-K: skip already-computed pre-commitment steps on resume (no RNG draw).
        if resume is not None and i < resume["next_index"]:
            continue

        scheduler._init_step_index(t)
        t_i = scheduler.sigmas[scheduler.step_index]
        if i < len(timesteps):
            t_im1 = scheduler.sigmas[scheduler.step_index + 1]
        else:
            t_im1 = t_i
        
        if T_steps - i > n_min:

            # Calculate the average of the V predictions
            V_delta_avg = torch.zeros_like(x_src_packed)
            candidate_fields = [] if retain_mc_candidates else None

            for k in range(n_avg):
                                    

                fwd_noise = _draw_forward_noise()
                
                zt_src = (1-t_i)*x_src_packed + (t_i)*fwd_noise

                zt_tar = zt_edit + zt_src - x_src_packed

                batch_size = view_batch_size or x_src_packed.shape[0]
                semantic_active = False
                if semantic_controller is not None:
                    semantic_active = semantic_controller.begin_step(progress_by_step[i])
                    semantic_controller.disable()
                    if semantic_active and batch_size != 1:
                        raise ValueError("Anchor K/V requires mv_view_batch_size=1")
                tar_guidance_step = tar_guidance
                if tar_guidance is not None and target_guidance_schedule is not None:
                    tar_guidance_step = torch.full_like(
                        tar_guidance, target_guidance_schedule(progress_by_step[i])
                    )

                source_velocity = torch.empty_like(x_src_packed)
                for start in range(0, x_src_packed.shape[0], batch_size):
                    stop = min(start + batch_size, x_src_packed.shape[0])
                    source_velocity[start:stop] = calc_v_flux(
                        pipe,
                        latents=zt_src[start:stop],
                        prompt_embeds=src_prompt_embeds[start:stop],
                        pooled_prompt_embeds=src_pooled_prompt_embeds[start:stop],
                        guidance=None if src_guidance is None else src_guidance[start:stop],
                        text_ids=src_text_ids[start:stop] if src_text_ids.ndim == 3 else src_text_ids,
                        latent_image_ids=(
                            latent_src_image_ids[start:stop]
                            if latent_src_image_ids.ndim == 3
                            else latent_src_image_ids
                        ),
                        t=t,
                    )

                target_velocity = torch.empty_like(x_src_packed)
                if semantic_active:
                    order = [semantic_controller.anchor_view] + [
                        view for view in range(x_src_packed.shape[0])
                        if view != semantic_controller.anchor_view
                    ]
                    for position, view in enumerate(order):
                        semantic_controller.capture() if position == 0 else semantic_controller.apply()
                        target_velocity[view : view + 1] = calc_v_flux(
                            pipe,
                            latents=zt_tar[view : view + 1],
                            prompt_embeds=tar_prompt_embeds[view : view + 1],
                            pooled_prompt_embeds=tar_pooled_prompt_embeds[view : view + 1],
                            guidance=(
                                None
                                if tar_guidance_step is None
                                else tar_guidance_step[view : view + 1]
                            ),
                            text_ids=tar_text_ids,
                            latent_image_ids=(
                                latent_tar_image_ids[view : view + 1]
                                if latent_tar_image_ids.ndim == 3
                                else latent_tar_image_ids
                            ),
                            t=t,
                        )
                    semantic_controller.disable()
                else:
                    for start in range(0, x_src_packed.shape[0], batch_size):
                        stop = min(start + batch_size, x_src_packed.shape[0])
                        target_velocity[start:stop] = calc_v_flux(
                            pipe,
                            latents=zt_tar[start:stop],
                            prompt_embeds=tar_prompt_embeds[start:stop],
                            pooled_prompt_embeds=tar_pooled_prompt_embeds[start:stop],
                            guidance=(
                                None
                                if tar_guidance_step is None
                                else tar_guidance_step[start:stop]
                            ),
                            text_ids=tar_text_ids[start:stop] if tar_text_ids.ndim == 3 else tar_text_ids,
                            latent_image_ids=(
                                latent_tar_image_ids[start:stop]
                                if latent_tar_image_ids.ndim == 3
                                else latent_tar_image_ids
                            ),
                            t=t,
                        )
                if endpoint_guidance_fn is not None:
                    target_velocity = endpoint_guidance_fn(
                        pipe,
                        zt_tar,
                        target_velocity,
                        t_i,
                        progress_by_step[i]
                    )
                delta = target_velocity - source_velocity
                V_delta_avg += delta / n_avg
                if candidate_fields is not None:
                    candidate_fields.append(delta)

            if field_projector is not None:
                spatial_field = pipe._unpack_latents(
                    V_delta_avg, orig_height, orig_width, pipe.vae_scale_factor
                )
                if candidate_fields is None:
                    spatial_field = field_projector(spatial_field, progress_by_step[i])
                else:
                    packed_candidates = torch.stack(candidate_fields)
                    candidate_shape = packed_candidates.shape
                    spatial_candidates = pipe._unpack_latents(
                        packed_candidates.flatten(0, 1),
                        orig_height,
                        orig_width,
                        pipe.vae_scale_factor,
                    ).reshape(candidate_shape[0], candidate_shape[1], -1, spatial_field.shape[-2], spatial_field.shape[-1])
                    spatial_field = field_projector(
                        spatial_field, progress_by_step[i], spatial_candidates
                    )
                V_delta_avg = pipe._pack_latents(
                    spatial_field,
                    spatial_field.shape[0],
                    spatial_field.shape[1],
                    spatial_field.shape[2],
                    spatial_field.shape[3],
                )

            # Parameter-free geometry lock: project the editing velocity onto the phase-
            # aligned (appearance) subspace of the pre-update latent per Fourier mode,
            # removing the quadrature (structure-translating) component that causes pose /
            # layout drift. No radius knob.
            if phase_lock is not None:
                lat_spatial = pipe._unpack_latents(zt_edit, orig_height, orig_width, pipe.vae_scale_factor)
                vel_spatial = pipe._unpack_latents(V_delta_avg, orig_height, orig_width, pipe.vae_scale_factor)
                vel_spatial = phase_lock(vel_spatial, lat_spatial, progress_by_step[i])
                V_delta_avg = pipe._pack_latents(
                    vel_spatial, vel_spatial.shape[0], vel_spatial.shape[1],
                    vel_spatial.shape[2], vel_spatial.shape[3],
                )

            # Inert diagnostic hook: inspect the pre-update edit-state latent and the
            # editing velocity (target-source) that is about to be applied. No-op when
            # step_probe is None, so trajectories are bit-identical.
            if step_probe is not None:
                step_probe(
                    i=i,
                    progress=progress_by_step[i],
                    sigma=float(t_i),
                    latent=pipe._unpack_latents(zt_edit, orig_height, orig_width, pipe.vae_scale_factor),
                    velocity=pipe._unpack_latents(V_delta_avg, orig_height, orig_width, pipe.vae_scale_factor),
                )

            # propagate direct ODE
            zt_edit = zt_edit.to(torch.float32)

            zt_edit = zt_edit + (t_im1 - t_i) * V_delta_avg

            zt_edit = zt_edit.to(V_delta_avg.dtype)

            # Canonical state-space consensus: correct the accumulated displacement
            # D = z_k - z_0 AFTER the Euler update (not the instantaneous velocity).
            if state_projector is not None:
                z0 = x_src_packed.to(torch.float32)
                displacement = zt_edit.to(torch.float32) - z0
                spatial_displacement = pipe._unpack_latents(
                    displacement, orig_height, orig_width, pipe.vae_scale_factor
                )
                spatial_displacement = state_projector(spatial_displacement, progress_by_step[i])
                displacement = pipe._pack_latents(
                    spatial_displacement,
                    spatial_displacement.shape[0],
                    spatial_displacement.shape[1],
                    spatial_displacement.shape[2],
                    spatial_displacement.shape[3],
                )
                zt_edit = (z0 + displacement).to(V_delta_avg.dtype)

            # B5 sequential completion: RePaint-style hard conditioning of the covered
            # region on the warped-lion condition (clean-space; free elsewhere).
            if repaint is not None:
                zt_edit = _apply_repaint(zt_edit, repaint["latent"], repaint["mask"])

            # DTCWPT phase-lock (plan §3n): freeze the edit state's coarse structure phase to
            # the source per local oriented subband (locks per-cell pose + grid layout);
            # magnitude and the finest octave stay free. state_filter(appearance, structure, progress).
            if state_filter is not None:
                edit_spatial = pipe._unpack_latents(zt_edit, orig_height, orig_width, pipe.vae_scale_factor)
                src_spatial = pipe._unpack_latents(x_src_packed, orig_height, orig_width, pipe.vae_scale_factor)
                vel_spatial = pipe._unpack_latents(V_delta_avg, orig_height, orig_width, pipe.vae_scale_factor)
                edit_spatial = state_filter(edit_spatial, src_spatial, vel_spatial, progress_by_step[i])
                zt_edit = pipe._pack_latents(
                    edit_spatial, edit_spatial.shape[0], edit_spatial.shape[1],
                    edit_spatial.shape[2], edit_spatial.shape[3],
                ).to(V_delta_avg.dtype)

            # best-of-K commitment checkpoint: stop and return deterministic state.
            if commit_index is not None and i == commit_index:
                return {
                    "zt_edit": zt_edit.detach().clone(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    "next_index": i + 1,
                    "unpacked": pipe._unpack_latents(
                        zt_edit, orig_height, orig_width, pipe.vae_scale_factor
                    ),
                }

        else: # i >= T_steps-n_min # regular sampling last n_min steps

            if i == T_steps-n_min:
                # initialize SDEDIT-style generation phase
                fwd_noise = _draw_forward_noise()
                xt_src = scale_noise(scheduler, x_src_packed, t, noise=fwd_noise)
                xt_tar = zt_edit + xt_src - x_src_packed
                
            Vt_tar = torch.empty_like(xt_tar)
            batch_size = view_batch_size or x_src_packed.shape[0]
            for start in range(0, x_src_packed.shape[0], batch_size):
                stop = min(start + batch_size, x_src_packed.shape[0])
                Vt_tar[start:stop] = calc_v_flux(
                    pipe,
                    latents=xt_tar[start:stop],
                    prompt_embeds=tar_prompt_embeds[start:stop],
                    pooled_prompt_embeds=tar_pooled_prompt_embeds[start:stop],
                    guidance=None if tar_guidance is None else tar_guidance[start:stop],
                    text_ids=tar_text_ids[start:stop] if tar_text_ids.ndim == 3 else tar_text_ids,
                    latent_image_ids=(
                        latent_tar_image_ids[start:stop]
                        if latent_tar_image_ids.ndim == 3
                        else latent_tar_image_ids
                    ),
                    t=t,
                )


            xt_tar = xt_tar.to(torch.float32)

            prev_sample = xt_tar + (t_im1 - t_i) * (Vt_tar)

            prev_sample = prev_sample.to(Vt_tar.dtype)
            xt_tar = prev_sample
    out = zt_edit if n_min == 0 else xt_tar
    unpacked_out = pipe._unpack_latents(out, orig_height, orig_width, pipe.vae_scale_factor)
    return unpacked_out
