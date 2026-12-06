"""Spatially ordered patch features from the frozen Qwen2.5-VL vision encoder (pre-merger, 32x32 grid at 448 px).

The encoder processes patches in attention-window order and only restores raster order after the 2x2 merger. We
replicate its forward pass, keep the outputs of selected blocks, and undo the window permutation:
  units (2x2 patch groups) -> raster order via argsort(window_index); within a unit, patches are (row, col) row-major
  (Qwen2VLImageProcessor flattens patches as (h_blocks, w_blocks, merge_h, merge_w)).
`check_order` verifies the layout exactly: re-grouping the un-permuted LAST-block features and applying the model's own
merger must reproduce the official encoder output.
"""
import torch
import torch.nn.functional as F


def visual_of(vlm):
    m = vlm.model
    for path in ("model.visual", "visual", "model.vision_tower", "vision_tower"):
        o = m
        try:
            for a in path.split("."):
                o = getattr(o, a)
            return o
        except AttributeError:
            continue
    raise AttributeError("vision tower not found")


def pixel_inputs(vlm, images):
    ims = [vlm.prep_image(i) for i in images]
    enc = vlm.proc.image_processor(images=ims, return_tensors="pt")
    return enc["pixel_values"], enc.get("image_grid_thw")


@torch.no_grad()
def siglip_grid(vlm, images, layers, out_grid=32, chunk=2):
    """MedGemma/Gemma 3: outputs of SigLIP encoder blocks `layers` (== hidden_states[l + 1]; the last block includes the
    vision model's post-layernorm, as in hidden_states[-1]), captured with forward hooks
    (only the requested layers are kept), images processed `chunk` at a time. Tokens are in conv-patch raster order:
    (B, 4096, C) -> (B, 64, 64, C) -> 2x2 average pooling -> {layer: (B, 32, 32, C)} float32."""
    vis = visual_of(vlm)
    vm = getattr(vis, "vision_model", vis)
    dev = next(vis.parameters()).device; dt = next(vis.parameters()).dtype
    pv_all, _ = pixel_inputs(vlm, images)
    caps = {}
    hooks = [vm.encoder.layers[l].register_forward_hook(
        lambda m, i, o, l=l: caps.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
    out = {l: [] for l in layers}
    try:
        for k in range(0, pv_all.shape[0], chunk):
            caps.clear()
            vis(pixel_values=pv_all[k:k + chunk].to(dev, dtype=dt))
            for l in layers:
                h = caps[l]
                if l == len(vm.encoder.layers) - 1 and hasattr(vm, "post_layernorm"):
                    h = vm.post_layernorm(h)          # == hidden_states[-1] == what the multimodal projector receives
                B, N, C = h.shape; G = int(round(N ** 0.5)); assert G * G == N, N
                g = h.view(B, G, G, C).permute(0, 3, 1, 2).float()
                if G > out_grid:
                    assert G % out_grid == 0, (G, out_grid); g = F.avg_pool2d(g, G // out_grid)   # MedGemma: 64 -> 32
                elif G < out_grid:
                    g = F.interpolate(g, size=(out_grid, out_grid), mode="bilinear", align_corners=False)  # tiny test models only
                out[l].append(g.permute(0, 2, 3, 1).contiguous())
    finally:
        for h in hooks: h.remove()
    return {l: torch.cat(v, 0) for l, v in out.items()}


@torch.no_grad()
def check_order_siglip(vlm, images):
    """Exact check that SigLIP hidden_states[0] = conv patch embedding (flatten row-major) + position embedding,
    i.e. tokens are in raster order. Returns max |diff|."""
    vis = visual_of(vlm)
    vm = getattr(vis, "vision_model", vis)
    emb = vm.embeddings
    dev = next(vis.parameters()).device
    pv, _ = pixel_inputs(vlm, images)
    pv = pv.to(dev, dtype=next(vis.parameters()).dtype)
    pe = emb.patch_embedding(pv).flatten(2).transpose(1, 2)
    pos = emb.position_embedding(torch.arange(pe.shape[1], device=dev))[None]
    h0 = vis(pixel_values=pv, output_hidden_states=True).hidden_states[0]
    return float((h0 - (pe + pos)).abs().max())


@torch.no_grad()
def vit_grid(vlm, images, layers, return_official=False):
    """Returns {layer: (B, Gh, Gw, C)} pre-merger features in raster order (Gh = Gw = 32 at 448 px)."""
    if vlm.family == "gemma3":
        return siglip_grid(vlm, images, layers)
    vis = visual_of(vlm)
    dev = next(vis.parameters()).device
    pv, thw = pixel_inputs(vlm, images)
    pv = pv.to(dev, dtype=next(vis.parameters()).dtype); thw = thw.to(dev)
    h = vis.patch_embed(pv)
    rot = vis.rot_pos_emb(thw)
    window_index, cu_win = vis.get_window_index(thw)
    cu_win = torch.unique_consecutive(torch.tensor(cu_win, device=dev, dtype=torch.int32))
    L, unit = h.shape[0], vis.spatial_merge_unit
    h = h.reshape(L // unit, unit, -1)[window_index].reshape(L, -1)
    rot = rot.reshape(L // unit, unit, -1)[window_index].reshape(L, -1)
    emb = torch.cat((rot, rot), -1); pe = (emb.cos(), emb.sin())
    cu = F.pad(torch.repeat_interleave(thw[:, 1] * thw[:, 2], thw[:, 0]).cumsum(0, dtype=torch.int32), (1, 0), value=0)
    rev = torch.argsort(window_index)
    B = thw.shape[0]; Gh, Gw = int(thw[0, 1]), int(thw[0, 2])
    assert bool((thw[:, 1] == Gh).all() and (thw[:, 2] == Gw).all()), "all images must share one grid"
    out, last = {}, max(layers + [len(vis.blocks) - 1])
    for i, blk in enumerate(vis.blocks):
        h = blk(h, cu_seqlens=cu if i in vis.fullatt_block_indexes else cu_win, position_embeddings=pe)
        if i in layers or (return_official and i == len(vis.blocks) - 1):
            u = h.reshape(L // unit, unit, -1)[rev]                       # units in raster order (all images)
            g = u.reshape(B, Gh // 2, Gw // 2, 2, 2, -1).permute(0, 1, 3, 2, 4, 5).reshape(B, Gh, Gw, -1)
            if i in layers:
                out[i] = g
            if return_official and i == len(vis.blocks) - 1:
                out["_last"] = g
        if i >= last and not return_official:
            break
    if return_official:
        out["_official"] = vis.merger(h)[rev]                            # (B*Gh/2*Gw/2, D) raster tokens
    return out


@torch.no_grad()
def check_layout(vlm, images):
    """Semantic check of the within-unit patch order: per-patch mean intensity of the processor's pixel_values, mapped
    with the same (units raster, 2x2 row-major) rule, must reproduce the 32x32 average-pooled input image.
    Returns the min Pearson r over images for the assumed layout and for the transposed within-unit layout."""
    import numpy as np
    pv, thw = pixel_inputs(vlm, images)
    B, Gh, Gw = thw.shape[0], int(thw[0, 1]), int(thw[0, 2])
    m = pv.float().mean(-1).reshape(B, Gh // 2, Gw // 2, 2, 2)
    ok = m.permute(0, 1, 3, 2, 4).reshape(B, Gh, Gw)
    tr = m.permute(0, 1, 4, 2, 3).reshape(B, Gh, Gw)
    r_ok, r_tr = [], []
    for b, im in enumerate(images):
        ref = torch.tensor(np.asarray(vlm.prep_image(im).convert("L").resize((Gw * 14, Gh * 14))), dtype=torch.float32)
        ref = F.avg_pool2d(ref[None, None], 14)[0, 0].flatten()
        for g, acc in ((ok, r_ok), (tr, r_tr)):
            acc.append(float(torch.corrcoef(torch.stack([g[b].flatten(), ref]))[0, 1]))
    return min(r_ok), min(r_tr)


@torch.no_grad()
def check_order(vlm, images):
    """Max |merger(regrouped un-permuted last-block features) - official encoder output|; must be ~0."""
    vis = visual_of(vlm)
    o = vit_grid(vlm, images, [], return_official=True)
    g = o["_last"]; B, Gh, Gw, C = g.shape
    units = g.reshape(B, Gh // 2, 2, Gw // 2, 2, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, C)
    mine = vis.merger(units)
    pv, thw = pixel_inputs(vlm, images)
    ref = vis(pv.to(mine.device, dtype=next(vis.parameters()).dtype), grid_thw=thw.to(mine.device))
    return float((mine - ref).abs().max()), float((o["_official"] - ref).abs().max())
