"""Unified wrapper around frozen open VLMs with a fixed 16x16 visual-token grid.

Families:
  qwen25  : Qwen/Qwen2.5-VL-7B-Instruct, lingshu-medical-mllm/Lingshu-7B (patch 14, merge 2 -> 28 px/token; 448 px input)
  qwen3   : Qwen/Qwen3-VL-8B-Instruct (patch 16, merge 2 -> 32 px/token; 512 px input)
  internvl: OpenGVLab/InternVL3_5-8B-HF (448 px single tile, pixel-shuffle -> 16x16 tokens)
Every family yields G x G = 16 x 16 image tokens in raster order (row-major, top-left first).
"""
import torch
from PIL import Image

MODELS = {
    "qwen25vl7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "qwen25"),
    "lingshu7b": ("lingshu-medical-mllm/Lingshu-7B", "qwen25"),
    "qwen3vl8b": ("Qwen/Qwen3-VL-8B-Instruct", "qwen3"),
    "qwen3vl4b": ("Qwen/Qwen3-VL-4B-Instruct", "qwen3"),
    "qwen25vl3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "qwen25"),
    "internvl35_8b": ("OpenGVLab/InternVL3_5-8B-HF", "internvl"),
    "medgemma4b": ("google/medgemma-4b-it", "gemma3"),
}
GRID = 16


class VLM:
    def __init__(self, key, dtype=torch.float16, device_map="auto", max_memory=None, quant4=False):
        from transformers import AutoProcessor
        self.key = key
        self.repo, self.family = MODELS[key] if key in MODELS else key.rsplit(":", 1)
        self.dtype = dtype
        kw = dict(torch_dtype=dtype, device_map=device_map)
        if max_memory:
            kw["max_memory"] = max_memory
        if quant4:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=dtype)
        if self.family == "qwen25":
            from transformers import Qwen2_5_VLForConditionalGeneration as M
            self.px = 448
            self.proc = AutoProcessor.from_pretrained(self.repo, min_pixels=self.px * self.px, max_pixels=self.px * self.px)
        elif self.family == "qwen3":
            from transformers import Qwen3VLForConditionalGeneration as M
            self.px = 512
            self.proc = AutoProcessor.from_pretrained(self.repo)
            ip = self.proc.image_processor
            try:
                ip.size = {"shortest_edge": self.px * self.px, "longest_edge": self.px * self.px}
            except Exception:
                pass
        elif self.family == "gemma3":       # MedGemma: SigLIP 896 px (64x64 patches) -> 256 pooled tokens, Gemma 3 decoder
            from transformers import AutoModelForImageTextToText as M
            self.proc = AutoProcessor.from_pretrained(self.repo)
            self.px = int(self.proc.image_processor.size["height"])        # 896 for MedGemma
        else:
            from transformers import AutoModelForImageTextToText as M
            self.px = 448
            self.proc = AutoProcessor.from_pretrained(self.repo)
        self.model = M.from_pretrained(self.repo, **kw).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.image_token_id = self._image_token_id()
        self.digit_ids = [self.tok.encode(d, add_special_tokens=False)[0] for d in ("0", "1")]

    # ---------- helpers ----------
    def _image_token_id(self):
        cfg = self.model.config
        for k in ("image_token_id", "image_token_index"):
            if getattr(cfg, k, None) is not None:
                return getattr(cfg, k)
        return self.tok.convert_tokens_to_ids("<IMG_CONTEXT>")

    @property
    def lm(self):
        m = self.model
        for path in ("model.language_model", "language_model", "model.model"):
            o = m
            ok = True
            for a in path.split("."):
                if hasattr(o, a):
                    o = getattr(o, a)
                else:
                    ok = False
                    break
            if ok:
                return o
        raise AttributeError("language model not found")

    @property
    def embed(self):
        return self.model.get_input_embeddings()

    @property
    def hidden_size(self):
        c = self.model.config
        return getattr(c, "text_config", c).hidden_size

    def prep_image(self, img):
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        return img.convert("RGB").resize((self.px, self.px), Image.BILINEAR)

    def chat_text(self, prompt, system=None, assistant_prefix="", image_first=True):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
        parts = [{"type": "image"}, {"type": "text", "text": prompt}]
        msgs.append({"role": "user", "content": parts if image_first else parts[::-1]})
        t = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return t + assistant_prefix

    def batch(self, images, prompts, system=None, assistant_prefix="", image_first=True):
        texts = [self.chat_text(p, system, assistant_prefix, image_first) for p in prompts]
        ims = [self.prep_image(i) for i in images]
        kw = {}
        if self.family == "internvl":
            kw = dict(images_kwargs=dict(crop_to_patches=False))
        if self.family == "gemma3":
            ims = [[i] for i in ims]                       # Gemma 3 processor: one image list per sample
        enc = self.proc(text=texts, images=ims, return_tensors="pt", padding=True, **kw)
        n_img = (enc["input_ids"] == self.image_token_id).sum(1)
        assert bool((n_img == GRID * GRID).all()), f"image tokens {n_img.tolist()} != {GRID * GRID}"
        return enc

    def to_dev(self, enc):
        dev = self.embed.weight.device
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in enc.items()}

    @torch.no_grad()
    def answer01(self, images, prompts, gen_tokens=0, system=None, image_first=True):
        """Returns p1 = P('1')/(P('0')+P('1')) at the first answer position, and optional greedy text."""
        enc = self.to_dev(self.batch(images, prompts, system, image_first=image_first))
        out = self.model(**enc, use_cache=gen_tokens > 0)
        logits = out.logits[:, -1, :].float()
        l01 = logits[:, self.digit_ids]
        p1 = torch.softmax(l01, -1)[:, 1].cpu()
        mass = torch.softmax(logits, -1)[:, self.digit_ids].sum(-1).cpu()
        texts = None
        if gen_tokens > 0:
            g = self.model.generate(**enc, max_new_tokens=gen_tokens, do_sample=False)
            texts = self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return p1, mass, texts

    # ---------- prefix / suffix machinery for evidence-token injection ----------
    def split_texts(self, prompts, system=None, image_first=True):
        """Chat text split right after the user prompt: prefix (image + prompt), suffix (end-of-turn + assistant header)."""
        pre, suf = [], []
        for p in prompts:
            t = self.chat_text(p, system, image_first=image_first)
            i = t.rindex(p) + len(p)
            pre.append(t[:i]); suf.append(t[i:])
        assert len(set(suf)) == 1, "suffix must be identical across the batch"
        return pre, suf[0]

    def _positions(self, enc):
        """Prefix position ids and per-sample continuation offset."""
        ids, am = enc["input_ids"], enc["attention_mask"]
        if self.family in ("qwen25", "qwen3"):
            kw = dict(input_ids=ids, image_grid_thw=enc.get("image_grid_thw"), attention_mask=am)
            pos, delta = self.model.model.get_rope_index(**kw)
            nxt = pos.max(0).values.max(-1).values + 1          # (B,) next text position per sample
            return pos, nxt
        pos = (am.long().cumsum(-1) - 1).clamp_min(0)
        return pos, pos.max(-1).values + 1

    @torch.no_grad()
    def prefix(self, images, prompts, lv=0, lq=16, system=None):
        """Runs the frozen VLM over [image, prompt]. Returns cache, masks, V (B,256,D) at layer lv, Q (B,T,D) at layer lq."""
        pre, suf = self.split_texts(prompts, system)
        ims = [self.prep_image(i) for i in images]
        kw = dict(images_kwargs=dict(crop_to_patches=False)) if self.family == "internvl" else {}
        if self.family == "gemma3":
            return self._prefix_full(ims, pre, suf, lv, lq)
        enc = self.proc(text=pre, images=ims, return_tensors="pt", padding=True, **kw)
        enc = self.to_dev(enc)
        pos, nxt = self._positions(enc)
        out = self.model(**enc, position_ids=pos, use_cache=True, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        ids = enc["input_ids"]
        img_mask = ids == self.image_token_id
        B = ids.shape[0]
        V = hs[lv][img_mask].view(B, GRID * GRID, -1)
        # question tokens = everything after the last image token (non-pad)
        last_img = (img_mask.long() * torch.arange(ids.shape[1], device=ids.device)).max(-1).values
        ar = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        qmask = (ar > last_img.unsqueeze(1)) & enc["attention_mask"].bool()
        T = int(qmask.sum(-1).max())
        Qh = hs[lq]
        Q = torch.zeros(B, T, Qh.shape[-1], dtype=Qh.dtype, device=Qh.device)
        qm = torch.zeros(B, T, dtype=torch.bool, device=Qh.device)
        for b in range(B):
            v = Qh[b][qmask[b]]
            Q[b, :len(v)] = v; qm[b, :len(v)] = True
        suf_ids = self.tok(suf, add_special_tokens=False, return_tensors="pt")["input_ids"].to(ids.device)
        return dict(cache=out.past_key_values, am=enc["attention_mask"], nxt=nxt, V=V, Q=Q, qmask=qm,
                    suf_ids=suf_ids.expand(B, -1), last_logits=out.logits[:, -1].float())

    @torch.no_grad()
    def _prefix_full(self, ims, pre, suf, lv, lq):
        """Gemma 3 (sliding-window + global attention): one full forward over [image, prompt, assistant header] instead of
        prefix-cache continuation. Q = question tokens (after the last image token, before the suffix); the answer logits
        are those at the last position, identical to what prefix + suffix_logits(ev=None) computes for the other families."""
        enc = self.to_dev(self.proc(text=[p + suf for p in pre], images=[[i] for i in ims], return_tensors="pt", padding=True))
        ids, am = enc["input_ids"], enc["attention_mask"]
        n_img = (ids == self.image_token_id).sum(1)
        assert bool((n_img == GRID * GRID).all()), f"image tokens {n_img.tolist()} != {GRID * GRID}"
        pos = (am.long().cumsum(-1) - 1).clamp_min(0)
        out = self.model(**enc, position_ids=pos, use_cache=False, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        B, L = ids.shape
        img_mask = ids == self.image_token_id
        V = hs[lv][img_mask].view(B, GRID * GRID, -1)
        n_suf = len(self.tok(suf, add_special_tokens=False)["input_ids"])
        ar = torch.arange(L, device=ids.device).unsqueeze(0)
        last_img = (img_mask.long() * ar).max(-1).values
        qmask = (ar > last_img.unsqueeze(1)) & (ar < L - n_suf) & am.bool()
        T = int(qmask.sum(-1).max())
        Qh = hs[lq]
        Q = torch.zeros(B, T, Qh.shape[-1], dtype=Qh.dtype, device=Qh.device)
        qm = torch.zeros(B, T, dtype=torch.bool, device=Qh.device)
        for b in range(B):
            v = Qh[b][qmask[b]]
            Q[b, :len(v)] = v; qm[b, :len(v)] = True
        return dict(cache=None, am=am, nxt=None, V=V, Q=Q, qmask=qm, suf_ids=None, last_logits=out.logits[:, -1].float())

    def suffix_logits(self, P, ev=None):
        """Forward [evidence tokens (optional), suffix tokens] on top of the prefix cache; returns logits at the last position.
        The cache is copied so the same prefix can be reused."""
        import copy
        if P.get("cache") is None:                     # full-forward families (gemma3): no evidence injection supported
            assert ev is None, "evidence injection is not supported for full-forward families"
            return P["last_logits"]
        emb = self.embed(P["suf_ids"])
        if ev is not None:
            emb = torch.cat([ev.to(emb.dtype).to(emb.device), emb], 1)
        B, L = emb.shape[:2]
        am = torch.cat([P["am"], torch.ones(B, L, dtype=P["am"].dtype, device=P["am"].device)], 1)
        pos = P["nxt"].unsqueeze(1) + torch.arange(L, device=emb.device).unsqueeze(0)
        if self.family in ("qwen25", "qwen3"):
            pos = pos.unsqueeze(0).expand(3, -1, -1)
        cache = copy.copy(P["cache"]) if False else P["cache"]
        Pn = P["am"].shape[1]
        out = self.lm(inputs_embeds=emb, attention_mask=am, position_ids=pos, past_key_values=cache, use_cache=True,
                      cache_position=torch.arange(Pn, Pn + L, device=emb.device), return_dict=True)
        h = out.last_hidden_state[:, -1]
        logits = self.model.lm_head(h) if hasattr(self.model, "lm_head") else self.model.get_output_embeddings()(h)
        return logits.float()

    def crop_cache(self, P):
        """Remove suffix entries appended to the cache by suffix_logits (DynamicCache.crop)."""
        P["cache"].crop(P["am"].shape[1])
