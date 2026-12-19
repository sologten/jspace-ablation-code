"""lw600 Run 19 shared operator: the logit-lens (LL) lesion. Run 4's ll_mean edit (experiments/lw600/lesion_answers.py, _ll_edit, also the
"ll" arm of Run 5) as a standalone function, so Runs 19a, 19b and 19c apply the same operation. No Modal, no import of the run modules.

The LL lesion is the Jin_k operation with the J-lens replaced by the logit lens. At every real position of every edited layer:
  1. readout z = lm.unembed(h): the final norm and the unembedding applied to the layer's residual (the plain logit lens), restricted to
     the valid lens vocabulary (ops.valid), with the intact top-10 next tokens of that position excluded (the skip rule of Jin_k);
  2. the k tokens with the highest z are selected. Their directions are the unembedding rows times the final-norm gain, normalized,
     a_v = (g * W_U[v]) / ||g * W_U[v]|| (the lens atom of jsp.lens at J = I);
  3. in-support reset toward the class mean: h <- h - P_A (h - mu). P_A is the orthogonal projection on the span of the k directions
     (jsp.interv._remove_span: least squares on the Gram matrix, i.e. the directions orthonormalized), mu the class mean of the position.
Means: as Runs 7, 9d and 15, the neutral class means of the 300 ordinary texts with both folds averaged (Run 15's MU_N; pass
mu_l = MU_N[layer], shape [2, 3, D]).

Usage inside a run (R2 = experiments/lw600/lesion_formats.py imported with Modal hidden, ops = jsp.lens.LensOps of the model and lens):
    from run19_ll_operator import ll_edits
    attn = batch.attn.bool(); cls = R2._position_classes(attn)
    exclude = jsp.exps.common.clean_top_tokens(lm, batch, 10)        # the intact top-10 next tokens, [B, T, 10]
    fo = torch.zeros(B, dtype=torch.long, device=dev)                # any fold index works when the folds of MU_N are averaged
    eds = ll_edits(ops, R2, layers, 10, attn, exclude, MU_N, cls, fo, stats=st)   # [(layer, fn)] for lm.run / lm.next_logits
st (optional dict) collects ||delta|| / ||h|| per layer, as R2._apply does for every lesion of the project.
ll_select returns the selected ids alone (for overlap diagnostics against the J selection).
"""
from __future__ import annotations


def ll_select(ops, hc, k: int, ex):
    """top-k logit-lens token ids of residuals hc [n, D] over the valid vocabulary, excluding ex [n, m] (the intact next tokens)"""
    z = ops.lm.unembed(hc)
    z[:, ~ops.valid] = float("-inf")
    if ex is not None:
        z.scatter_(1, ex, float("-inf"))
    ids = z.topk(k, dim=-1).indices
    del z
    return ids


def ll_atoms(ops, ids):
    """unit logit-lens directions of token ids [n, k] -> [n, k, D] (unembedding rows times the final-norm gain, normalized)"""
    A = ops.W[ids.reshape(-1)].float() * ops.g
    A = A / A.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return A.reshape(ids.shape[0], ids.shape[1], -1)


def ll_edit(ops, R2, layer: int, k: int, mask, exclude, mu_l, cls, fo, *, stats=None, pos_chunk: int = 512):
    """The LL lesion at one layer: Run 4's _ll_edit (same selection, atoms, projection, chunking and stats), with R2 passed in"""
    import torch
    from jsp import interv

    def fn(resid):
        if resid.shape[1] != mask.shape[1] or not bool(mask.any()):
            return resid
        dv = resid.device
        sel, h, mu = R2._gather_h_mu(resid, mask, mu_l, cls, fo)
        delta = torch.empty_like(h)
        for s in range(0, h.shape[0], pos_chunk):
            n = min(pos_chunk, h.shape[0] - s)
            hc = h[s : s + n]
            ids = ll_select(ops, hc, k, exclude.to(dv)[sel[s : s + n, 0], sel[s : s + n, 1]])
            A = ll_atoms(ops, ids)
            delta[s : s + n] = interv._remove_span(hc - mu[s : s + n], A)
        return R2._apply(resid, sel, h, delta, layer, stats)

    return fn


def ll_edits(ops, R2, layers, k: int, mask, exclude, MU, cls, fo, *, stats=None, pos_chunk: int = 512):
    """[(layer, ll_edit)] for every layer of layers, MU = {layer: class means [2, 3, D]}"""
    return [(l, ll_edit(ops, R2, l, k, mask, exclude, MU[l], cls, fo, stats=stats, pos_chunk=pos_chunk)) for l in layers]
