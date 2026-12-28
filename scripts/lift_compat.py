"""Make the upstream lift (yupengtang/vesuvius-3d-ink, MIT) run on Apple MPS, which has no float64.

Three functions of ink3d_lift do float64 work on the compute device. Here the same arithmetic is done on the CPU in float64 and
the small results are moved back, so the values match the CPU path. Call patch(L) once after importing ink3d_lift as L.
The three function bodies below are adapted from ink3d_lift.py of yupengtang/vesuvius-3d-ink (commit ed4f05e),
MIT License, Copyright (c) 2026 Yupeng Tang. The full licence text is in THIRD_PARTY.md.
"""
import torch


def patch(L):
    def sheet_normals(x, sig_grad=1.0, sig_int=4.0, m7=None, mix=0.5):
        if m7 is not None:
            A = L.tensor_field(x, sig_grad, sig_int); B = L.tensor_field(m7 * 255, sig_grad, sig_int, x)
            nrm = lambda T: T / T.diagonal(dim1=-2, dim2=-1).sum(-1).flatten()[::7].float().quantile(0.75).clamp_min(1e-6)
            M = (1 - mix) * nrm(A) + mix * nrm(B)
        else:
            M = L.tensor_field(x, sig_grad, sig_int)
        tr = M.diagonal(dim1=-2, dim2=-1).sum(-1); M = M / (tr[..., None, None] + 1e-6)
        ev, vec = torch.linalg.eigh(M.cpu().double())                   # upstream: on the device unless it is the CPU
        n = vec[..., 2].float().to(x.device); ev = ev.float().to(x.device)
        conf = (ev[..., 2] - ev[..., 1]) * (tr > 0.02 * tr[tr > 0].median() if (tr > 0).any() else tr > 0)
        return n.permute(3, 0, 1, 2), conf

    def fast_mad(x, valid, nb=2048):
        N = x.shape[0]; bw = 256 / nb; dev = x.device
        idx = (x / bw).long().clamp(0, nb - 1) + nb * torch.arange(N, device=dev).view(-1, 1, 1, 1)
        h = torch.bincount(idx.flatten()[valid.flatten()], minlength=N * nb).view(N, nb).cpu().double()   # upstream: .double() on the device
        n = h.sum(1, keepdim=True); c = h.cumsum(1)

        def qt(f):
            t = f * n; i = torch.searchsorted(c, t).clamp(max=nb - 1); p = c.gather(1, i) - h.gather(1, i)
            return (i + ((t - p) / h.gather(1, i).clamp_min(1)).clamp(0, 1)) * bw
        lo, hi, med = qt(.01), qt(.99), qt(.5); d = (((torch.arange(nb) + .5) * bw)[None] - med).abs(); o = d.argsort(1)
        i = torch.searchsorted(h.gather(1, o).cumsum(1), .5 * n).clamp(max=nb - 1); mad = 1.4826 * d.gather(1, o).gather(1, i)
        lo, hi, med, mad = (t.float().view(N, 1, 1, 1).to(dev) for t in (lo, hi, med, mad))
        y = torch.where(valid, (torch.minimum(torch.maximum(x, lo), hi) - med) / mad.clamp_min(1e-3), torch.zeros_like(x))
        return y * (n.view(N, 1, 1, 1) >= 2000).to(dev)

    def frame(self, n, conf, outward):
        T = torch.einsum("azyx,bzyx,zyx->ab", n, n, conf); o = torch.tensor(outward, dtype=torch.float32, device=self.dev)
        w = torch.linalg.eigh(T.cpu().double())[1][:, 2].float().to(self.dev)          # upstream: T.double().cpu()
        w = w if (w @ o) >= 0 else -w
        z = torch.tensor([1.0, 0, 0], device=self.dev); v = -(z - (z @ w) * w); v = v / v.norm()
        u = -torch.linalg.cross(w, -v); u = -u if self.mirror else u
        return u / u.norm(), v, w

    L.sheet_normals, L.fast_mad, L.Lift.frame = sheet_normals, fast_mad, frame
    return L
