"""Re-profile the PBAS inference graph (official cqylunlun/PBAS forward path) on this Mac.

Faithful to official code: forward hooks on the selected stages, the backbone
forward is NOT truncated (official ForwardHook never raises), 3x3 patchify,
bilinear alignment to the first listed layer's grid, MeanMapper -> D_pre,
Aggregator -> D, 1-layer projection, 2-layer discriminator (Linear-BN-LReLU,
Linear(no bias)-Sigmoid), image score = max over patches; mask = bilinear
upsample to 288 + Gaussian filter sigma=4.
Weights are random for heads (timing / MAC count do not depend on values).
"""
import json, sys, time, statistics as st
import numpy as np, torch, torch.nn.functional as F, timm, torchvision
from scipy import ndimage
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "pbas"))
from common import NetworkFeatureAggregator, Preprocessing, Aggregator
from model import Discriminator, Projection, PatchMaker
from fvcore.nn import FlopCountAnalysis

CFGS = [  # name, builder, layers(official syntax), D_pre=D_target
    ("WideResNet-50", lambda: torchvision.models.wide_resnet50_2(), ["layer2", "layer3"], 1536),
    ("ResNet-18", lambda: torchvision.models.resnet18(), ["layer2", "layer3"], 384),
    ("ResNet-34", lambda: torchvision.models.resnet34(), ["layer2", "layer3"], 384),
    ("MnasNet-A1", lambda: timm.create_model("semnasnet_100"), ["3.blocks", "4.blocks", "5.blocks"], 896),
    ("EfficientNet-B1", lambda: timm.create_model("tf_efficientnet_b1"), ["blocks"], 896),
    ("EfficientNet-B3", lambda: timm.create_model("tf_efficientnet_b3"), ["3.blocks", "3.blocks", "4.blocks", "5.blocks", "6.blocks"], 896),
]


class PBASInfer(torch.nn.Module):
    def __init__(self, backbone, layers, D, device):
        super().__init__()
        self.layers = layers
        self.fa = NetworkFeatureAggregator(backbone, layers, device)
        dims = self.fa.feature_dimensions((3, 288, 288))
        self.pre = Preprocessing(dims, D)
        self.agg = Aggregator(D)
        self.proj = Projection(D, D, 1)
        self.dsc = Discriminator(D, n_layers=2, hidden=1024)
        self.pm = PatchMaker(3, stride=1)
        self.eval()

    def embed(self, x):
        feats = self.fa(x)
        feats = [feats[l] for l in self.layers]
        feats = [self.pm.patchify(f, return_spatial_info=True) for f in feats]
        shapes = [f[1] for f in feats]; pf = [f[0] for f in feats]; ref = shapes[0]
        for i in range(1, len(pf)):
            f = pf[i]; pd = shapes[i]
            f = f.reshape(f.shape[0], pd[0], pd[1], *f.shape[2:]).permute(0, 3, 4, 5, 1, 2)
            base = f.shape
            f = f.reshape(-1, *f.shape[-2:])
            f = F.interpolate(f.unsqueeze(1), size=(ref[0], ref[1]), mode="bilinear", align_corners=False).squeeze(1)
            f = f.reshape(*base[:-2], ref[0], ref[1]).permute(0, 4, 5, 1, 2, 3)
            pf[i] = f.reshape(len(f), -1, *f.shape[-3:])
        pf = [p.reshape(-1, *p.shape[-3:]) for p in pf]
        return self.agg(self.pre(pf)), ref

    def forward(self, x):
        z, ref = self.embed(x)
        s = self.dsc(self.proj(z))
        s = s.reshape(x.shape[0], ref[0], ref[1])
        return s.flatten(1).max(1).values, s


def sync(dev):
    if dev == "mps": torch.mps.synchronize()


def postprocess(s):
    m = F.interpolate(s.unsqueeze(1), size=(288, 288), mode="bilinear", align_corners=False).squeeze(1).cpu().numpy()
    return [ndimage.gaussian_filter(a, sigma=4) for a in m]


def preprocess(raw):  # raw uint8 HxWx3 (simulated camera frame 1024x1024)
    t = torch.from_numpy(raw).permute(2, 0, 1).float().div(255).unsqueeze(0)
    t = F.interpolate(t, size=(288, 288), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (t - mean) / std


def time_it(fn, dev, warm, reps):
    for _ in range(warm): fn()
    sync(dev); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(dev); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return dict(median=st.median(ts), mean=st.mean(ts), p95=ts[int(0.95 * len(ts)) - 1], p99=ts[int(0.99 * len(ts)) - 1], min=ts[0], n=reps)


def main():
    out = {}
    torch.manual_seed(0)
    rng = np.random.default_rng(0); raw = rng.integers(0, 255, (1024, 1024, 3), dtype=np.uint8)
    threads = torch.get_num_threads()
    for name, build, layers, D in CFGS:
        rec = {"layers": layers, "D": D}
        bb = build()
        rec["backbone_params_M"] = sum(p.numel() for p in bb.parameters()) / 1e6
        m = PBASInfer(bb, layers, D, "cpu")
        x = torch.randn(1, 3, 288, 288)
        with torch.no_grad():
            _, s = m(x)
        rec["patch_grid"] = list(s.shape[1:]); P = s.shape[1] * s.shape[2]
        # MACs: backbone as executed by official code (full forward), and truncated estimate
        fca = FlopCountAnalysis(bb.eval(), x); fca.unsupported_ops_warnings(False); fca.uncalled_modules_warnings(False)
        rec["backbone_full_GMACs"] = fca.total() / 1e9
        head_proj = P * (D * D + D); head_dsc = P * (D * 1024 + 1024 + 1024)  # linear+bias, BN affine approx, tail no bias
        rec["head_GMACs_analytic"] = (head_proj + head_dsc) / 1e9
        fh = FlopCountAnalysis(torch.nn.Sequential(m.proj, m.dsc).eval(), torch.randn(P, D)); fh.unsupported_ops_warnings(False)
        rec["head_GMACs_fvcore"] = fh.total() / 1e9
        rec["head_params"] = sum(p.numel() for p in m.proj.parameters()) + sum(p.numel() for p in m.dsc.parameters())
        for dev in ["cpu", "mps"]:
            mm = PBASInfer(build(), layers, D, dev).to(dev) if dev != "cpu" else m
            xd = x.to(dev)
            with torch.no_grad():
                rec[f"{dev}_model_ms"] = time_it(lambda: mm(xd), dev, 20, 200)
                rec[f"{dev}_e2e_ms"] = time_it(lambda: postprocess(mm(preprocess(raw).to(dev))[1]), dev, 10, 100)
            if dev == "mps":
                torch.mps.empty_cache()
                base = torch.mps.driver_allocated_memory()
                with torch.no_grad(): mm(xd); sync(dev)
                rec["mps_driver_alloc_GB_after_infer"] = torch.mps.driver_allocated_memory() / 1e9
            print(name, dev, rec[f"{dev}_model_ms"]["median"], rec[f"{dev}_e2e_ms"]["median"], flush=True)
        out[name] = rec
    out["_env"] = dict(torch=torch.__version__, timm=timm.__version__, cpu_threads=threads, note="Apple M5 Max, FP32, batch 1, 288x288")
    json.dump(out, open(sys.argv[1], "w"), indent=2)


if __name__ == "__main__":
    main()
