import sys, json, torch
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from profile_pbas import CFGS, PBASInfer
from fvcore.nn import FlopCountAnalysis
torch.set_num_threads(2)
out={}
x=torch.randn(1,3,288,288)
for name,build,layers,D in CFGS:
    bb=build().eval(); m=PBASInfer(bb,layers,D,"cpu")
    with torch.no_grad(): _,s=m(x)
    P=s.shape[1]*s.shape[2]
    f=FlopCountAnalysis(bb,x); f.unsupported_ops_warnings(False); f.uncalled_modules_warnings(False)
    bymod=f.by_module()
    full=f.total()/1e9
    # truncated estimate: stem + stages up to deepest used stage
    if name.startswith(("ResNet","WideResNet")):
        keep=["conv1","bn1","layer1","layer2","layer3"]
    else:
        deepest=max(int(l.split(".")[0]) for l in layers if l!="blocks") if layers!=["blocks"] else 6
        keep=["conv_stem","bn1"]+[f"blocks.{i}" for i in range(deepest+1)]
    trunc=sum(bymod[k] for k in keep)/1e9
    fh=FlopCountAnalysis(torch.nn.Sequential(m.proj,m.dsc).eval(),torch.randn(P,D)); fh.unsupported_ops_warnings(False)
    hp=sum(p.numel() for p in m.proj.parameters())+sum(p.numel() for p in m.dsc.parameters())
    out[name]=dict(D=D,grid=list(s.shape[1:]),P=P,backbone_params_M=sum(p.numel() for p in bb.parameters())/1e6,
                   backbone_full_GMACs=round(full,3),backbone_trunc_GMACs=round(trunc,3),head_GMACs=round(fh.total()/1e9,3),head_params=hp)
    print(name,out[name],flush=True)
# head cost per patch for alternative D (ResNet-18 grid 36x36)
for D in [384,896,1536]:
    per=(D*D+D)+(D*1024+1024)+2*1024+1024
    print("D",D,"1-layer proj head GMACs @1296:",round(per*1296/1e9,3),"@324:",round(per*324/1e9,3),
          "2-layer proj @1296:",round((per+D*D+D)*1296/1e9,3))
json.dump(out,open(sys.argv[1] if len(sys.argv)>1 else "results/macs.json","w"),indent=1)
