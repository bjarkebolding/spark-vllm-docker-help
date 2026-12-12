"""Synthetic test of tools/qwen4-nvfp4-from-bf16.py."""
import json, os, shutil, subprocess, sys, tempfile
try:
    import torch
    from safetensors.torch import save_file, load_file
except ImportError:
    print("[SKIP] torch/safetensors not installed")
    sys.exit(0)

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")
sys.path.insert(0, TOOLS)
import importlib.util
spec = importlib.util.spec_from_file_location("tool", os.path.join(TOOLS, "qwen4-nvfp4-from-bf16.py"))
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

L, E, H, I = 40, 256, 32, 16
P = "model.language_model.layers"
torch.manual_seed(0)
tmp = tempfile.mkdtemp()
rad_dir, src_dir, out = (os.path.join(tmp, d) for d in ("radix", "source", "out"))
os.makedirs(rad_dir), os.makedirs(src_dir)

def q(w, s2):
    w = w.to(tool.DEV).float()
    s = (w.view(w.shape[0], -1, 16).abs().amax(-1) / 6 / s2).to(torch.float8_e4m3fn)
    return tool.pack(tool.codes(w, s.float(), s2)).cpu(), s.cpu()

rad, src = [{}, {}], {}
for l in range(L):
    gu = torch.randn(E, 2 * I, H, dtype=torch.bfloat16) * 0.02
    dn = torch.randn(E, H, I, dtype=torch.bfloat16) * 0.02
    src_dn = dn.clone()
    if l >= 6:
        src_dn += torch.randn_like(dn) * 0.004
    src[f"{P}.{l}.mlp.experts.gate_up_proj"] = gu
    src[f"{P}.{l}.mlp.experts.down_proj"] = src_dn
    src[f"{P}.{l}.self_attn.o_proj.weight"] = torch.randn(H, H, dtype=torch.bfloat16) + (l >= 6)
    rad[0][f"{P}.{l}.self_attn.o_proj.weight"] = torch.randn(H, H, dtype=torch.bfloat16)
    for e in range(E):
        g, u = gu[e, :I].float(), gu[e, I:].float()
        s2 = max(g.abs().max(), u.abs().max()).item() / (6 * 448)
        for name, w, s2_ in (("gate", g, s2), ("up", u, s2), ("down", dn[e].float(), dn[e].float().abs().max().item() / (6 * 448))):
            k = f"{P}.{l}.mlp.experts.{e}.{name}_proj"
            p, s = q(w, s2_)
            rad[0][k + ".weight"] = p
            rad[e % 2][k + ".weight_scale"] = s
            rad[1][k + ".weight_scale_2"] = torch.tensor(s2_)
            rad[1][k + ".input_scale"] = torch.tensor(1.0)
rad[0]["model.language_model.layers.0.self_attn.o_proj.weight"] = src[f"{P}.0.self_attn.o_proj.weight"].clone()

def write(d, shards):
    wm = {}
    for i, sh in enumerate(shards):
        f = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file({k: v.contiguous() for k, v in sh.items()}, os.path.join(d, f))
        wm.update({k: f for k in sh})
    json.dump({"weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))

write(rad_dir, rad)
write(src_dir, [src])
open(os.path.join(rad_dir, "config.json"), "w").write("{}")

TOOL = [sys.executable, os.path.join(TOOLS, "qwen4-nvfp4-from-bf16.py")]
os.environ["FORGE_LOG"] = os.path.join(tmp, "logs", "test.log")


def run(*args, **kw):
    return subprocess.run(TOOL + list(args) + ["--radix", rad_dir, "--plain", "--no-recipe"],
                          capture_output=True, text=True, **kw)


def expect_fail(r, text, label):
    if r.returncode == 0 or text not in r.stderr or "Traceback" in r.stderr + r.stdout:
        print(r.stdout[-1500:], r.stderr[-1500:])
        sys.exit(f"[FAIL] {label}: expected a clean error containing {text!r}")


# Ctrl-C mid-run: exit 130, no partial folder left behind
import signal, time
p = subprocess.Popen(TOOL + [src_dir, "--radix", rad_dir, "--out", out, "--plain", "--no-recipe"],
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
while not os.path.isdir(out + ".partial") and p.poll() is None:
    time.sleep(0.1)
time.sleep(1)
p.send_signal(signal.SIGINT)
_, err = p.communicate()
if p.returncode != 130 or "interrupted" not in err or os.path.exists(out + ".partial") or os.path.exists(out):
    print(err[-1500:])
    sys.exit(f"[FAIL] interrupt: rc {p.returncode}, partial left: {os.path.exists(out + '.partial')}")

r = run(src_dir, "--out", out)
if r.returncode:
    print(r.stdout[-2000:], r.stderr[-2000:])
    sys.exit("[FAIL] tool exited with an error")
expect_fail(run(src_dir, "--out", out), "already exists", "existing output")

bad_dir = os.path.join(tmp, "bad")
os.makedirs(bad_dir)
bad = dict(src)
for l in range(L):
    k = f"{P}.{l}.mlp.experts.down_proj"
    bad[k] = bad[k][torch.randperm(E)]
write(bad_dir, [bad])
expect_fail(run(bad_dir, "--check-only"), "do not match", "layout mismatch")
expect_fail(run(os.path.join(tmp, "nope"), "--check-only"), "no such folder", "missing folder")

recipe = tool.write_recipe("Test-Model", os.path.join(tool.HF_HOME, "local", "Test-Model-NVFP4"),
                           os.path.join(tmp, "Test-Model.yaml"))
text = open(recipe).read()
if ("vllm serve /root/.cache/huggingface/local/Test-Model-NVFP4 --served-model-name Test-Model \\" not in text
        or "RadixArk/Qwen4-35B-A3B-NVFP4 \\" in text or '"method":"dflash"' not in text):
    print(text[:1200])
    sys.exit("[FAIL] generated recipe")

got = {}
for f in sorted(os.listdir(out)):
    if f.endswith(".safetensors"):
        got.update(load_file(os.path.join(out, f)))
radall = {**rad[0], **rad[1]}
ok = True
for l in (0, 5, 6, 39):
    for e in (0, 1, 255):
        for name in ("gate", "up", "down"):
            k = f"{P}.{l}.mlp.experts.{e}.{name}_proj.weight"
            kept = torch.equal(got[k], radall[k]) and torch.equal(got[k + "_scale"], radall[k + "_scale"])
            want_kept = not (name == "down" and l >= 6)
            if kept != want_kept:
                ok = False
                print(f"{k}: kept={kept}, expected {want_kept}")
            if not want_kept:
                w = src[f"{P}.{l}.mlp.experts.down_proj"][e].float()
                dq = tool.dequant(got[k].to(tool.DEV), got[k + "_scale"].to(tool.DEV).float(),
                                  got[k + "_scale_2"].to(tool.DEV).float()).cpu()
                err = ((dq - w).norm() / w.norm()).item()
                if err > 0.15:
                    ok = False
                    print(f"{k}: re-quantized error {err:.3f}")
for l in (0, 6):
    k = f"{P}.{l}.self_attn.o_proj.weight"
    if not torch.equal(got[k], src[k]):
        ok = False
        print(f"{k}: not taken from SOURCE")
if not os.path.exists(os.path.join(out, "config.json")):
    ok = False
    print("config.json not copied from RadixArk")
shutil.rmtree(tmp, ignore_errors=True)
if not ok:
    sys.exit("[FAIL] qwen4-nvfp4-from-bf16")
print("[PASS] qwen4-nvfp4-from-bf16: converts, writes a recipe, fails cleanly")
