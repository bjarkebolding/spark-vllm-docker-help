#!/usr/bin/env python3
"""BF16 Qwen4-35B-A3B fine-tune -> NVFP4 in RadixArk's layout, plus a recipe. Run via the .sh wrapper."""
import argparse, errno, json, os, platform, re, shutil, sys, time, traceback
import forge_ui

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import huggingface_hub
    from huggingface_hub import HfApi, snapshot_download
except ImportError as e:
    forge_ui.fail(f"missing Python package: {e.name}",
                  "run tools/qwen4-nvfp4-from-bf16.sh, which uses the recipe's container image")
    sys.exit(2)

RADIX = "RadixArk/Qwen4-35B-A3B-NVFP4"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECIPES = {"": "qwen4-35b-a3b-nvfp4-fast", "-lean": "qwen4-35b-a3b-nvfp4-lean"}
HF_HOME = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
CONTAINER_HF = "/root/.cache/huggingface"
WEIGHTS = ["*.safetensors", "model.safetensors.index.json"]
OUT_BYTES = 46e9
EXPERT = re.compile(r"(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.(weight|weight_scale|weight_scale_2)$")
NGRAM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
CHANGED = 1e-3

DEV = "cuda" if torch.cuda.is_available() else "cpu"
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=DEV)
MID = (E2M1[1:] + E2M1[:-1]) / 2
_fp8 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
FP8 = _fp8[torch.isfinite(_fp8) & (_fp8 > 0)].unique().to(DEV)


def snap(a):
    lo, hi = torch.bucketize(a, MID), torch.bucketize(a, MID, right=True)
    return torch.where((lo == hi) | (lo % 2 == 0), lo, hi)


def codes(w, s, s2):
    # bit-exact with ModelOpt
    x = w.view(w.shape[0], -1, 16) * (1 / (s.unsqueeze(-1) * s2))
    idx = snap(x.abs().clamp(max=6))
    return (idx | (x < 0).to(idx.dtype) << 3).view(w.shape[0], -1).to(torch.uint8)


def pack(c):
    return c[:, 0::2] | (c[:, 1::2] << 4)


def dequant(p, s, s2):
    c = torch.stack([p & 15, p >> 4], -1).view(p.shape[0], -1).long()
    v = E2M1[c & 7] * torch.where(c >= 8, -1.0, 1.0)
    return (v.view(p.shape[0], -1, 16) * s.unsqueeze(-1) * s2).view(p.shape[0], -1)


def nvfp4(w, s2):
    b = w.view(w.shape[0], -1, 16)
    best = bests = None
    for s in FP8:
        x = (b / (s * s2)).clamp(-6, 6)
        q = E2M1[snap(x.abs())] * x.sign() * (s * s2)
        err = ((q - b) ** 2).sum(-1)
        if best is None:
            best, bests = err, torch.full_like(err, s)
        else:
            m = err < best
            best, bests = torch.where(m, err, best), torch.where(m, s, bests)
    s = bests.to(torch.float8_e4m3fn)
    return pack(codes(w, s.float(), s2)), s


class Fail(Exception):
    def __init__(self, msg, hint=""):
        super().__init__(msg)
        self.hint = hint


class Shards:
    def __init__(self, d, what, local=False):
        self.d = d
        idx = os.path.join(d, "model.safetensors.index.json")
        try:
            self.map = json.load(open(idx))["weight_map"]
        except (OSError, ValueError, KeyError) as e:
            raise Fail(f"{what}: cannot read {idx} ({e})",
                       "point it at a folder with sharded safetensors and model.safetensors.index.json")
        missing = sorted({f for f in self.map.values() if not os.path.exists(os.path.join(d, f))})
        if missing:
            raise Fail(f"{what}: {len(missing)} shard(s) missing in {d}, e.g. {missing[0]}",
                       "the folder is incomplete (still downloading?)" if local
                       else "the download is incomplete; run again to resume it")
        self.files = {}

    def get(self, k):
        f = self.map[k]
        if f not in self.files:
            self.files[f] = safe_open(f"{self.d}/{f}", "pt")
        return self.files[f].get_tensor(k)


def free_bytes(path):
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free


def gb(n):
    return f"{n / 1e9:.0f} GB"


def fetch(repo, what, patterns=None):
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, HfHubHTTPError
    try:
        info = HfApi().model_info(repo, files_metadata=True)
    except GatedRepoError:
        raise Fail(f"{what}: {repo} is gated", "accept its license on huggingface.co and run `hf auth login`")
    except RepositoryNotFoundError:
        raise Fail(f"{what}: {repo} not found", "check the name, or log in with `hf auth login` if it is private")
    except Exception:
        try:
            return snapshot_download(repo, allow_patterns=patterns, local_files_only=True)
        except Exception:
            raise Fail(f"{what}: cannot reach huggingface.co and {repo} is not fully cached", "check the network")
    globs = [re.compile(p.replace(".", r"\.").replace("*", ".*")) for p in patterns or ["*"]]
    size = sum(f.size or 0 for f in info.siblings if any(g.fullmatch(f.rfilename) for g in globs))
    if size > free_bytes(HF_HOME) + 1e9:
        raise Fail(f"{what}: {repo} needs up to {gb(size)}, {gb(free_bytes(HF_HOME))} free in {HF_HOME}",
                   "free disk space and run again; finished files are kept")
    try:
        return snapshot_download(repo, allow_patterns=patterns)
    except HfHubHTTPError as e:
        raise Fail(f"{what}: download of {repo} failed ({e})", "run again to resume")
    except OSError as e:
        raise Fail(f"{what}: download of {repo} failed ({e})", "check disk space and the network, then run again")


def resolve(source):
    if os.path.isdir(source):
        return os.path.abspath(source)
    if os.path.exists(source):
        raise Fail(f"{source} is a file", "give a folder or a Hugging Face repo id")
    if source.startswith((".", "/", "~")) or source.count("/") != 1:
        raise Fail(f"{source}: no such folder", "give an existing folder or a repo id like owner/name")
    return fetch(source, "source", WEIGHTS)


def write_recipe(name, out, path, base):
    if not os.path.abspath(out).startswith(os.path.join(HF_HOME, "")):
        return None
    container_path = CONTAINER_HF + "/" + os.path.relpath(out, HF_HOME)
    src = os.path.join(REPO, "recipes", base + ".yaml")
    text = open(src).read()
    serve = re.search(r"^  vllm serve \S+ \\$", text, re.M)
    if not serve:
        raise Fail(f"cannot find the `vllm serve` line in {src}")
    text = text.replace(serve.group(0), f"  vllm serve {container_path} --served-model-name {name} \\")
    text = re.sub(r"^name: .*$", f"name: {os.path.basename(path)[:-5]} NVFP4 (generated)", text, count=1, flags=re.M)
    text = re.sub(r"^description: .*$", f"description: {name} converted by tools/qwen4-nvfp4-from-bf16.py, "
                  f"same settings as {base}", text, count=1, flags=re.M)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


class Parser(argparse.ArgumentParser):
    def error(self, message):
        forge_ui.fail(f"bad arguments: {message}", "see --help")
        forge_ui.record("EXIT 2")
        sys.exit(2)


def main():
    stamp = time.strftime("%Y%m%d-%H%M%S")
    forge_ui.open_log(os.environ.get("FORGE_LOG") or os.path.join(REPO, "logs", f"nvfp4-{stamp}.log"))
    forge_ui.record(f"START {' '.join(sys.argv)}")
    ap = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="Hugging Face repo id or local folder with BF16 safetensors")
    ap.add_argument("--name", help="model and recipe name (default: last part of SOURCE)")
    ap.add_argument("--out", help="output folder (default: $HF_HOME/local/<name>-NVFP4)")
    ap.add_argument("--radix", help=f"local copy of {RADIX} (default: download or use the cache)")
    ap.add_argument("--check-only", action="store_true", help="check the layout, write nothing")
    ap.add_argument("--force", action="store_true", help="replace an existing output folder")
    ap.add_argument("--no-recipe", action="store_true", help="do not write recipes/local/<name>.yaml and <name>-lean.yaml")
    ap.add_argument("--plain", action="store_true", help="log lines instead of the live dashboard")
    ap.add_argument("--debug", action="store_true", help="show Python tracebacks")
    a = ap.parse_args()

    name = a.name or os.path.basename(os.path.abspath(a.source) if os.path.isdir(a.source) else a.source.rstrip("/"))
    out = os.path.abspath(a.out or os.path.join(HF_HOME, "local", f"{name}-NVFP4"))
    partial = out + ".partial"
    forge_ui.record(f"name {name} out {out}")
    try:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception as e:
        gpu = f"error: {e}"
    forge_ui.record(f"python {platform.python_version()} torch {torch.__version__} cuda {torch.version.cuda} "
                    f"gpu {gpu} huggingface_hub {huggingface_hub.__version__} image {os.environ.get('FORGE_IMAGE', '-')}")
    forge_ui.record(f"HF_HOME {HF_HOME} free {gb(free_bytes(HF_HOME))}")
    rc = 1
    try:
        rc = run(a, name, out, partial)
        return rc
    finally:
        shutil.rmtree(partial, ignore_errors=True)
        forge_ui.record(f"EXIT {rc}")


def run(a, name, out, partial):
    try:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise Fail(f"name {name!r} is not usable as a folder name", "pass --name with letters, digits, . _ -")
        if not torch.cuda.is_available():
            raise Fail("no CUDA GPU visible", "run it through tools/qwen4-nvfp4-from-bf16.sh, or check the NVIDIA driver")
        if not a.check_only:
            if os.path.exists(out) and not a.force:
                raise Fail(f"{out} already exists", "pass --force to replace it, or --name/--out for another folder")
            if free_bytes(out) < OUT_BYTES:
                raise Fail(f"output needs about {gb(OUT_BYTES)}, {gb(free_bytes(out))} free at {out}",
                           "free disk space or choose --out on another disk")
        forge_ui.link(f"source {a.source}")
        src_dir = resolve(a.source)
        forge_ui.link(f"base   {a.radix or RADIX}")
        rad_dir = os.path.abspath(a.radix) if a.radix else fetch(RADIX, "base")
        rad = Shards(rad_dir, "base", local=bool(a.radix))
        src = Shards(src_dir, "source", local=os.path.isdir(a.source))
        ui = forge_ui.make(a.source, out, a.plain)
        with ui:
            build(a, ui, rad, src, rad_dir, partial)
            if a.check_only:
                return 0
            if os.path.exists(out):
                shutil.rmtree(out)
            os.rename(partial, out)
            recipe = None
            if not a.no_recipe:
                for suffix, base in RECIPES.items():
                    path = write_recipe(name, out, os.path.join(REPO, "recipes", "local", f"{name}{suffix}.yaml"), base)
                    recipe = recipe or path
            repo_name = os.environ.get("FORGE_REPO_NAME") or os.path.basename(REPO)
            ui.done(out, recipe, f"{repo_name}/recipes/local/{name}.yaml" if recipe else None)
        return 0
    except KeyboardInterrupt:
        forge_ui.record(traceback.format_exc())
        forge_ui.fail("interrupted", "nothing was kept; run again to start over")
        return 130
    except Fail as e:
        forge_ui.record(traceback.format_exc())
        forge_ui.fail(str(e), e.hint)
        return 1
    except torch.cuda.OutOfMemoryError:
        forge_ui.record(traceback.format_exc())
        forge_ui.fail("out of GPU memory", "stop the vLLM server (./launch-cluster.sh --solo stop) and run again")
        return 1
    except OSError as e:
        forge_ui.record(traceback.format_exc())
        if a.debug:
            raise
        hint = {errno.ENOSPC: "free disk space and run again",
                errno.EACCES: f"files under {e.filename or HF_HOME} may be owned by root from earlier containers: "
                              "sudo chown -R $USER ~/.cache/huggingface"}.get(e.errno, "check the path and permissions")
        forge_ui.fail(f"{e.strerror or e}: {e.filename or ''}", hint)
        return 1
    except Exception as e:
        forge_ui.record(traceback.format_exc())
        if a.debug:
            raise
        forge_ui.fail(f"unexpected error: {type(e).__name__}: {e}", "run again with --debug for the traceback")
        return 1


def build(a, ui, rad, src, rad_dir, out):
    ui.phase(1)
    ui.log(f"source {len(src.map)} tensors · base {len(rad.map)} tensors")

    fused = re.compile(r"(.*\.mlp\.experts)\.(gate_up|down)_proj$")
    expected = {re.sub(r"\.\d+\.(gate|up|down)_proj\..*", ".*", k) for k in rad.map}
    unknown = [k for k in src.map if fused.sub(r"\1.*", k) not in expected]
    if unknown:
        raise Fail(f"source has {len(unknown)} tensors Qwen4-35B-A3B does not, e.g. {unknown[0]}",
                   "only full BF16 checkpoints of Qwen4-35B-A3B work; LoRA adapters must be merged first")
    if not any(fused.match(k) for k in src.map):
        raise Fail("source has no routed-expert weights", "is it a BF16 Qwen4-35B-A3B checkpoint?")

    cache = {}

    def src_expert(prefix, e, proj):
        if cache.get("prefix") != prefix:
            cache.clear()
            cache["prefix"] = prefix
            cache["down"] = src.get(f"{prefix}.down_proj").to(DEV)
            cache["gate_up"] = src.get(f"{prefix}.gate_up_proj").to(DEV)
        if proj == "down":
            return cache["down"][e].float()
        t = cache["gate_up"][e]
        h = t.shape[0] // 2
        return (t[:h] if proj == "gate" else t[h:]).float()

    def radix(k):
        return (rad.get(k).to(DEV), rad.get(k + "_scale").to(DEV).float(),
                rad.get(k + "_scale_2").to(DEV).float())

    def differs(prefix, e, proj):
        p, s, s2 = radix(f"{prefix}.{e}.{proj}_proj.weight")
        return (pack(codes(src_expert(prefix, e, proj), s, s2)) != p).float().mean().item()

    worst = 0.0
    probes = [(l, e, p) for l in (0, 20, 39) for e in (0, 128, 255) for p in ("gate", "up", "down")]
    for i, (l, e, proj) in enumerate(probes, 1):
        prefix = f"model.language_model.layers.{l}.mlp.experts"
        w = src_expert(prefix, e, proj)
        err = ((dequant(*radix(f"{prefix}.{e}.{proj}_proj.weight")) - w).norm() / w.norm()).item()
        worst = max(worst, err)
        ui.scan(i, len(probes), err, layer=l)
        ui.log(f"probe L{l:02d} E{e:03d} {proj:<4} rel.err {err:.4f} · Δcodes {differs(prefix, e, proj):.2%}")
    ui.log(f"layout check: worst relative error {worst:.3f}",
           "bold #00ff9c" if worst <= 0.3 else "bold #ff3355")
    if worst > 0.3:
        raise Fail(f"source experts do not match Qwen4-35B-A3B (error {worst:.2f})",
                   "the source is not a BF16 Qwen4-35B-A3B checkpoint, or it is quantized already")
    if a.check_only:
        ui.phase(3)
        ui.log("check only: layout OK, nothing written", "bold #00ff9c")
        return

    done, uses = {}, {}

    def err(w, q):
        return ((dequant(q[0], q[1].float(), q[2]) - w).norm() / w.norm()).item()

    def expert(prefix, e, proj):
        # gate and up share a global scale, so they are decided together
        key = (prefix, e, proj)
        if key not in done:
            pair = ("down",) if proj == "down" else ("gate", "up")
            if all(differs(prefix, e, q) == 0 for q in pair):
                for q in pair:
                    done[(prefix, e, q)] = None
            else:
                ws = {q: src_expert(prefix, e, q) for q in pair}
                rad_q = {q: radix(f"{prefix}.{e}.{q}_proj.weight") for q in pair}
                reenc = {q: (pack(codes(ws[q], s, s2)), s.to(torch.float8_e4m3fn), s2)
                         for q, (_, s, s2) in rad_q.items()}
                s2n = max(w.abs().max() for w in ws.values()) / (6 * 448)
                fresh = {q: (*nvfp4(w, s2n), s2n) for q, w in ws.items()}
                use_fresh = sum(err(ws[q], fresh[q]) for q in pair) < 0.98 * sum(err(ws[q], reenc[q]) for q in pair)
                for q in pair:
                    p_, s_, s2_ = fresh[q] if use_fresh else reenc[q]
                    done[(prefix, e, q)] = (p_.cpu(), s_.cpu(), s2_.cpu(), "fresh" if use_fresh else "reencode")
        return done[key]

    os.makedirs(out, exist_ok=True)
    ui.phase(2)
    by_file = {}
    for k, f in rad.map.items():
        by_file.setdefault(f, []).append(k)
    t0 = time.time()
    for n, (f, keys) in enumerate(sorted(by_file.items()), 1):
        ui.shard(n, len(by_file), f, len(keys))
        ui.log(f"shard {n}/{len(by_file)} {f}: {len(keys)} tensors", "#00e5ff")
        res = {}
        for k in keys:
            r = rad.get(k)
            m = EXPERT.match(k)
            if m:
                prefix, e, proj, part = m.group(1), int(m.group(2)), m.group(3), m.group(4)
                q = expert(prefix, e, proj)
                uses[(prefix, e, proj)] = uses.get((prefix, e, proj), 0) + 1
                if uses[(prefix, e, proj)] == 3:
                    done.pop((prefix, e, proj))
                if part == "weight":
                    ui.stat("experts kept" if q is None else "experts requantized")
                    if q is not None:
                        ui.stat("re-encoded with RadixArk scales" if q[3] == "reencode" else "new scales")
                    ui.expert(prefix, q is not None)
                if q is not None:
                    r = q[0] if part == "weight" else q[1] if part == "weight_scale" else q[2].reshape(r.shape)
            elif k.startswith(NGRAM + ".shard_") and k in src.map:
                scale = rad.get(NGRAM + ".weight_scale").float()
                q = (src.get(k).float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                if (q.view(torch.uint8) != r.view(torch.uint8)).float().mean() > CHANGED:
                    r = q
                    ui.stat("n-gram shards changed")
                    ui.log(f"n-gram {k.rsplit('.', 2)[-2]} re-quantized to FP8", "#a14dff")
            elif r.dtype in (torch.bfloat16, torch.float16) and k in src.map:
                s = src.get(k)
                if s.shape != r.shape:
                    raise Fail(f"{k}: shape {tuple(s.shape)}, Qwen4-35B-A3B has {tuple(r.shape)}")
                s = s.to(r.dtype)
                same = torch.equal(s, r)
                ui.stat("bf16 same" if same else "bf16 changed")
                if not same:
                    ui.log(f"Δ {k.replace('model.language_model.', '')}", "#ffe066")
                r = s
            res[k] = r
            ui.tensor(k, r.numel() * r.element_size())
        save_file({k: v.contiguous() for k, v in res.items()}, f"{out}/{f}", metadata={"format": "pt"})
        ui.log(f"shard {f} sealed · {time.time() - t0:.0f}s", "#00ff9c")

    ui.phase(3)
    for f in os.listdir(rad_dir):
        p = os.path.join(rad_dir, f)
        if not f.endswith(".safetensors"):
            if os.path.isdir(p):
                shutil.copytree(p, os.path.join(out, f), dirs_exist_ok=True)
            else:
                shutil.copy(p, os.path.join(out, f))
    ui.log(f"config + tokenizer copied from {RADIX}")


if __name__ == "__main__":
    sys.exit(main())
