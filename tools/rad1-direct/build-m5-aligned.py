#!/usr/bin/env python3
"""[TAG_RAD1_M5_ALIGNED] DIAG 0625. Isolated Mistral 5 Nano prefix replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import tempfile


HERE = Path(__file__).resolve().parent
EXE = "bin/llama-rad1-direct"
PRIVATE = "libexec/m5-aligned"
DRIVER = "s1-direct/driver.cpp"
ARCH = "radiance_home/architectures/mistrallarge5.so"
PLUGIN = "arch/mistrallarge5/mistrallarge5.cpp"
CORE = ("core/engine_bringup.cpp", "core/sched/scheduler.cpp")
ARCHIVE = "core/librad_core.a"
# Before and after the four-file overlay, excluding all timing and capture hooks.
SOURCES = {
    PLUGIN: ("ca676a9e25499da7230c881e062fce0fc4c410cdccbf5f412126bacc62305b4b",
             "2e2f32e3cfbbafbe96aaf22755bcb279db18a043f8a8fed66939091659fba393"),
    "arch/mistrallarge5/rad_block_gdp.h": (
        "8b31314b6dc3ae6cdbbfba4a4d053874c0d974feb849836bd2710fae754e243a",
        "2ea9d8ac7247941e0737e944faa9b1bafeb1cd6fc348f207620e1f378f6a024c"),
    CORE[0]: ("9b4c68fa6d9cb5094d459d0dad6cc8c6ad339aa3e6abb5da8c2ab2b3eb561cd4",
              "aac90dd8e4c87b4cec76f1cb1212e6a78148cc4c7b82153b4cfcaf7c6a0d483f"),
    CORE[1]: ("87b9a94d8b614c54f9981f7abe0ebfa721ca0b2edf6fd204bc085d47b579efef",
              "c939eeac7f43dc655078bcf93c05baf6f9497d86f69b2ef70953089a1bf6a6cd"),
}
KERNELS = {
    "libavx": "a7fc35002c425f8db2df280129b117bad33e2e57ea8f3667d43c060b857680f3",
    "libgeneric": "b8bae9b2fdf26527b7145a1679f9a3d95f13ac79364d9ba2d5fd8049d816aefe",
    "libref": "63598b73f8e91b9abb99e0b41c86b2c1231a8a3fe290b8157010be0b17ba7b69",
    "spechub": "96418ad28c6b0f89e35a8eee936123252cae97cf67addb53273af162af5ef726",
}
TARGETS_HALO = "78b00cc637bee3668b6abfc35d78b22f5c17ac7693b6a1c3829301ac26563168"
LAB_HALO = "8a4a461ad08c60c395451d5398a27b84d1c3ddf651afdc65aee77d3c2257de80"
HEADER_BYTES = 16_777_216  # RAD1 v2 data offset at byte 168 in the pinned checkpoint
HEADER_SHA = "1332911bd84719c5f5479ca93558ace2d0c54d81b0edf6caec5196824724df45"
HIDDEN = dict(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
              GPU_DEVICE_ORDINAL="")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    check(path.is_file() and not path.is_symlink(), f"expected regular file {path}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    check(sha(path) == expected, f"unexpected SHA-256 for {path}")


def inventory(out):
    home = out/"radiance_home"
    files = {f"radiance_home/kernels/{k}.so": (v,) for k, v in KERNELS.items()}
    files["radiance_home/kernels/libhalo.so"] = (TARGETS_HALO, LAB_HALO)
    files[ARCH] = ("e798df976e93a249357d8db6f2fffe7e2b5208b2d6d238ba034dfba5eadca36c",)
    check(home.is_dir() and not home.is_symlink() and not (out/"libexec").is_symlink() and
          {str(p.relative_to(out)) for p in home.rglob("*") if p.is_symlink() or not p.is_dir()} == files.keys(),
          "unexpected plugin inventory")
    files[PRIVATE] = ("58baf44127b2788dbdefe5297c9fc3898b983ef3471a9a52c2fc20b344849878",)
    digests = {key: sha(out/key) for key in sorted(files)}
    for key, digest in digests.items():
        check(digest in files[key], f"unapproved runtime object {key}")
    return "".join(f"{v}  {k}\n" for k, v in digests.items())


def build(base, out, fixed):
    os.environ.update(HIDDEN)
    for tree in (base, fixed):
        check(not tree or (out != tree and tree not in out.parents), "choose a separate output")
    root = base/"model-src"
    patch = HERE/"aligned.patch"
    verify(patch, "97771e308f80e79901f117cf99b69119987ce25ea7470cd8aa896fafdc67955b")
    verify(root/DRIVER, "66054860ff06516c33f1b3fc6cab920489713c2995213bdfd85ba4e214a18cf5")
    verify(base/ARCHIVE, "404eb0562bb64507301684710b05f92d66878b0e4e070f2c646fa17fe102c8ef")
    out.mkdir(mode=0o700)
    src = out/"src"
    for rel, (original, _) in SOURCES.items():
        verify(root/rel, original)
        (src/rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/rel, src/rel)
    sp.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", patch], cwd=src, check=True)
    for rel, (_, expected) in SOURCES.items():
        verify(src/rel, expected)

    def tool(name):
        prefix = name + ":FILEPATH="
        value, = (s[len(prefix):] for s in (base/"CMakeCache.txt").read_text().splitlines()
                  if s.startswith(prefix))
        return value

    commands = {c["file"]: shlex.split(c["command"])
                for c in json.loads((base/"compile_commands.json").read_bytes())}

    def compile_one(rel):
        source = root/rel
        cmd = commands[str(source)]
        check(cmd[-4] == "-o" and cmd[-2:] == ["-c", str(source)] and
              not {"-MD", "-MMD", "-MF"}.intersection(cmd), "unexpected compile command")
        # Quoted includes resolve the patched GDP header next to the private .cpp first.
        obj = src/(source.name+".o")
        sp.run([*cmd[:-4], "-I"+str(source.parent), "-ffile-prefix-map="+str(src)+"=/radiance",
                "-o", obj, "-c", src/rel], cwd=base, check=True)
        return obj

    def relink(target, output, old, new):
        raw = sp.check_output([tool("CMAKE_MAKE_PROGRAM"), "-t", "commands", target], cwd=base, text=True)
        args = shlex.split(raw.splitlines()[-1])
        check(args[:2] == [":", "&&"] and args[-2:] == ["&&", ":"] and args.count(old) == 1
              and args.count("-o") == 1 and args[args.index("-o")+1] == target, "unexpected link command")
        output.parent.mkdir(exist_ok=True, parents=True)
        replace = {target: output, old: new}
        # Redirect dependency outputs from both the HIP and C++ link commands.
        dep, = (a for a in args if "--dependency-file" in a)
        check(dep.startswith(("--dependency-file=", "-Wl,--dependency-file=")), "unexpected depfile")
        replace[dep] = dep.split("=")[0]+"="+str(src/(output.name+".d"))
        sp.run([replace.get(a, a) for a in args[2:-2]], cwd=base, check=True)

    # Confirm the existing driver object and static dependencies before substituting our archive.
    with tempfile.TemporaryDirectory(dir=out) as work:
        control = Path(work)/"control"
        relink(EXE, control, ARCHIVE, ARCHIVE)
        verify(control, "cfe0a519a1c0a9387b1525608089ee660b1a26b58f03ba10cd79f0b90ef01340")
    archive = src/"librad_core.a"
    shutil.copyfile(base/ARCHIVE, archive)
    ar = tool("CMAKE_AR")
    members = sp.check_output([ar, "t", archive], text=True).splitlines()
    objects = [compile_one(k) for k in CORE]
    check(all(members.count(o.name) == 1 for o in objects), "ambiguous archive member")
    sp.run([ar, "rcs", archive, *objects], check=True)
    check(sp.check_output([ar, "t", archive], text=True).splitlines() == members, "archive order changed")
    relink(ARCH, out/ARCH, commands[str(root/PLUGIN)][-3], compile_one(PLUGIN))
    relink(EXE, out/PRIVATE, ARCHIVE, archive)
    (out/"radiance_home/kernels").mkdir()
    for name in (*KERNELS, "libhalo"):
        rel = f"radiance_home/kernels/{name}.so"
        shutil.copyfile((fixed or base)/rel, out/rel)
    verify(out/"radiance_home/kernels/libhalo.so", LAB_HALO if fixed else TARGETS_HALO)
    shutil.copytree(base/"licenses", out/"licenses")
    (out/"runtime.sha256").write_text(inventory(out))
    print("Private runtime ledger", sha(out/"runtime.sha256"))


def profile(model):
    # Verify the bounded front matter (metadata, vocabulary and directory) before driver preflight.
    check(model.is_file() and model.stat().st_size == 59_214_630_912 and str(model).isprintable(),
          "expected Mistral 5 Nano RAD1")
    with model.open("rb") as f:
        data = f.read(HEADER_BYTES)
    check(hashlib.sha256(data).hexdigest() == HEADER_SHA, "wrong Mistral 5 Nano catalog")
    template = HERE.parents[1]/"vendor/radiance-models/profiles/mistral5.yaml.in"
    verify(template, "1066d8b49ce5e87d675e9a0e64a2c970668fcda1cac71c69358a5bc43e1c8954")
    return (template.read_text().replace("    checkpoint-slots:", "    prefill-span: 2\n    checkpoint-slots:")
            .replace("@PORT@", "18081").replace("@MODEL@", json.dumps(str(model), ensure_ascii=False)))


def replay(args):
    out = args.out.resolve(strict=True)
    check((out/"runtime.sha256").read_text() == inventory(out), "changed matched runtime")
    env = dict(PATH="/usr/bin:/bin", HOME=str(out), RADIANCE_HOME=str(out/"radiance_home"),
               LD_LIBRARY_PATH=str(Path(os.environ["ROCM_PATH"]).resolve(strict=True)/"lib"))
    cmd = [out/PRIVATE]
    if args.self_test:
        check(args.ids is None and args.shared_prefix is None and args.model is None, "unexpected test inputs")
        sp.run([*cmd, "--self-test"], env=env | HIDDEN, check=True)
        return
    check(args.model and args.ids and args.shared_prefix, "need --model, --ids and --shared-prefix")
    ids, k = args.ids.split(","), args.shared_prefix
    # Keep both the priming snapshot and the normal external tail past the quarter-interval floor.
    check(1280 <= k < len(ids) < 2048 and k % 16 == 0 and 64 < len(ids)-k <= 128 and len(ids) % 16,
          "need a shared Q16 boundary and an unaligned 65..128 token continuation in interval two")
    check(ids[0] == "1" and all(v.isascii() and v.isdecimal() and int(v) < 262144 for v in ids),
          "expected Mistral token IDs starting with BOS")
    with tempfile.TemporaryDirectory() as work:
        config = Path(work)/"mistral5.yaml"
        config.write_text(profile(args.model.resolve(strict=True)))
        cmd += ["--config", config, "--bench", "--ids", args.ids, "--shared-prefix", str(k), "--generate", "64"]
        row, = sp.check_output([*cmd, "--plan"], env=env | HIDDEN, text=True).splitlines()
        plan = json.loads(row.removeprefix("rad1_direct="))
        expected = dict(event="plan", model="mistral5", arch="mistrallarge5", vocab_n=262144,
                        max_ctx=1048576, max_tok=1024, max_seqs=1, n_spec=2, draft_window="fixed",
                        placement="all_vram", kv_cache_dtype="fp8", mm_max_patches=0,
                        checkpoint_interval=1024, prefix_cache_mib=512, bench=True, input_n=len(ids),
                        shared_prefix=k, generate=64, scanned_plugins=sorted([*KERNELS, "libhalo", "mistrallarge5"]))
        check(all(plan.get(key) == value for key, value in expected.items()), "incompatible driver plan")
        print(row, flush=True)
        if args.gpu:
            # Keep the caller's device restrictions. The driver requires one visible gfx1151.
            env.update({k: os.environ[k] for k in HIDDEN if k in os.environ})
            sp.run(cmd, env=env, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="action", required=True)
    make = commands.add_parser("build", allow_abbrev=False)
    make.add_argument("base", type=Path, help="trusted 0621 --targets Ninja build")
    make.add_argument("out", type=Path, help="new directory outside input builds")
    make.add_argument("--fixed", type=Path, help="use measured 0622-fixed kernel files")
    run = commands.add_parser("replay", allow_abbrev=False)
    run.add_argument("out", type=Path)
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--plan", action="store_true", help="offline metadata and plugin checks")
    mode.add_argument("--gpu", action="store_true", help="explicit in-process GPU benchmark")
    run.add_argument("--model", type=Path)
    run.add_argument("--ids")
    run.add_argument("--shared-prefix", type=int)
    opts = cli.parse_args()
    try:
        if opts.action == "build":
            build(opts.base.resolve(strict=True), opts.out.resolve(), opts.fixed and opts.fixed.resolve(strict=True))
        else:
            replay(opts)
    except sp.CalledProcessError as error:
        # An inference command line can contain a private prompt.
        cli.error(f"{Path(error.cmd[0]).name} exited with status {error.returncode}")
    except (ValueError, KeyError, OSError) as error:
        cli.error(str(error))
