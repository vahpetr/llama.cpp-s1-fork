#!/usr/bin/env python3
"""[TAG_RAD1_CHAT_HISTORY] 0628. Rebuild the host code in a new directory over 0624."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess as sp

HERE = Path(__file__).resolve().parent
SERVER = "bin/radiance"
DRIVER = "bin/llama-rad1-direct"
CORE = "core/librad_core.a"
JSON = "core/librad_json.a"
SOURCES = {
    "core/text/tokenizer.cpp": "0147820186598f9962d14ebd8efcb6624681129a363108241f5bc67ab4844832",
    "core/text/tokenizer.h": "d3a5f437c856e4a11016424def2b492b22258668555dfa43ccaec25b2e019de6",
    "core/server/bridges.h": "252f1e67d854691f9c023909f89fc0ec460acb52c2be5c589830a86d11e3e8c5",
    "core/server/oai.cpp": "0750db6efe1a419fc4e141ce01d201177c34f11a067a47a74ab19678c4a30543",
}
PATCHED = {
    "core/text/tokenizer.cpp": "a2ecbb94533cf5c3d02f5d74ac62329b8df345fedc86bee06d8f4ab4b40ebf71",
    "core/text/tokenizer.h": "a26ec74a62b36445121f35c47a84eab10af10f3a589638b4a27b55b710585826",
    "core/server/bridges.h": "b1dbfd71bf5750541380a0ba0d679b15d33725fdf35e9cb2cc6ea323cf544b0f",
    "core/server/oai.cpp": "69db49bbb2383eb22d6eb5f61d543ec2f8120577149570b7057bd3b6c43202df",
    "core/server/chat_history.h": "86fb61d684ce2494e54f059c716f41e7c6848b2de60a5d29fd21a1302b7abe91",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(base, out, probes):
    os.environ.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
                      GPU_DEVICE_ORDINAL="")
    check(base not in out.parents and base != out, "choose a separate output")
    helper = HERE/"build-id-prompt-server.py"
    patch = HERE/"chat-history.patch"
    check(sha(helper) == "8dfc055f1f43e33eca20357fd0e934eb551a7cc0c110fad001f65f05718f940c" and
          sha(patch) == "b09607f1b1fc3b2218bf506a65ab45c977e4666ed239ff53cf27f7b27c5add4e",
          "overlay or v85 helper changed")
    root, stock, src = base/"model-src", out/"stock", out/"src"
    out.mkdir(parents=True, exist_ok=False)
    (out/"bin").mkdir()
    runpy.run_path(str(helper))["build"](base, stock, False)
    shutil.copytree(root, src)
    shutil.copytree(stock/"src", src, dirs_exist_ok=True)
    for name, digest in SOURCES.items():
        check(sha(src/name) == digest, f"source mismatch {name}")
    sp.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", patch], cwd=src, check=True)
    for name, digest in PATCHED.items():
        check(sha(src/name) == digest, f"overlay mismatch {name}")

    def tool(name):
        prefix = name + ":FILEPATH="
        value, = (s[len(prefix):] for s in (base/"CMakeCache.txt").read_text().splitlines()
                  if s.startswith(prefix))
        return value

    def ninja(*args):
        return sp.check_output([tool("CMAKE_MAKE_PROGRAM"), "-t", *args], cwd=base, text=True)

    # Recompile every consumer of the extended classes to keep all definitions
    # identical. Pin the complete Ninja dependency set, including both mains.
    affected = set()
    for line in ninja("deps").splitlines():
        if line and not line.startswith(" "):
            obj = line.split()[0]
        if line.strip() in (str(root/"core/text/tokenizer.h"), str(root/"core/server/bridges.h")):
            if not obj.startswith("CMakeFiles/test-rad1-declare.dir/"):
                affected.add(obj)
    deps = "".join(k+"\n" for k in sorted(affected))
    check(hashlib.sha256(deps.encode()).hexdigest() ==
          "def8a3e0f4df8e767ac296ab8ba1f27bc8e64d5ce94b19b2331b6e68af8d33b4",
          "expected complete 0621 --targets Ninja dependencies")
    commands = {str((base/c["output"]).relative_to(base)): shlex.split(c["command"])
                for c in json.loads((base/"compile_commands.json").read_bytes())}
    changed = {k.removesuffix(":") for k in affected}
    changed.add("core/CMakeFiles/rad_core.dir/server/oai.cpp.o")

    def compile_one(obj, target, test=None, control=False):
        cmd = commands[obj]
        check(cmd[-4:-1] == ["-o", obj, "-c"] and not {"-MD", "-MMD", "-MF"}.intersection(cmd),
              f"unexpected compile command {obj}")
        if not control:
            cmd = [s.replace(str(root), str(src)) for s in cmd]
        target.parent.mkdir(parents=True, exist_ok=True)
        sp.run([*cmd[:-4], "-o", target, "-c", test or cmd[-1]], cwd=base, check=True)

    for i, obj in enumerate(sorted(changed), 1):
        print(f"[{i}/{len(changed)}] {obj}", flush=True)
        compile_one(obj, out/obj)
    # Use ar's original order. Two distinct members are both named config.cpp.o.
    lib = out/Path(CORE).name
    ar = tool("CMAKE_AR")
    command = shlex.split(ninja("commands", CORE).splitlines()[-1])
    start = command.index("qc") + 2
    objects = command[start:command.index("&&", start)]
    check(command[start-3:start] == [ar, "qc", CORE] and
          all(o.startswith("core/CMakeFiles/rad_core.dir/") and o.endswith(".o") for o in objects)
          and all(objects.count(o) == 1 for o in changed if "rad_core.dir/" in o), "archive command")
    sp.run([ar, "qcs", lib, *(out/o if o in changed else o for o in objects)], cwd=base, check=True)
    check(sp.check_output([ar, "t", lib]) == sp.check_output([ar, "t", stock/lib.name]),
          "archive order changed")

    def link(target, name, test=None, control=False):
        cmd = shlex.split(ninja("commands", target).splitlines()[-1])
        main, = changed.intersection(cmd)
        check(cmd[:2] == [":", "&&"] and cmd[-2:] == ["&&", ":"] and cmd.count(main) == 1
              and cmd.count(CORE) == cmd.count(JSON) == cmd.count("-o") == 1
              and cmd[cmd.index("-o")+1] == target, "unexpected link command")
        replace = {main: out/main, target: out/name, CORE: stock/lib.name if control else lib,
                   JSON: stock/Path(JSON).name}
        if test:
            replace[main] = out/(Path(name).name+".o")
            compile_one(main, replace[main], test, control)
        for arg in cmd:
            if "--dependency-file" in arg:
                check(arg.startswith(("--dependency-file=", "-Wl,--dependency-file=")), "unexpected depfile")
                replace[arg] = arg.split("=")[0]+"="+str(out/(Path(name).name+".d"))
        sp.run([replace.get(a, a) for a in cmd[2:-2]], cwd=base, check=True)

    for name in (DRIVER, SERVER):
        link(name, name)
    ledger = "".join(f"{sha(out/k)}  {k}\n" for k in (DRIVER, SERVER))
    (out/"runtime.sha256").write_text(ledger)
    print(ledger, end="")
    if probes:
        for arm in ("stock", "delta"):
            link(DRIVER, "bin/test-"+arm, HERE/"test-chat-history.cpp", arm == "stock")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("base", type=Path, help="trusted 0621 --targets Ninja build")
    cli.add_argument("out", type=Path, help="new directory outside the base build")
    cli.add_argument("--probes", action="store_true", help="link offline differential tests")
    args = cli.parse_args()
    build(args.base.resolve(strict=True), args.out.resolve(), args.probes)
