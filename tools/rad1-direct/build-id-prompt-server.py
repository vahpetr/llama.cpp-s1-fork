#!/usr/bin/env python3
"""[TAG_S1_RAD_V85] Relink the 0621 text server and driver with 0624 and optional 0625."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess as sp

HERE = Path(__file__).resolve().parent
SERVER = "bin/radiance"
MAIN = "core/main.cpp"


def helper(name, expected):
    path = HERE/name
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"unexpected helper {name}")
    return runpy.run_path(str(path))


def build(base, out, aligned):
    ids = helper("build-id-prompt.py", "561a171f7e11d40c3c22e774da25e7dd6dda5712fa21c5b264eabc9293163a56")
    check, verify = ids["check"], ids["verify"]
    root = base/"model-src"
    verify(root/MAIN, "0e3c32d26809851b4243342246ce53c6f3aa8eb66e3e15d82712440c8c4afc8d")
    os.environ.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="",
                      GPU_DEVICE_ORDINAL="")
    # Keep the original three-object rebuild and its benchmark harness unchanged.
    with contextlib.redirect_stdout(io.StringIO()):
        ids["build"](base, out, None)

    def tool(name):
        prefix = name + ":FILEPATH="
        path, = (s[len(prefix):] for s in (base/"CMakeCache.txt").read_text().splitlines()
                 if s.startswith(prefix))
        return path

    commands = {c["file"]: shlex.split(c["command"])
                for c in json.loads((base/"compile_commands.json").read_bytes())}
    libs = {"core/"+lib: out/lib for lib in ("librad_core.a", "librad_json.a")}
    files = [ids["EXE"], SERVER]

    def link(target, source, replacements):
        raw = sp.check_output([tool("CMAKE_MAKE_PROGRAM"), "-t", "commands", target], cwd=base, text=True)
        cmd = shlex.split(raw.splitlines()[-1])
        obj = commands[str(root/source)][-3]
        check(cmd[:2] == [":", "&&"] and cmd[-2:] == ["&&", ":"] and cmd.count(obj) == 1
              and all(cmd.count(k) == 1 for k in replacements) and cmd.count("-o") == 1
              and cmd[cmd.index("-o")+1] == target, "unexpected link command")
        dest = out/target
        dest.parent.mkdir(parents=True, exist_ok=True)
        replace = {**replacements, target: dest}
        for arg in cmd:
            if "--dependency-file" in arg:
                check(arg.startswith(("--dependency-file=", "-Wl,--dependency-file=")), "unexpected depfile")
                replace[arg] = arg.split("=")[0]+"="+str(out/(dest.name+".d"))
        sp.run([replace.get(a, a) for a in cmd[2:-2]], cwd=base, check=True)

    if aligned:
        # Reuse the exact four source checks. The standalone 0625 driver pins a different
        # archive, without 0624, so it cannot be substituted into this pair.
        m5 = helper("build-m5-aligned.py", "503c0bf9c11713e1cd6a3a26ffc55b44dd72779586b0c274bd17eb54e2a02fbf")
        src = out/"src"
        patch = HERE/"aligned.patch"
        verify(patch, "97771e308f80e79901f117cf99b69119987ce25ea7470cd8aa896fafdc67955b")
        for name, (original, _) in m5["SOURCES"].items():
            verify(root/name, original)
            (src/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root/name, src/name)
        sp.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", patch], cwd=src, check=True)
        for name, (_, expected) in m5["SOURCES"].items():
            verify(src/name, expected)

        def compile_one(name):
            source = root/name
            cmd = commands[str(source)]
            check(cmd[-4] == "-o" and cmd[-2:] == ["-c", str(source)] and
                  not {"-MD", "-MMD", "-MF"}.intersection(cmd), "unexpected compile command")
            obj = out/(source.name+".o")
            sp.run([*cmd[:-4], "-I"+str(source.parent), "-ffile-prefix-map="+str(src)+"=/radiance",
                    "-o", obj, "-c", src/name], cwd=base, check=True)
            return obj

        core = libs[m5["ARCHIVE"]]
        ar = tool("CMAKE_AR")
        members = sp.check_output([ar, "t", core], text=True).splitlines()
        objects = [compile_one(k) for k in m5["CORE"]]
        check(all(members.count(o.name) == 1 for o in objects), "ambiguous archive member")
        sp.run([ar, "rcs", core, *objects], check=True)
        check(sp.check_output([ar, "t", core], text=True).splitlines() == members, "archive order changed")
        plugin = m5["PLUGIN"]
        link(m5["ARCH"], plugin, {commands[str(root/plugin)][-3]: compile_one(plugin)})
        link(ids["EXE"], ids["DRIVER"], libs)
        files.append(m5["ARCH"])
    link(SERVER, MAIN, libs)
    ledger = "".join(f"{hashlib.sha256((out/k).read_bytes()).hexdigest()}  {k}\n" for k in files)
    (out/"runtime.sha256").write_text(ledger)
    print(ledger, end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("base", type=Path, help="trusted 0621 --targets Ninja build")
    cli.add_argument("out", type=Path, help="new directory outside the base build")
    cli.add_argument("--aligned", action="store_true", help="experimental Mistral 5 Nano pair only")
    args = cli.parse_args()
    build(args.base.resolve(strict=True), args.out.resolve(), args.aligned)
