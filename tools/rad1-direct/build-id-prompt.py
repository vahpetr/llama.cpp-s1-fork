"""[TAG_RAD1_ID_PROMPT] DIAG 0624. Isolated rebuild of three 0621 --targets objects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess as sp

HERE = Path(__file__).resolve().parent
SOURCES = {
    "core/util/json.cpp": "45920c5f1c310bebb9151b0338eeecb60f0b4a3be9e7d1653f2f3e1e56dbbdee",
    "core/server/oai.cpp": "0ddd51d43e05cc4f319d6516881c2110ed445965c91addbfe0a0325f871f42a9",
    "core/server/oai_priv.h": "0a8b569cf0aad05ee472366b559d2aa64efef9083e182784d0f5edcf24ffd214",
    "core/server/server.cpp": "a04f336967ac97621fc14353631c3d534c778db09ab22a165816b13883b7f497",
}
DRIVER = "s1-direct/driver.cpp"
EXE = "bin/llama-rad1-direct"
SESSION = {
    "session.h": "bad4801f14a2702cb24f44a2135678dee8c5569dbc9ba7862f2cfd4c4aac2741",
    "session-replay.h": "523d1e1c59e63ab8bb1eaa36343b574f9e5f3eb84f9ae075856cdb3abaed9ffb",
    "driver.cpp": "42a89275cffa445f48f6cf7e90fa724337d0de6e4c1b72e51acc48be48017af1",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, expected):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"source mismatch {path}")


def build(base, out, session):
    for tree in (base, session):
        check(not tree or (tree != out and tree not in out.parents), "choose a separate output")
    root = base/"model-src"
    verify(root/DRIVER, "66054860ff06516c33f1b3fc6cab920489713c2995213bdfd85ba4e214a18cf5")
    patch = HERE/"id-prompt.patch"
    verify(patch, "5a3a473f87d71a156d2a44220f5ea1a92679f1fdec3c0a30e84b818422e3093a")
    if session:
        for name, sha in SESSION.items():
            verify(session/"src"/name, sha)
    out.mkdir(parents=True, exist_ok=False)
    (out/"bin").mkdir()
    src = out/"src"
    for name, sha in SOURCES.items():
        verify(root/name, sha)
        (src/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/name, src/name)
    sp.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", patch], cwd=src, check=True)

    def tool(name):
        prefix = name + ":FILEPATH="
        value, = (s[len(prefix):] for s in (base/"CMakeCache.txt").read_text().splitlines()
                  if s.startswith(prefix))
        return value

    commands = {c["file"]: shlex.split(c["command"])
                for c in json.loads((base/"compile_commands.json").read_bytes())}
    driver = commands[str(root/DRIVER)]
    obj = driver[driver.index("-o") + 1]
    raw = sp.check_output([tool("CMAKE_MAKE_PROGRAM"), "-t", "commands", EXE], cwd=base, text=True)
    link = shlex.split(raw.splitlines()[-1])
    check(link[:2] == [":", "&&"] and link[-2:] == ["&&", ":"] and link.count(obj) == 1
          and link.count("-o") == 1 and link[link.index("-o")+1] == EXE, "unexpected link command")

    def compile_one(name, file, target, includes):
        cmd = commands[str(root/name)]
        check(cmd[-4] == "-o" and cmd[-2:] == ["-c", str(root/name)]
              and not {"-MF", "-MD", "-MMD"}.intersection(cmd), "unexpected compile command")
        sp.run([*cmd[:-4], *includes, f"-ffile-prefix-map={src}=/radiance", "-o", target,
                "-c", file], cwd=base, check=True)

    changed = {}
    for kind, members in (("core", ["server/oai.cpp", "server/server.cpp"]), ("json", ["util/json.cpp"])):
        lib = f"core/librad_{kind}.a"
        check(link.count(lib) == 1, "unexpected archive link")
        archive = changed[lib] = out/Path(lib).name
        shutil.copyfile(base/lib, archive)
        names = sp.check_output([tool("CMAKE_AR"), "t", archive], text=True).splitlines()
        for member in members:
            target = out/(Path(member).name + ".o")
            check(names.count(target.name) == 1, f"ambiguous member {target.name}")
            compile_one("core/"+member, src/"core"/member, target, ["-I"+str((root/"core"/member).parent)])
            sp.run([tool("CMAKE_AR"), "rcs", archive, target], check=True)

    def relink(main, binary, libs):
        replace = {**libs, obj: main, EXE: out/"bin"/binary}
        args = ["--dependency-file="+str(out/(binary+".d")) if a.startswith("--dependency-file=")
                else replace.get(a, a) for a in link[2:-2]]
        sp.run(args, cwd=base, check=True)
        print(hashlib.sha256((out/"bin"/binary).read_bytes()).hexdigest(), "bin/"+binary)

    relink(session/"driver.o" if session else obj, Path(EXE).name, changed)
    if session:
        probe = out/"test-id-prompt.o"
        compile_one(DRIVER, HERE/"test-id-prompt.cpp", probe, ["-I"+str(session/"src")])
        relink(probe, "test-control", {})
        relink(probe, "test-id-prompt", changed)


def compare(out, config):
    expected = None
    samples = {"control": [], "id-prompt": []}
    with (out/"samples.jsonl").open("x") as log:
        for arm in ("control", "id-prompt", "id-prompt", "control") * 3:
            raw = sp.check_output([out/"bin"/("test-"+arm), config])
            result = json.loads(raw)
            checks = result.pop("checks")
            keys = [(r["n"], r["hash"], r["bytes"]) for r in result["trials"]]
            if expected is None:
                expected = checks, keys
            check(expected == (checks, keys), "different parse, response, error or session")
            check([k[0] for k in keys] == [4096, 261292, 523433, 785578, 1047721] and
                  keys[-1][1] == "45be26d8c0b4dafa", "wrong fixture")
            check(all(r["calls"] == int(arm == "control") for r in result["trials"]), "decode count")
            samples[arm].append(result)
            print(json.dumps(dict(arm=arm, **result)), file=log, flush=True)
    print("Differential checks passed. Times in ms, one warmup, six paired samples.")
    for arm, runs in samples.items():
        print(arm, "peak RSS KiB", max(r["rss_kib"] for r in runs))
        for rows in zip(*(r["trials"] for r in runs)):
            print(rows[0]["n"], {k:round(statistics.median(r[k] for r in rows), 4)
                                 for k in ("body_ms", "json_ms", "decode_ms", "submit_ms")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="completed 0621 --targets build")
    parser.add_argument("out", type=Path, help="new directory")
    parser.add_argument("--session", type=Path, help="use 0623 session object and build CPU probes")
    parser.add_argument("--bench", type=Path, help="run paired CPU probes with Flash-Next YAML")
    opts = parser.parse_args()
    check(not opts.bench or opts.session, "--bench needs --session")
    os.environ.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    build(opts.base.resolve(), opts.out.resolve(), opts.session and opts.session.resolve())
    if opts.bench:
        compare(opts.out.resolve(), opts.bench.resolve())
