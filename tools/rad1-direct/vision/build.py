"""Пересборка мультимедийной части сервера из дерева сборки v85."""
from pathlib import Path
import hashlib, json, os, shlex, shutil, subprocess as sp, sys

root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
base=root/'base'
fast=root/'fast'
os.environ.update(HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
commands={row["file"]:shlex.split(row["command"]) for row in json.loads((base/'compile_commands.json').read_bytes())}
cache=dict(line.split('=',1) for line in (base/'CMakeCache.txt').read_text().splitlines() if ':FILEPATH=' in line)
def run(*args):
    sp.run(args,cwd=base,check=True)
archive=out/'librad_core.a'
shutil.copyfile(fast/archive.name,archive)
for name in ['media.cpp','mp4.cpp']:
    src=base/'model-src/core/mm'/name
    cmd=commands[str(src)]
    if not (cmd[-4]=='-o' and cmd[-2:]==['-c',str(src)]): raise ValueError("Unexpected compile command")
    obj=out/(name+'.o')
    run(*cmd[:-4],'-DRAD_HAVE_FFMPEG=1','-I'+str(out/'ffmpeg-8.1.3'),'-o',obj,'-c',src)
    run('ar','rcs',archive,obj)
for target in ['bin/radiance','bin/llama-rad1-direct']:
    args=shlex.split(sp.check_output([cache['CMAKE_MAKE_PROGRAM:FILEPATH'],'-t','commands',target],cwd=base,text=True).splitlines()[-1])
    if not (args[:2]==[':', '&&'] and args[-2:]==['&&',':']): raise ValueError("Unexpected linker command")
    dest=out/Path(target).name
    mapping={target:dest,'core/librad_core.a':archive,'core/librad_json.a':fast/'librad_json.a'}
    for a in args:
        if '--dependency-file=' in a: mapping[a]=a.split('=')[0]+'='+str(dest)+'.d'
    libs=[out/'lib'/('lib'+stem) for stem in ['avformat.so.62','avcodec.so.62','swscale.so.9','swresample.so.6','avutil.so.60']]
    if target=="bin/radiance":
        run("g++","-I"+str(base/"model-src/core"),"-c",out/"test.cpp","-o",out/"test.o")
        testmap={**mapping,"core/CMakeFiles/radiance.dir/main.cpp.o":out/"test.o",target:out/"test"}
        run(*(testmap.get(a,a) for a in args[2:-2]),*libs)
    run(*(mapping.get(a,a) for a in args[2:-2]),*libs)
    print(hashlib.sha256(dest.read_bytes()).hexdigest(),dest.name)
