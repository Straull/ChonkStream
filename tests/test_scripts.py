#!/usr/bin/env python3
"""uninstall.ps1, update.ps1, start.ps1, doctor.ps1 and the scripts of tools/ for storage and the toolchain on invented folders (Windows, standard library only).

    python tests\\test_scripts.py

Everything happens in a temporary folder with small invented files: no engine, no model, no network. The main point is what
uninstall.ps1 and storage.ps1 must NOT delete: the release ZIP has no folder of its own, so it can be unpacked into a folder
full of other things, and the toolchain can live in a folder with other projects."""
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok else "\n      " + str(info)[-3000:]))


def put(base, *names, data=b"x"):
    for n in names:
        p = os.path.join(base, n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)


def files(base):
    """Relative paths of every file, links not followed."""
    out = set()
    for d, sub, names in os.walk(base):
        sub[:] = [s for s in sub if not os.path.isjunction(os.path.join(d, s))]
        out |= {os.path.relpath(os.path.join(d, n), base) for n in names}
    return out


def read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8-sig") as f:
        return f.read()


# An engine of somebody else may be running on this PC, and there is nobody to answer: both are replaced for the test.
PRELUDE = "function global:Get-Process { }; function global:Read-Host([string]$q) { \"Q $q\" | Out-Host; '%s' }; "


def ps(script, *args, answer="y", before="", env=None, cwd=None):
    e = {k: v for k, v in os.environ.items() if k.upper() not in ("PSMODULEPATH", "NC_CKPT", "NC_TC", "NC_EXPFILE", "NC_EXPFILE2", "NC_API_KEY")}
    e.update(env or {})
    line = PRELUDE % answer + before + "& '%s' %s; exit $LASTEXITCODE" % (script, " ".join(args))
    p = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", line], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300, stdin=subprocess.DEVNULL, env=e, cwd=cwd)
    return p.returncode, p.stdout + p.stderr


def staged():
    """The files the release workflow puts into the ZIP."""
    y = read(".github/workflows/release.yml")
    out = {m.split("'")[0] for m in re.findall(r"\(Join-Path \$stage '([^']+\.[A-Za-z]+)'\)", y)}
    out |= set(re.search(r"foreach \(\$f in @\(('install\.ps1'.*?)\)\)", y).group(1).replace("'", "").split(", "))
    out |= {"tools\\" + f for f in re.search(r"foreach \(\$f in @\(('get_nvrtc.*?)\)\)", y).group(1).replace("'", "").split(", ")}
    out |= {"docs\\" + f for f in re.search(r"foreach \(\$d in @\((.*?)\)\)", y).group(1).replace("'", "").split(", ")}
    out |= {"python\\" + f for f in files(os.path.join(ROOT, "python")) if "__pycache__" not in f}
    return {f for f in out if f}


def release_tree(root):
    """An installation like the one the ZIP makes: the real texts, invented programs, and an install.ps1 with a tiny model."""
    for f in staged():
        src = os.path.join(ROOT, f)
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(os.path.join(root, f)), exist_ok=True)
            shutil.copyfile(src, os.path.join(root, f))
        else:
            put(root, f)
    p = os.path.join(root, "install.ps1")
    with open(p, encoding="utf-8-sig") as f:
        s = re.sub(r"Size = \[long\]\d+", "Size = [long]4", f.read())
    with open(p, "w", encoding="utf-8-sig") as f:
        f.write(s)


MODEL = ["consolidated-0000%d-of-00004.safetensors" % i for i in (1, 2, 3, 4)] + ["consolidated.safetensors.index.json", "params.json", "tekken.json"]


def test_uninstall(tmp):
    text = read("uninstall.ps1")
    known = set(re.findall(r"'([^']+)'", text[text.index("$ReleaseText = "):text.index("# Each text of a release")]))
    check("the list of uninstall.ps1 is the one of the release workflow", known == staged(), known ^ staged())
    mark = re.search(r"\$TextMark = '(.*)'", text).group(1)
    none = [f for f in staged() if os.path.isfile(os.path.join(ROOT, f)) and not re.search(mark, read(f))]
    check("every text of a release is recognised as ours", not none, none)

    def body(name, s):
        i = s.index("function " + name)
        return s[i:s.index("\n}\n", i)] if "\n" in s[i:s.index("}", i)] else s[i:s.index("\n", i)]
    st = read("tools/storage.ps1")
    check("uninstall.ps1 and storage.ps1 share their rules", all(body(n, text) == body(n, st) for n in ("Test-Link", "Get-TreeFiles", "Get-ToolchainParts"))
          and re.search(r"\$CacheFile = .*", text).group(0) == re.search(r"\$CacheFile = .*", st).group(0))
    named = re.search(r"\$DataFolders = '\((.*)\)'", text).group(1).split("|")
    check("both know the same folders of a data folder", re.findall(r"'([\w-]+)'", re.search(r"foreach \(\$n in @\(('workspace'.*?)\)\)", st).group(1)) == named, named)

    def tree(name):
        """A release unpacked into a folder in use, with a model, chats, a toolchain in a folder of projects, and links."""
        base = os.path.join(tmp, name)
        root, tc, out = os.path.join(base, "Down loads"), os.path.join(base, "dev"), os.path.join(base, "elsewhere")
        release_tree(root)
        theirs = ["thesis.docx", "Photos\\wedding.jpg", "docs\\thesis.md", "tools\\mine.ps1", "tools\\sub\\a.txt", "data\\sheet.xlsx", "data\\logs\\mine.log", "logs\\mine.log",
                  "data\\downloads\\film.mkv", "dist\\mine.exe", "dist\\data\\mine.txt", "build\\obj\\src_mine.o", "build\\app.exe", "bench\\results\\20261223-101010\\r.json", "python\\script.py",
                  "models\\nano\\note.txt", "models\\other\\params.json", "game.ses", "kernel-cache\\a.bin", "nc.toml", "sessions\\talk.ses", "web\\index.html", "dist\\usage-stats.bin", "dist\\kernel-cache\\mine.txt"]
        put(root, *theirs)
        put(root, "LICENSE", data=b"The licence of another program")                     # not overwritten when the ZIP was unpacked
        theirs.append("LICENSE")
        put(root, "start.settings.json", data=('{"ModelDir": "", "ToolchainDir": "%s"}' % tc.replace("\\", "\\\\")).encode())
        engine = ["install.state.json", "logs\\engine.log", "logs\\engine.prev.log", "logs\\install.log", "dist\\nvrtc64_120_0.dll", "dist\\nvrtc-builtins64_129.dll", "dist\\NVIDIA-NVRTC-License.txt",
                  "data\\previous-version\\rollback.json", "data\\previous-version\\files\\start.ps1", "data\\downloads\\ChonkStream-v1.3.0-win-x64.zip", "extra\\from-the-list.txt", "bugreport-20261223-101010\\logs.txt"]
        put(root, *engine)
        put(root, "data\\installed-files.json", data=rb'{"files": ["extra\\from-the-list.txt", "..\\elsewhere\\keep.txt", "data\\sheet.xlsx", "C:\\Windows\\win.ini", "start.ps1"]}')
        cache = ["dist\\kernel-cache\\.metadata", "dist\\kernel-cache\\0a\\" + "0123456789abcdef" * 2 + ".bin"]
        put(root, *cache)
        put(root, "data\\experts.ncx", "data\\experts.ncx.sha256.json", "data\\experts-guess.bin", "data\\experts-guess.bin.part", "dist\\data\\experts-guess.bin")
        chats = ["dist\\data\\workspace\\conversations\\c1.json", "dist\\data\\runs\\r.jsonl", "dist\\data\\mcp.json", "dist\\data\\tools.json"]
        put(root, *chats)
        put(root, "saved.ses", data=b"NCSESS1\nabc")
        put(root, "dist\\usage.bin", data=b"NCUSAGE1abc")
        put(root, *["models\\nano\\" + m for m in MODEL[:6]], data=b"1234")
        put(root, "models\\nano\\" + MODEL[6] + ".part", data=b"12")
        put(out, "keep.txt", "llvm\\keep.c")
        for ln in ("linked", "dist\\data\\workspace\\linked", "docs\\linked"):
            subprocess.run(["cmd", "/c", "mklink", "/J", os.path.join(root, ln), out], check=True, stdout=subprocess.DEVNULL)
        put(tc, "llvm-mingw\\bin\\clang++.exe", "llvm-mingw\\LICENSE.TXT", "llvm-mingw\\lib\\a\\b.a", "nvrtc\\nvrtc64_120_0.dll", "llvm-mingw-20261215-ucrt-x86_64.zip.part", "llvm-mingw-20261215-ucrt-x86_64.part\\bin\\ld.exe")
        dev = ["my-project\\main.c", "notes.txt", "llvm-mingw\\my-patches\\p.diff", "nvrtc\\mine.dll", "venv\\pyvenv.cfg", "venv\\Lib\\site-packages\\flask-3.dist-info\\RECORD"]
        put(tc, *dev)
        subprocess.run(["cmd", "/c", "mklink", "/J", os.path.join(tc, "llvm-mingw\\lib\\linked"), out], check=True, stdout=subprocess.DEVNULL)
        return base, root, tc, out, set(theirs), set(dev), set(engine), set(cache), set(chats)

    env = {"LOCALAPPDATA": os.path.join(tmp, "appdata")}
    small = "Programs\\ChonkStream Python\\"
    put(env["LOCALAPPDATA"], *(small + "0123456789abcdef\\" + n for n in ("python.exe", "python314.dll", "_decimal.pyd", "python314.zip", "python314._pth")), small + "0123456789abcdef\\mine.txt", small + "mine\\python.exe", "Programs\\Other\\a.exe")
    base, root, tc, out, theirs, dev, engine, cache, chats = tree("yes")
    before = files(base)
    code, o = ps(os.path.join(root, "uninstall.ps1"), "-DryRun", "-List", "-Remove", "'Program,Sessions,Model'", env=env)
    check("a dry run deletes nothing", code == 0 and files(base) == before, o)
    code, o = ps(os.path.join(root, "uninstall.ps1"), env=env)
    check("yes to every question: exactly the files of others are left", code == 0 and files(root) == theirs, (code, files(root) ^ theirs, o))
    check("the small copy of Python goes, and nothing else beside it", files(env["LOCALAPPDATA"]) == {small + "0123456789abcdef\\mine.txt", small + "mine\\python.exe", "Programs\\Other\\a.exe"}, files(env["LOCALAPPDATA"]))
    check("the files behind links are left, and the links", files(out) == {"keep.txt", "llvm\\keep.c"} and all(os.path.isjunction(os.path.join(root, x)) for x in ("linked", "dist\\data\\workspace\\linked", "docs\\linked")), o)
    check("the projects beside the toolchain are left", files(tc) == dev, (files(tc) ^ dev, o))
    check("uninstall.ps1 says where the chats are", "group Sessions" in o and "Delete the saved conversation" not in o, o)
    check("what stays is named", all(w in o for w in ("thesis.docx", "Photos\\", "sheet.xlsx", "my-project", "LICENSE", "linked\\")), o)

    base, root, tc, out, theirs, dev, engine, cache, chats = tree("program")
    code, o = ps(os.path.join(root, "uninstall.ps1"), "-Remove", "Program", "-Yes", env=env)
    keep = theirs | chats | {"saved.ses", "dist\\usage.bin"} | {"models\\nano\\" + m for m in MODEL[:6]} | {"models\\nano\\" + MODEL[6] + ".part"}
    check("Program keeps the model without a remembered folder, and the chats", code == 0 and files(root) == keep, (code, files(root) ^ keep, o))

    # a file in use: the script and its lists stay for a second run
    root = os.path.join(tmp, "locked")
    release_tree(root)
    hold = open(os.path.join(root, "dist", "nc.exe"), "rb")                             # Python opens without FILE_SHARE_DELETE
    code, o = ps(os.path.join(root, "uninstall.ps1"), "-Remove", "Engine", "-Yes", "-ToolchainDir", "'%s'" % os.path.join(tmp, "none"), env=env)
    hold.close()
    check("a file in use: uninstall.ps1 stays", code == 1 and files(root) == {"dist\\nc.exe", "uninstall.ps1"}, (code, files(root), o))
    code, o = ps(os.path.join(root, "uninstall.ps1"), "-Remove", "Engine", "-Yes", "-ToolchainDir", "'%s'" % os.path.join(tmp, "none"), env=env)
    check("the second run finishes", code == 0 and not files(root), (code, files(root), o))

    code, o = ps(os.path.join(root, "uninstall.ps1") if os.path.exists(os.path.join(root, "uninstall.ps1")) else os.path.join(ROOT, "uninstall.ps1"), "-DryRun", "-ModelDir", "'%s\" -DryRun'" % tmp, env=env)
    check("a path with a quote in it is refused in plain words", code == 1 and "double quote" in o, (code, o))

    # the sources (a checkout or the repository ZIP): only the build outputs
    root = os.path.join(tmp, "sources")
    src = ["src\\main.cpp", "src\\common\\version.h", "README.md", "bench\\run_bench.ps1", "build\\notes.txt", "build\\night\\report.txt", "data\\sheet.xlsx"]
    put(root, *src)
    shutil.copyfile(os.path.join(ROOT, "uninstall.ps1"), os.path.join(root, "uninstall.ps1"))
    shutil.copyfile(os.path.join(ROOT, "build.ps1"), os.path.join(root, "build.ps1"))
    put(root, "build\\nc.exe", "build\\obj\\src_main.o", "build\\obj\\src_main.o.log", "build\\obj\\flags.txt", "build\\t_tok.exe", "dist\\nc.exe", "dist\\python\\chonkstream\\client.py",
        "bench\\results\\20261223-101010\\r.json", data=b"ChonkStream")
    code, o = ps(os.path.join(root, "uninstall.ps1"), "-Remove", "Engine", "-Yes", "-ToolchainDir", "'%s'" % os.path.join(tmp, "none"), env=env)
    want = set(src) | {"uninstall.ps1", "build.ps1"}
    check("with the sources in the folder only build outputs go", code == 0 and files(root) == want and "src\\" not in o, (code, files(root) ^ want, o))


def expert(magic):
    return magic + struct.pack("<I", 1 if magic == b"NCEXPREC" else 2) + b"\0" * 12 + b"COMP" + b"\0" * 4068


def test_storage(tmp):
    root, tc = os.path.join(tmp, "st"), os.path.join(tmp, "st-dev")
    release_tree(root)
    ours = ["logs\\engine.log", "dist\\kernel-cache\\0a\\0123456789abcdef.bin"]
    mine = ["logs\\mine.log", "logs\\old\\a.log", "build\\obj\\a.o", "build\\app.exe", "bench\\results\\a.csv", "dist\\kernel-cache\\mine.txt"]
    put(root, *ours, *mine)
    put(tc, "llvm-mingw\\bin\\clang++.exe", "nvrtc\\nvrtc64_120_0.dll", "my-project\\main.c")
    before = files(root)
    env = {"LOCALAPPDATA": os.path.join(tmp, "appdata2")}
    small = "Programs\\ChonkStream Python\\0123456789abcdef\\"
    put(env["LOCALAPPDATA"], small + "python.exe", small + "python314.zip", small + "mine.txt")
    code, o = ps(os.path.join(root, "tools\\storage.ps1"), "-Reclaim", "'Safe,SmallPython,Build,Toolchain'", "-Yes", "-ToolchainDir", "'%s'" % tc, env=env)
    check("storage.ps1 -Reclaim deletes only what is ours", code == 0 and files(root) == before - set(ours) and files(tc) == {"my-project\\main.c"} and files(env["LOCALAPPDATA"]) == {small + "mine.txt"}, (code, files(root) ^ before, files(tc), o))

    # -MoveData stopped between the two files, then the same command again
    dst = os.path.join(tmp, "moved")
    put(root, "data\\experts.ncx", data=expert(b"NCEXPREC"))
    put(root, "data\\experts2.ncx", data=expert(b"NCEXPRC2"))
    settings = os.path.join(root, "start.settings.json")
    cut = os.path.join(root, "tools", "storage_cut.ps1")
    s = read("tools/storage.ps1")
    with open(cut, "w", encoding="utf-8-sig") as f:
        f.write(s.replace("    $part = \"$Dst.part\"\n", "    $part = \"$Dst.part\"\n    if ($Src -like '*experts2.ncx') { exit 9 }\n"))
    code, o = ps(cut, "-MoveData", "-Destination", "'%s'" % dst, "-Copy", "-Yes", env=env)
    with open(settings, encoding="utf-8-sig") as f:
        t = f.read()
    check("a stop between two moves: the first file is remembered already", code == 9 and "moved\\\\experts.ncx" in t, (code, t, o))
    os.remove(settings)                                                                  # as storage.ps1 of 1.3.0 left it
    code, o = ps(os.path.join(root, "tools\\storage.ps1"), "-MoveData", "-Destination", "'%s'" % dst, "-Copy", "-Yes", env=env)
    with open(settings, encoding="utf-8-sig") as f:
        t = f.read()
    check("the same command again finds the file moved before", code == 0 and "moved\\\\experts.ncx" in t and "moved\\\\experts2.ncx" in t, (code, t, o))

    # -IncludeModel takes the model only; a relative -Destination is meant from the folder of PowerShell, not of the process
    root, m, home, big = (os.path.join(tmp, x) for x in ("st2", "st2 models", "st2-home", "st2-big"))
    release_tree(root)
    put(m, *MODEL, data=b"1234")
    put(m, MODEL[0] + ".part", "another-model-Q4.gguf", "my thesis.docx", "params.json.old", "sub\\a.txt")
    os.makedirs(home)
    os.makedirs(big)
    code, o = ps(os.path.join(root, "tools\\storage.ps1"), "-MoveData", "-Destination", "nc-data", "-IncludeModel", "-Yes", "-ModelDir", "'%s'" % m, before="Set-Location '%s'; " % big, env=env, cwd=home)
    check("storage.ps1 -IncludeModel leaves the other files of the folder and names them", code == 0 and files(m) == {"another-model-Q4.gguf", "my thesis.docx", "params.json.old", "sub\\a.txt"} and "my thesis.docx" in o, (code, files(m), o))
    check("a relative -Destination is meant from the folder of PowerShell", files(big) == {"nc-data\\model\\" + f for f in MODEL + [MODEL[0] + ".part"]} and not files(home), (files(big), files(home), o))


def test_update(tmp):
    root, new = os.path.join(tmp, "upd"), os.path.join(tmp, "upd-new")
    for d, v in ((root, "9.0.0"), (new, "9.1.0")):
        release_tree(d)
        put(d, "CHANGELOG.md", data=("# Changelog\n\n## %s\n" % v).encode())
        put(d, "dist\\nc.exe", "dist\\experts-topics.bin", "README.md", data=v.encode())
    put(new, "tools\\new.txt")
    zp = os.path.join(tmp, "ChonkStream-v9.1.0-win-x64.zip")
    with zipfile.ZipFile(zp, "w") as z:
        for f in files(new):
            z.write(os.path.join(new, f), f)
    with open(zp, "rb") as f:
        put(tmp, os.path.basename(zp) + ".sha256", data=(hashlib.sha256(f.read()).hexdigest() + "  " + os.path.basename(zp)).encode())
    old = {f: open(os.path.join(root, f), "rb").read() for f in files(root)}
    script = os.path.join(root, "update.ps1")
    # the window is closed when the engine is about to be copied
    cut = "function global:Copy-Item([string]$LiteralPath, [string]$Destination, [switch]$Force) { if ($LiteralPath -like '*update-staging*nc.exe') { [Environment]::Exit(7) }; [IO.File]::Copy($LiteralPath, $Destination, $true) }; "
    code, o = ps(script, "'%s'" % zp, "-Yes", before=cut)
    mixed = open(os.path.join(root, "dist\\nc.exe")).read() == "9.0.0" and b"9.1.0" in open(os.path.join(root, "CHANGELOG.md"), "rb").read()
    check("(the update is cut half-way)", code == 7 and mixed, (code, o))
    save = os.path.join(tmp, "upd-save")
    shutil.copytree(root, save)
    code, o = ps(script, "'%s'" % zp, "-Yes")
    check("the next run says so and finishes it", code == 0 and "did not finish" in o and open(os.path.join(root, "dist\\nc.exe")).read() == "9.1.0" and not os.path.exists(os.path.join(root, "data\\update-in-progress.json")), (code, o))
    check("the library of routings beside nc.exe is updated with it", open(os.path.join(root, "dist\\experts-topics.bin")).read() == "9.1.0")
    code, o = ps(script, "-Rollback", "-Yes")
    got = {f: open(os.path.join(root, f), "rb").read() for f in files(root)}
    check("and -Rollback still gives the first version back, whole", code == 0 and got == old, (code, {f for f in set(got) | set(old) if got.get(f) != old.get(f)}, o))
    code, o = ps(os.path.join(save, "update.ps1"), "-Rollback", "-Yes")
    got = {f: open(os.path.join(save, f), "rb").read() for f in files(save) if not f.startswith("data\\update-staging")}
    check("-Rollback right after the cut does the same", code == 0 and got == old, (code, {f for f in set(got) | set(old) if got.get(f) != old.get(f)}, o))

    # -Rollback cut just before the engine: announced, no update before it is finished, and nothing is lost
    code, o = ps(script, "'%s'" % zp, "-Yes")
    code2, o2 = ps(script, "-Rollback", "-Yes", before=cut.replace("*update-staging*nc.exe", "*previous-version*files*nc.exe"))
    check("(-Rollback is cut half-way)", code == 0 and code2 == 7 and open(os.path.join(root, "dist\\nc.exe")).read() == "9.1.0" and b"9.0.0" in open(os.path.join(root, "CHANGELOG.md"), "rb").read(), (code, code2, o2))
    m = os.path.join(tmp, "upd-model")
    put(m, *MODEL)
    code, o = ps(os.path.join(root, "start.ps1"), "-PrintOnly", "-ModelDir", "'%s'" % m)
    check("start.ps1 announces a cut -Rollback", "-Rollback  did not finish" in o, o)
    code, o = ps(script, "'%s'" % zp, "-Yes")
    check("no update before the -Rollback is finished", code == 1 and "Finish it first" in o and os.path.exists(os.path.join(root, "data\\previous-version\\rollback.json")), (code, o))
    code, o = ps(script, "-Rollback", "-Yes")
    got = {f: open(os.path.join(root, f), "rb").read() for f in files(root)}
    check("-Rollback again gives the first version back, whole", code == 0 and got == old, (code, {f for f in set(got) | set(old) if got.get(f) != old.get(f)}, o))

    # a -Rollback that can never finish (its backup lost a file): -Force with a ZIP is the way out
    ps(script, "'%s'" % zp, "-Yes")
    os.remove(os.path.join(root, "data\\previous-version\\files\\dist\\nc.exe"))
    code, o = ps(script, "-Rollback", "-Yes")
    code2, o2 = ps(script, "'%s'" % zp, "-Yes")
    code3, o3 = ps(script, "'%s'" % zp, "-Yes", "-Force")
    check("a -Rollback that cannot finish does not close the way for ever: -Force", code == 1 and code2 == 1 and "-Force" in o2 and code3 == 0 and not os.path.exists(os.path.join(root, "data\\update-in-progress.json"))
          and b"9.1.0" in open(os.path.join(root, "CHANGELOG.md"), "rb").read(), (code, code2, code3, o, o2, o3))
    shutil.rmtree(root)
    for f, data in old.items():
        put(root, f, data=data)

    # the model was moved after the update: -Rollback leaves the places as they are now
    settings = os.path.join(root, "start.settings.json")
    put(root, "start.settings.json", data=b'{"ModelDir": "C:\\\\old", "ExpertFile": ""}')
    ps(script, "'%s'" % zp, "-Yes")
    with open(settings, encoding="utf-8-sig") as f:
        now = json.load(f)
    with open(settings, "w") as f:
        json.dump(dict(now, ModelDir="E:\\new", ExpertFile="E:\\new\\experts.ncx", Added=1), f)
    code, o = ps(script, "-Rollback", "-Yes")
    with open(settings, encoding="utf-8-sig") as f:
        now = json.load(f)
    check("-Rollback keeps the places of files that were moved since, and undoes the rest", code == 0 and now == {"ModelDir": "E:\\new", "ExpertFile": "E:\\new\\experts.ncx"}, (code, now, o))
    os.remove(settings)

    # a file in use during -Rollback: the same rule
    ps(script, "'%s'" % zp, "-Yes")
    used = cut.replace("*update-staging*nc.exe", "*previous-version*files*nc.exe").replace("[Environment]::Exit(7)", "throw 'in use'")
    code, o = ps(script, "-Rollback", "-Yes", before=used)
    code2, o2 = ps(script, "'%s'" % zp, "-Yes")
    check("a -Rollback with a file in use keeps its backup until it is finished", code == 1 and code2 == 1 and "Finish it first" in o2, (code, code2, o, o2))
    code, o = ps(script, "-Rollback", "-Yes")
    check("and then succeeds", code == 0 and open(os.path.join(root, "dist\\nc.exe")).read() == "9.0.0", (code, o))

    # an installation from the repository ZIP
    src, new = os.path.join(tmp, "upd-src"), os.path.join(tmp, "upd-src-new")
    for d, v in ((src, "9.0.0"), (new, "9.1.0")):
        release_tree(d)
        put(d, "CHANGELOG.md", data=("# Changelog\n\n## %s\n" % v).encode())
        put(d, "src\\common\\version.h", data=('#define NC_VERSION "%s"\n' % v).encode())
        put(d, "build.ps1")
    code, o = ps(os.path.join(src, "update.ps1"), "'%s'" % zp, "-DryRun")
    check("a release ZIP over the sources: the plan says that they stay old", code == 0 and "sources of 9.0.0" in o, (code, o))
    put(src, "CHANGELOG.md", data=b"# Changelog\n\n## 9.1.0\n")                            # as that update leaves it
    shutil.rmtree(os.path.join(new, "dist"))
    zs = os.path.join(tmp, "ChonkStream-9.1.0.zip")
    with zipfile.ZipFile(zs, "w") as z:
        for f in files(new):
            z.write(os.path.join(new, f), "ChonkStream-9.1.0/" + f)
    code, o = ps(os.path.join(src, "update.ps1"), "'%s'" % zs, "-DryRun")
    check("then the source ZIP of the same version is taken", code == 0 and "already installed" not in o and "Plan:" in o, (code, o))

    # started from PowerShell 7 through start.bat or another program: its module folders come first
    mod = os.path.join(tmp, "PowerShell", "7", "Modules")
    put(mod, "Microsoft.PowerShell.Utility\\Microsoft.PowerShell.Utility.psd1", data=b"""@{ GUID = '1DA87E53-152B-403E-98DC-74D7B4D63D59'; ModuleVersion = '7.0.0.0'; CompatiblePSEditions = @('Core'); PowerShellVersion = '7.0'
        CmdletsToExport = @('Get-FileHash', 'ConvertFrom-Json', 'Write-Host'); NestedModules = 'Microsoft.PowerShell.Commands.Utility.dll' }""")
    env = {"PSModulePath": mod + ";" + os.path.join(os.environ["SystemRoot"], "System32", "WindowsPowerShell", "v1.0", "Modules")}
    p = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-FileHash '%s'" % zp], capture_output=True, text=True, errors="replace", env=dict(os.environ, **env), stdin=subprocess.DEVNULL)
    print("      (Get-FileHash behind the module folders of PowerShell 7: %s)" % ("works here" if p.returncode == 0 else "not found, as reported"))
    p = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, zp, "-DryRun"], capture_output=True, text=True, errors="replace", env=dict(os.environ, **env), stdin=subprocess.DEVNULL)
    check("update.ps1 works behind the module folders of PowerShell 7", p.returncode == 0 and "Checksum OK" in p.stdout, p.stdout + p.stderr)


class Engine(BaseHTTPRequestHandler):
    """The routes -SelfTest uses, of an engine started with a key."""
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def reply(self, code, body):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body)

    def handle_one(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/health":
            return self.reply(200, b'{"status": "ok", "busy": false, "version": {"version": "9.8.7"}}')
        if self.headers.get("Authorization") != "Bearer a-key-of-more-than-20-characters":
            return self.reply(401, b"{}")
        if self.path == "/api/tools":
            return self.reply(200 if self.headers.get("X-NC-Token") == "tok" else 403, b"{}")
        d = b'data: {"choices": [{"delta": {"content": "hello "}}]}\n\n'
        self.reply(200, d * 8)
        time.sleep(0.05)                # as an engine: the end comes later than the first word, also on a coarse clock
        self.wfile.write(b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')

    do_GET = do_POST = handle_one


def test_start(tmp):
    root = os.path.join(tmp, "start")
    release_tree(root)
    put(root, "build.ps1", data=b"""New-Item -ItemType Directory -Force "$PSScriptRoot\\build" | Out-Null
if ($args -contains 'clean') { Remove-Item "$PSScriptRoot\\build\\*.exe"; exit 0 }
foreach ($n in $args) { 'new' | Set-Content "$PSScriptRoot\\build\\$n.exe" }; exit 0""")
    put(root, "build\\nc_tray.exe", data=b"old")
    put(root, "tools\\make_dist.ps1", data=b"exit 1")
    tc = os.path.join(tmp, "start-tc")
    put(tc, "llvm-mingw\\bin\\clang++.exe")
    m = os.path.join(tmp, "start-model")
    put(m, *MODEL)
    args = ["-Rebuild", "-NoBrowser", "-ModelDir", "'%s'" % m, "-ToolchainDir", "'%s'" % tc]
    code, o = ps(os.path.join(root, "start.ps1"), *args)
    check("start.ps1 -Rebuild: no silent old engine when dist\\ was not renewed", code == 1 and "could not put it into dist" in o, (code, o))
    check("start.ps1 -Rebuild builds the tray program again, and only what was there", files(os.path.join(root, "build")) == {"nc.exe", "nc_tray.exe"} and open(os.path.join(root, "build", "nc_tray.exe")).read().strip() == "new", o)
    shutil.rmtree(os.path.join(root, "build"))
    hold = open(os.path.join(root, "dist", "nc.exe"), "rb")
    code, o = ps(os.path.join(root, "start.ps1"), *args)
    hold.close()
    check("start.ps1 -Rebuild stops before the build while the engine runs", code == 1 and "cannot be replaced" in o and not os.path.exists(os.path.join(root, "build")), (code, o))
    put(root, "data\\installed-files.json", data=b'{"version": "9.1.0", "files": []}')
    put(root, "src\\common\\version.h", data=b'#define NC_VERSION "9.0.0"\n')
    code, o = ps(os.path.join(root, "start.ps1"), *args)
    check("start.ps1 -Rebuild does not bring an older engine back", code == 1 and "sources in this folder are of version 9.0.0" in o and not os.path.exists(os.path.join(root, "build")), (code, o))

    # what is remembered: an expert file that is there, with its full path (every start here ends early: no NVRTC)
    os.remove(os.path.join(root, "build.ps1"))
    settings, m2 = os.path.join(root, "start.settings.json"), os.path.join(tmp, "start model")
    put(m2, *MODEL)
    put(m2, "model-00001-of-00014.safetensors")
    put(tmp, "exp drive\\experts.ncx")
    good = os.path.join(tmp, "exp drive", "experts.ncx")
    seen = []
    for given in ("'..\\exp drive\\experts.ncx'", "'%s'" % os.path.join(tmp, "exp drive"), "'C:\\no\\such.ncx'"):
        code, o = ps(os.path.join(root, "start.ps1"), "-PrintOnly" if "such" in given else "-NoBrowser", "-ModelDir", "'%s\\'" % m2, "-ExpertFile", given, "-ExpertFile2", given, before="Set-Location '%s'; " % root)
        with open(settings, encoding="utf-8-sig") as f:
            seen.append(json.load(f))
    check("a wrong -ExpertFile does not replace the remembered one", all(s["ExpertFile"] == s["ExpertFile2"] == good for s in seen) and "still remembered" in o, (seen, o))
    check("a model folder is remembered without its final backslash", seen[0]["ModelDir"] == m2, seen)
    check("other weights in the model folder are named", "model-00001-of-00014.safetensors" in o, o)

    # amounts with a decimal comma, as doctor.ps1 prints them on a French or German Windows
    amount = [ps(os.path.join(root, "start.ps1"), "-PrintOnly", "-ModelDir", "'%s'" % m2, "-RamGB", "'%s'" % x)[1] for x in ("2,5", "2.5", "99999", "2,5 GB")]
    check("-RamGB 2,5 and 2.5 are the same amount", all("--ram-gb 2.5 " in x for x in amount[:2]), amount)
    check("an amount that cannot be is refused", "is more than this PC has" in amount[2] and "is not an amount" in amount[3] and not any("--ram-gb" in x for x in amount[2:]), amount)
    code, o = ps(os.path.join(ROOT, "tools\\fit.ps1"), "-VramGB", "'11,9'", "-RamGB", "32")
    check("and in fit.ps1", code == 0 and re.search(r"fit for 11[.,]9 GB of VRAM", o), (code, o))

    # an engine is running already
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    put(root, "doctor.ps1", data=b"exit 0")
    put(root, "dist\\nvrtc64_120_0.dll")
    args = ["-NoBrowser", "-ModelDir", "'%s'" % m2, "-Port", str(srv.server_address[1])]
    code, o = ps(os.path.join(root, "start.ps1"), "-SelfTest", *args)
    code2, o2 = ps(os.path.join(root, "start.ps1"), "-EngineArgs", "'--mcp on'", *args)
    srv.shutdown()
    check("-SelfTest beside a running engine says that nothing was tested", code == 1 and "nothing was tested" in o and "9.8.7" in o, (code, o))
    check("options beside a running engine: they are named as without effect", code2 == 0 and "-EngineArgs will count at the next start" in o2, (code2, o2))

    # a release folder whose nc.exe is gone
    os.remove(os.path.join(root, "dist", "nc.exe"))
    code, o = ps(os.path.join(root, "start.ps1"), "-NoBrowser", "-ModelDir", "'%s'" % m2)
    check("a release folder without nc.exe: start.ps1 names the ZIP and the antivirus", code == 1 and "Unpack the ZIP again" in o and "setup_toolchain" not in o, (code, o))
    shutil.copyfile(os.path.join(ROOT, "doctor.ps1"), os.path.join(root, "doctor.ps1"))
    code, o = ps(os.path.join(root, "doctor.ps1"), "-ModelDir", "'%s'" % m2)
    check("and so does doctor.ps1, which also names the other weights", "Unpack the ZIP again" in o and "Other weights in the model folder: model-00001-of-00014.safetensors" in o, (code, o))

    # -SelfTest against an engine that asks for a key: the functions of start.ps1, a small server in place of the engine
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    part = os.path.join(tmp, "selftest.ps1")
    with open(part, "w", encoding="utf-8-sig") as f:
        f.write("param([string]$EngineArgs = '')\n$ast = [Management.Automation.Language.Parser]::ParseFile('%s', [ref]$null, [ref]$null)\n" % os.path.join(ROOT, "start.ps1") +
                "foreach ($f in $ast.FindAll({ $args[0] -is [Management.Automation.Language.FunctionDefinitionAst] -and $args[0].Name -in 'Write-Say', 'Invoke-Local', 'Invoke-SelfTest' }, $false)) { Invoke-Expression $f.Extent.Text }\n"
                "function Get-ServerToken { 'tok' }; function Read-Child { }; $helpText = '--allow-host'\nexit @(Invoke-SelfTest 'http://127.0.0.1:%d/')[-1]" % srv.server_address[1])
    key = "a-key-of-more-than-20-characters"
    code, o = ps(part, env={"NC_API_KEY": key})
    code2, o2 = ps(part, "-EngineArgs", "'--ctx 4096 --api-key %s'" % key, env={"NC_API_KEY": "another"})
    code3, o3 = ps(part)
    srv.shutdown()
    check("start.ps1 -SelfTest passes with a key set", code == 0 and code2 == 0 and code3 == 1 and "everything works" in o, (code, code2, code3, o, o2))

    # a folder with an accent: the engine writes UTF-8, the window has another code page
    say = os.path.join(tmp, "say.py")
    with open(say, "w", encoding="utf-8") as f:
        f.write("import sys\nsys.stderr.buffer.write('kernel cache: D:\\\\Zo\u00e9\\\\nc\\n'.encode('utf-8'))\n")
    with open(part, "w", encoding="utf-8-sig") as f:
        f.write("try { [Console]::OutputEncoding = [Text.Encoding]::GetEncoding(850) } catch { }\n$ast = [Management.Automation.Language.Parser]::ParseFile('%s', [ref]$null, [ref]$null)\n" % os.path.join(ROOT, "start.ps1") +
                "foreach ($f in $ast.FindAll({ $args[0] -is [Management.Automation.Language.FunctionDefinitionAst] -and $args[0].Name -in 'Join-Args', 'Move-OldLog', 'Start-Child', 'Read-Child' }, $false)) { Invoke-Expression $f.Extent.Text }\n"
                "$Root = '%s'; $c = Start-Child '%s' @('%s') '%s'; [void]$c.P.WaitForExit(60000); for ($i = 0; $i -lt 100 -and $c.Err; $i++) { [void](Read-Child $c); Start-Sleep -Milliseconds 50 }; exit 0" % (tmp, sys.executable, say, os.path.join(tmp, "say.log")))
    code, o = ps(part)
    with open(os.path.join(tmp, "say.log"), encoding="utf-8-sig") as f:
        t = f.read()
    check("start.ps1 reads what the engine writes as UTF-8", "D:\\Zo\u00e9\\nc" in t, (t, o))
    root = os.path.join(tmp, "Zo\u00e9 nc")
    put(root, "tools\\bugreport.ps1", data=read("tools/bugreport.ps1").encode())
    ln = "kernel cache: %s\\dist\\kernel-cache\n" % root
    put(root, "logs\\engine.log", data=(ln + "".join(ln.encode("utf-8").decode(cp) for cp in ("cp850", "cp437", "cp1252"))).encode("utf-8"))
    code, o = ps(os.path.join(root, "tools\\bugreport.ps1"), "-Yes", "-NoPreview", "-NoDoctor", "-OutDir", "'%s'" % os.path.join(tmp, "report"))
    with open(os.path.join(tmp, "report", "logs.txt"), encoding="utf-8-sig") as f:
        t = f.read()
    check("bugreport.ps1 replaces a folder with an accent, also as older logs hold it", t.count("<root>\\dist\\kernel-cache") == 4 and "Zo" not in t, (code, t, o))

    # a graphics card of before the RTX 30 series, told by a stand-in for nvidia-smi: said before anything is downloaded
    smi = os.path.join(tmp, "smi")
    put(smi, "nvidia-smi.cmd", data=b"@echo off\r\necho %* | %SystemRoot%\\System32\\findstr.exe compute_cap >nul && (echo 7.5) || (echo NVIDIA TITAN RTX, 24576, 500, 24076, 581.10)\r\n")
    old = {"PATH": smi + ";" + os.environ["PATH"]}
    code, o = ps(os.path.join(ROOT, "doctor.ps1"), "-Installing", "-ModelDir", "'%s'" % m2, env=old)
    check("doctor.ps1 refuses a card below compute capability 8.0, also for install.ps1", code == 2 and "too old: compute capability 7.5" in o, (code, o))
    code, o = ps(os.path.join(ROOT, "tools\\fit.ps1"), env=old)
    check("and so does fit.ps1", code == 1 and "TITAN RTX" in o and "capability 7.5" in o, (code, o))
    # a card of 12 GB reports a little less than that: a warning, not "this PC cannot run ChonkStream"
    put(smi, "nvidia-smi.cmd", data=b"@echo off\r\necho %* | %SystemRoot%\\System32\\findstr.exe compute_cap >nul && (echo 8.9) || (echo NVIDIA GeForce RTX 4070, 12282, 500, 11782, 581.10)\r\n")
    code, o = ps(os.path.join(ROOT, "doctor.ps1"), "-ModelDir", "'%s'" % m2, env=old)
    check("doctor.ps1 lets a 12 GB card pass with a warning", "less than 12 GB" not in o and "not yet confirmed on a real one" in o, (code, o))
    fit = read("tools/fit.ps1")
    check("fit.ps1 compares amounts of RAM as numbers", "[double]$r2.RamGb -lt [double]$r.RamGb" in fit)


def test_small(tmp):
    """An installation without the two expert files (the small start of install.ps1)."""
    root, m = os.path.join(tmp, "small"), os.path.join(tmp, "small model")
    release_tree(root)
    put(m, *MODEL)
    settings, e1, e2 = (os.path.join(root, x) for x in ("start.settings.json", "data\\experts.ncx", "data\\experts2.ncx"))

    def saved():
        with open(settings, encoding="utf-8-sig") as f:
            return json.load(f)

    def pending():
        json.dump(dict(saved(), BuildFastFiles=True) if os.path.exists(settings) else {"ModelDir": m, "BuildFastFiles": True}, open(settings, "w"))
    code, o = ps(os.path.join(root, "doctor.ps1"), "-ModelDir", "'%s'" % m)
    check("doctor.ps1: no expert file is a normal state", "OK       Expert file: not built: the small start" in o and "-FastFiles" in o and "expert file (49.6 GB" not in o, o)
    put(root, "doctor.ps1", data=b"exit 0")
    put(root, "dist\\nvrtc64_120_0.dll", "dist\\nvrtc-builtins64_129.dll")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    start = [os.path.join(root, "start.ps1"), "-NoBrowser", "-ModelDir", "'%s'" % m, "-Port", str(srv.server_address[1])]
    pending()
    code, o = ps(*start)
    line = [x for x in o.splitlines() if "expert file" in x.lower() or "faster files" in x.lower()]
    check("start.ps1 says in one line that faster files are available", code == 0 and len(line) == 1 and "96 GB" in line[0] and "install.ps1 -FastFiles" in line[0], (code, o))
    check("and keeps what install.ps1 remembered", saved()["BuildFastFiles"] is True, saved())
    put(root, "data\\experts.ncx", data=expert(b"NCEXPREC"))
    code, o = ps(*start)
    check("with the first file: the second one alone", o.count("Faster files are available (47 GB") == 1, o)
    before = saved()
    json.dump(dict(before, ExpertFile2NoUse=True), open(settings, "w"))
    code, o = ps(*start)
    check("not on a processor of which install.ps1 knows that it cannot use it", code == 0 and "aster files" not in o and saved().get("ExpertFile2NoUse") is True, (saved(), o))
    json.dump(before, open(settings, "w"))
    put(root, "data\\experts2.ncx", data=expert(b"NCEXPRC2"))
    code, o = ps(*start)
    check("with both files: not a word", code == 0 and "aster files" not in o, o)
    json.dump(dict(saved(), ExpertFile=e1, ExpertFile2=e2), open(settings, "w"))
    hold = open(e2, "rb")
    code, o = ps(os.path.join(root, "tools\\storage.ps1"), "-Reclaim", "ExpertFile2", "-Confirm:$false")
    hold.close()
    check("storage.ps1 -Reclaim ExpertFile2 that deleted nothing changes no setting", os.path.exists(e2) and saved()["BuildFastFiles"] is True and saved()["ExpertFile2"] == e2, (code, saved(), o))
    code, o = ps(os.path.join(root, "tools\\storage.ps1"), "-Reclaim", "ExpertFile2", "-Confirm:$false")
    check("storage.ps1 -Reclaim ExpertFile2: a later install.ps1 does not begin it again", code == 0 and not os.path.exists(e2) and saved()["BuildFastFiles"] is False, (code, saved(), o))
    check("and its place is forgotten, the other one kept", saved()["ExpertFile2"] == "" and saved()["ExpertFile"] == e1, saved())
    code, o = ps(*start)
    srv.shutdown()
    check("so that the next start does not miss it", code == 0 and "there is no second expert file" not in o, o)
    pending()
    code, o = ps(os.path.join(root, "uninstall.ps1"), "-Remove", "ExpertFiles", "-Yes", "-ToolchainDir", "'%s'" % os.path.join(tmp, "none"), env={"LOCALAPPDATA": os.path.join(tmp, "appdata")})
    check("uninstall.ps1 -Remove ExpertFiles: the same", code == 0 and not os.path.exists(e1) and saved()["BuildFastFiles"] is False and saved()["ModelDir"] == m and saved()["ExpertFile"] == "", (code, saved(), o))

    new, zp = os.path.join(tmp, "small-new"), os.path.join(tmp, "ChonkStream-v99.0.0-win-x64.zip")
    release_tree(new)
    put(new, "CHANGELOG.md", data=b"# Changes\n\n## 99.0.0\n")
    with zipfile.ZipFile(zp, "w") as z:
        for f in files(new):
            z.write(os.path.join(new, f), f)
    code, o = ps(os.path.join(root, "update.ps1"), "'%s'" % zp, "-Yes")
    check("update.ps1: nothing to do for the small start, and it stays one", code == 0 and "none (the small start); nothing to do" in o and "To do now" not in o and saved()["BuildFastFiles"] is False, (code, o))
    put(root, "data\\experts.ncx", data=expert(b"NCEXPREC").replace(b"COMP", b"BUIL"))
    code, o = ps(os.path.join(root, "update.ps1"), "'%s'" % zp, "-DryRun", "-Force")
    check("update.ps1 names an unfinished expert file and the command for it", code == 0 and "its build did not finish" in o and "-FastFiles goes on" in o, (code, o))


def test_quoting():
    """The scripts that start a program with a line of their own: every argument arrives as it was given."""
    want = ["run", "", "C:\\my models\\", "C:\\models\\", 'say "hi"', 'a\\"b \\\\', "D:\\two words"]
    for name, start, call in (("start.ps1", "function Join-Args(", "Join-Args $a"), ("bench/sim12gb.ps1", "function Quote(", "Quote $a"),
                              ("bench/fidelity/fidelity.ps1", "function Format-Arg(", "($a | ForEach-Object { Format-Arg $_ }) -join ' '")):
        s = read(name)
        i = s.index(start)
        f = s[i:s.index("\n}\n", i) + 2] if "\n" in s[i:s.index("}", i)] else s[i:s.index("\n", i)]
        code = "%s\n\n$a = @(%s)\n$l = %s\nStart-Process -FilePath '%s' -ArgumentList ('-I -c \"import sys,json;print(json.dumps(sys.argv[1:]))\" ' + $l) -NoNewWindow -Wait" % (
            f, ",".join("'%s'" % w for w in want), call, sys.executable)
        o = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "-"], input=code + "\n", capture_output=True, text=True, timeout=60).stdout
        check("%s passes a folder that ends in a backslash, and quotation marks" % name, json.dumps(want) in o, o)


def test_library():
    """The shipped library of routings: the one of the release workflow, one row per prompt of tools/topics, nothing but counts."""
    with open(os.path.join(ROOT, "assets", "experts-topics.bin"), "rb") as f:
        b = f.read()
    magic, version, blocks, experts, rows, _, _, zero = struct.unpack("<8s4I3Q", b[:48])
    prompts = re.findall(r"(?m)^== (\S+) \d+ (?:low|high)$", read("tools/topics/prompts.txt"))
    check("the library of routings has a row for every prompt of tools/topics", (magic, version, blocks, experts, zero) == (b"NCTOPIC1", 1, 28, 512, 0)
          and rows == len(prompts) == len(set(prompts)) and len(b) == 48 + rows * blocks * experts, (magic, rows, len(prompts), len(b)))
    check("and the release workflow asks for that file", hashlib.sha256(b).hexdigest() in read(".github/workflows/release.yml"))


def test_toolchain(tmp):
    # dist\\ holds the only NVRTC DLLs (the toolchain was made again after -Reclaim Toolchain): nothing is copied onto itself
    root, tc = os.path.join(tmp, "mk"), os.path.join(tmp, "mk-tc")
    for f in ("env.ps1", "tools\\make_dist.ps1"):
        put(root, f, data=read(f).encode())
    put(tc, "llvm-mingw\\bin\\clang++.exe")
    put(root, "build\\nc.exe", "build\\nc-sandbox.exe", "assets\\experts-guess.bin", "assets\\experts-topics.bin", "python\\chonkstream\\client.py", data=b"new")
    put(root, "dist\\nc.exe", "dist\\nvrtc64_120_0.dll", "dist\\nvrtc-builtins64_129.dll", data=b"old")
    code, o = ps(os.path.join(root, "tools\\make_dist.ps1"), env={"NC_TC": tc})
    d = {f: open(os.path.join(root, "dist", f), "rb").read() for f in files(os.path.join(root, "dist"))}
    check("make_dist.ps1 with the NVRTC DLLs of dist\\", "itself" not in o and d.get("nc.exe") == b"new" and d.get("python\\chonkstream\\client.py") == b"new" and os.path.exists(os.path.join(root, "build\\nvrtc64_120_0.dll")), (code, d, o))
    check("and it puts the map of the expert guess and the library of routings beside nc.exe", d.get("experts-guess.bin") == d.get("experts-topics.bin") == b"new", (d, o))
    os.remove(os.path.join(root, "assets\\experts-topics.bin"))
    code, o = ps(os.path.join(root, "tools\\make_dist.ps1"), env={"NC_TC": tc})
    check("without the library make_dist.ps1 warns and goes on", "experts-topics.bin not found" in o and "experts-guess.bin not found" not in o, (code, o))
    cpp = read("src/main.cpp")
    check("the engine looks for both where t_topics checks the order, and by default", all('return program_file(exe_dir(), v, "experts-%s.bin")' % n in cpp for n in ("guess", "topics"))
          and all(re.search(r'%s = "auto";' % n, cpp) for n in ("kDefaultRouteMap", "kDefaultTopics")))

    # tools\\setup_toolchain.ps1 with a stand-in archive that is there already, behind a tar that does not work
    name, root = "llvm-mingw-20261215-ucrt-x86_64", os.path.join(tmp, "set up")
    zp = os.path.join(tmp, "llvm.zip")
    with zipfile.ZipFile(zp, "w") as z:
        z.write(os.path.join(os.environ["SystemRoot"], "System32", "where.exe"), name + "/bin/clang++.exe")
    with open(zp, "rb") as f:
        data = f.read()
    s, n = re.subn(r"'[0-9a-f]{64}'", "'%s'" % hashlib.sha256(data).hexdigest(), read("tools/setup_toolchain.ps1"))
    assert n == 1, "setup_toolchain.ps1 changed: adapt this test"
    put(root, "setup_toolchain.ps1", data=s.replace("https://github.com", "http://127.0.0.1:9").encode())
    put(root, "get_nvrtc.ps1", data=b"param([string]$OutDir, [switch]$Yes)\nNew-Item -ItemType Directory -Force $OutDir | Out-Null; 'x' | Set-Content \"$OutDir\\nvrtc64_120_0.dll\"")
    put(root, "bin\\tar.cmd", data=b"@exit /b 1\r\n")
    env = {"PATH": os.path.join(root, "bin") + ";" + os.environ["PATH"]}
    dev = os.path.join(tmp, "set-dev")
    put(dev, "llvm-mingw\\2024-ucrt\\bin\\clang++.exe", "llvm-mingw\\my patches\\work.diff")
    before = files(dev)
    code, o = ps(os.path.join(root, "setup_toolchain.ps1"), "-NoPython", "-Dir", "'%s'" % dev, env=env)
    check("setup_toolchain.ps1 stops before the download at an llvm-mingw of somebody else", "It is left as it is" in o and "downloading" not in o and files(dev) == before, (code, o))
    for ours in (True, False):
        tc = os.path.join(tmp, "set-tc%d" % ours)
        put(tc, name + (".zip.part" if ours else ".zip"), data=data)
        code, o = ps(os.path.join(root, "setup_toolchain.ps1"), "-NoPython", "-Dir", "'%s'" % tc, env=env)
        want = {"llvm-mingw\\bin\\clang++.exe", "nvrtc\\nvrtc64_120_0.dll"} | (set() if ours else {name + ".zip"})
        check("an archive that is there is not downloaded again, and %s" % ("cleared away" if ours else "a .zip of somebody else is kept"), "toolchain ready" in o and "downloading" not in o and files(tc) == want, (code, files(tc), o))


def main():
    sys.stdout.reconfigure(errors="replace")
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="nc_scripts_"))
    try:
        for t in (test_uninstall, test_storage, test_update, test_start, test_small, test_toolchain):
            t(tmp)
        test_library()
        test_quoting()
    finally:
        # rmtree does not enter junctions
        shutil.rmtree(tmp, ignore_errors=True)
    print("failed: %d" % fails if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
