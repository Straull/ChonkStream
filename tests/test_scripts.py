#!/usr/bin/env python3
"""uninstall.ps1, update.ps1, tools/storage.ps1, tools/fit.ps1 and start.ps1 on invented folders (Windows, standard library only).

    python tests\\test_scripts.py

Everything happens in a temporary folder with small invented files: no engine, no model, no network. The main point is what
uninstall.ps1 and storage.ps1 must NOT delete: the release ZIP has no folder of its own, so it can be unpacked into a folder
full of other things, and the toolchain can live in a folder with other projects."""
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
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
        put(root, "data\\experts.ncx", "data\\experts.ncx.sha256.json")
        chats = ["dist\\data\\workspace\\conversations\\c1.json", "dist\\data\\runs\\r.jsonl", "dist\\data\\mcp.json", "dist\\data\\tools.json"]
        put(root, *chats)
        put(root, "saved.ses", data=b"NCSESS1\nabc")
        put(root, "dist\\usage.bin", data=b"NCUSAGE1abc")
        put(root, *["models\\nano\\" + m for m in MODEL[:6]], data=b"1234")
        put(root, "models\\nano\\" + MODEL[6] + ".part", data=b"12")
        put(out, "keep.txt", "llvm\\keep.c")
        for ln in ("linked", "dist\\data\\workspace\\linked", "docs\\linked"):
            subprocess.run(["cmd", "/c", "mklink", "/J", os.path.join(root, ln), out], check=True, stdout=subprocess.DEVNULL)
        put(tc, "llvm-mingw\\bin\\clang++.exe", "llvm-mingw\\LICENSE.TXT", "llvm-mingw\\lib\\a\\b.a", "nvrtc\\nvrtc64_120_0.dll", "llvm-mingw-20261215-ucrt-x86_64.zip.part")
        dev = ["my-project\\main.c", "notes.txt", "llvm-mingw\\my-patches\\p.diff", "nvrtc\\mine.dll", "venv\\pyvenv.cfg", "venv\\Lib\\site-packages\\flask-3.dist-info\\RECORD"]
        put(tc, *dev)
        subprocess.run(["cmd", "/c", "mklink", "/J", os.path.join(tc, "llvm-mingw\\lib\\linked"), out], check=True, stdout=subprocess.DEVNULL)
        return base, root, tc, out, set(theirs), set(dev), set(engine), set(cache), set(chats)

    env = {"LOCALAPPDATA": os.path.join(tmp, "appdata")}
    base, root, tc, out, theirs, dev, engine, cache, chats = tree("yes")
    before = files(base)
    code, o = ps(os.path.join(root, "uninstall.ps1"), "-DryRun", "-List", "-Remove", "'Program,Sessions,Model'", env=env)
    check("a dry run deletes nothing", code == 0 and files(base) == before, o)
    code, o = ps(os.path.join(root, "uninstall.ps1"), env=env)
    check("yes to every question: exactly the files of others are left", code == 0 and files(root) == theirs, (code, files(root) ^ theirs, o))
    check("the files behind links are left, and the links", files(out) == {"keep.txt", "llvm\\keep.c"} and all(os.path.isjunction(os.path.join(root, x)) for x in ("linked", "dist\\data\\workspace\\linked", "docs\\linked")), o)
    check("the projects beside the toolchain are left", files(tc) == dev, (files(tc) ^ dev, o))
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
    code, o = ps(os.path.join(root, "tools\\storage.ps1"), "-Reclaim", "'Safe,Build,Toolchain'", "-Yes", "-ToolchainDir", "'%s'" % tc, env=env)
    check("storage.ps1 -Reclaim deletes only what is ours", code == 0 and files(root) == before - set(ours) and files(tc) == {"my-project\\main.c"}, (code, files(root) ^ before, files(tc), o))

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


def test_update(tmp):
    root, new = os.path.join(tmp, "upd"), os.path.join(tmp, "upd-new")
    for d, v in ((root, "9.0.0"), (new, "9.1.0")):
        release_tree(d)
        put(d, "CHANGELOG.md", data=("# Changelog\n\n## %s\n" % v).encode())
        put(d, "dist\\nc.exe", "README.md", data=v.encode())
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
    code, o = ps(script, "-Rollback", "-Yes")
    got = {f: open(os.path.join(root, f), "rb").read() for f in files(root)}
    check("and -Rollback still gives the first version back, whole", code == 0 and got == old, (code, {f for f in set(got) | set(old) if got.get(f) != old.get(f)}, o))
    code, o = ps(os.path.join(save, "update.ps1"), "-Rollback", "-Yes")
    got = {f: open(os.path.join(save, f), "rb").read() for f in files(save) if not f.startswith("data\\update-staging")}
    check("-Rollback right after the cut does the same", code == 0 and got == old, (code, {f for f in set(got) | set(old) if got.get(f) != old.get(f)}, o))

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
            return self.reply(200, b'{"status": "ok", "busy": false}')
        if self.headers.get("Authorization") != "Bearer a-key-of-more-than-20-characters":
            return self.reply(401, b"{}")
        if self.path == "/api/tools":
            return self.reply(200 if self.headers.get("X-NC-Token") == "tok" else 403, b"{}")
        d = b'data: {"choices": [{"delta": {"content": "hello "}}]}\n\n'
        self.reply(200, d * 8 + b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')

    do_GET = do_POST = handle_one


def test_start(tmp):
    root = os.path.join(tmp, "start")
    release_tree(root)
    put(root, "build.ps1", data=b"New-Item -ItemType Directory -Force \"$PSScriptRoot\\build\" | Out-Null; 'new' | Set-Content \"$PSScriptRoot\\build\\nc.exe\"; exit 0")
    put(root, "tools\\make_dist.ps1", data=b"exit 1")
    tc = os.path.join(tmp, "start-tc")
    put(tc, "llvm-mingw\\bin\\clang++.exe")
    m = os.path.join(tmp, "start-model")
    put(m, *MODEL)
    args = ["-Rebuild", "-NoBrowser", "-ModelDir", "'%s'" % m, "-ToolchainDir", "'%s'" % tc]
    code, o = ps(os.path.join(root, "start.ps1"), *args)
    check("start.ps1 -Rebuild: no silent old engine when dist\\ was not renewed", code == 1 and "could not put it into dist" in o, (code, o))
    shutil.rmtree(os.path.join(root, "build"))
    hold = open(os.path.join(root, "dist", "nc.exe"), "rb")
    code, o = ps(os.path.join(root, "start.ps1"), *args)
    hold.close()
    check("start.ps1 -Rebuild stops before the build while the engine runs", code == 1 and "cannot be replaced" in o and not os.path.exists(os.path.join(root, "build")), (code, o))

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

    fit = read("tools/fit.ps1")
    check("fit.ps1 compares amounts of RAM as numbers", "[double]$r2.RamGb -lt [double]$r.RamGb" in fit)


def main():
    sys.stdout.reconfigure(errors="replace")
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="nc_scripts_"))
    try:
        for t in (test_uninstall, test_storage, test_update, test_start):
            t(tmp)
    finally:
        # rmtree does not enter junctions
        shutil.rmtree(tmp, ignore_errors=True)
    print("failed: %d" % fails if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
