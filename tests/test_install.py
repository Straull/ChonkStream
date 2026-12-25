#!/usr/bin/env python3
"""install.ps1 and tools/get_nvrtc.ps1 against a small local server that cuts the connection (Windows, standard library only).

    python tests\\test_install.py

A copy of install.ps1 in a temporary folder is pointed at files of a few hundred KB on 127.0.0.1: no weights, no network, no
engine, and the pauses between two attempts are only counted. Checked: a download survives more cuts than there are attempts
as long as it advances, a dead or refusing server ends it, the log has what a problem report needs and nothing private, and
the request to keep the PC awake is there during the work and gone after it, also after a failure. Then an installation from
the sources with a build.ps1 that builds nothing: folders, the compiler (a stand-in ZIP), and which programs end up in dist\\.
Files that the installer did not write are never deleted: a file of another model, an llvm-mingw folder of somebody else.
Last, the small start and -FastFiles with stand-ins for the two builders: what is built, when, and what a second run does."""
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
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUT = 20000                 # bytes sent before the connection is cut
fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok else "\n      " + str(info)[-1500:]))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        s = self.server
        name = self.path.rsplit("/", 1)[-1]
        s.hits[name] = s.hits.get(name, 0) + 1
        if name not in s.files or name in s.refuse:
            return self.send_error(404)
        if name in s.dead:
            return self.connection.close()
        data, at = s.files[name], 0
        m = re.match(r"bytes=(\d+)-$", self.headers.get("Range") or "")
        if m:
            at = int(m.group(1))
        self.send_response(206 if m else 200)
        self.send_header("Content-Length", str(len(data) - at))
        self.end_headers()
        self.wfile.write(data[at:at + CUT])         # the rest of a larger file never comes: the connection ends early


# Loaded before the script: Start-Sleep only counts, and reads the state that SetThreadExecutionState returns (the one before).
PRELUDE = r"""
Add-Type -Namespace T -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$global:Slept = 0; $global:Awake = @{}
function global:Start-Sleep([int]$Seconds, [int]$Milliseconds) {
    $global:Slept += $Seconds
    if ($env:NC_T_AWAKE) { $global:Awake[('{0:x8}' -f [T.P]::SetThreadExecutionState([uint32]2147483649))] = 1 }
}
"""


# In place of xf_expfile and xf_expfile2: writes a header as the real ones do; NC_T_STOP "1:build" ends in the middle of that call,
# "1:none" ends it before there is a file
BUILDER = r"""
import os, struct, sys
n, what = int(sys.argv[1]), sys.argv[2]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.txt"), "a") as f:
    f.write("%d:%s\n" % (n, what))
stop = os.environ.get("NC_T_STOP") == "%d:%s" % (n, what)
if what == "build":
    if os.environ.get("NC_T_STOP") == "%d:none" % n:
        sys.exit(9)
    h = bytearray(4096)
    h[0:8] = b"NCEXPREC" if n == 1 else b"NCEXPRC2"
    struct.pack_into("<I", h, 8, n)
    struct.pack_into("<I", h, 20, 1)
    h[24:28] = b"BUIL" if stop else b"COMP"
    struct.pack_into("<Q", h, 128 if n == 1 else 120, 4096)
    with open(sys.argv[sys.argv.index("--out") + 1], "wb") as f:
        f.write(h)
sys.exit(9 if stop else 0)
"""
PF512 = "Add-Type -Namespace T -Name C -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern bool IsProcessorFeaturePresent(uint f);'; 'AVX512 ' + [T.C]::IsProcessorFeaturePresent(41)"


def header(n, state):
    h = bytearray(4096)
    h[0:8] = b"NCEXPREC" if n == 1 else b"NCEXPRC2"
    struct.pack_into("<I", h, 8, n)
    struct.pack_into("<I", h, 20, 1)
    h[24:28] = state
    struct.pack_into("<Q", h, 128 if n == 1 else 120, 4096)
    return bytes(h)


def powershell(script, **env):
    # started from PowerShell 7 (as on GitHub), its module folders would hide Get-FileHash from Windows PowerShell 5.1:
    # without the variable, powershell.exe takes its own folders
    env = dict({k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}, **env)
    p = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", PRELUDE + script],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, stdin=subprocess.DEVNULL,
                       env=env)
    return p.stdout + p.stderr


def main():
    sys.stdout.reconfigure(errors="replace")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    srv.files, srv.hits, srv.dead, srv.refuse = {}, {}, set(), set()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % srv.server_address[1]
    # the long form: on GitHub TEMP has a short name in it (RUNNER~1), and the installer writes full paths into its settings
    tmp = os.path.realpath(tempfile.mkdtemp(prefix="nc_install_"))
    try:
        root, model = os.path.join(tmp, "engine"), os.path.join(tmp, "private-folder", "model")
        os.makedirs(os.path.join(root, "dist"))
        for f in ("nc.exe", "nvrtc64_120_0.dll", "nvrtc-builtins64_129.dll"):
            open(os.path.join(root, "dist", f), "wb").close()
        shipped = {f: f.encode() * 9 for f in ("experts-guess.bin", "experts-topics.bin")}
        for f, d in shipped.items():
            with open(os.path.join(root, "dist", f), "wb") as g:
                g.write(d)
        # 1 MB = 52 cuts, more than the 30 attempts allowed without progress
        srv.files = {"big.safetensors": os.urandom(1 << 20), "params.json": b"{}\n"}
        with open(os.path.join(ROOT, "install.ps1"), encoding="utf-8-sig") as f:
            src = f.read()
        listing = "".join("    @{ Name = '%s'; Size = [long]%d; Sha256 = '%s' }%s\n" % (n, len(d), hashlib.sha256(d).hexdigest(), "," if i == 0 else "")
                          for i, (n, d) in enumerate(srv.files.items()))
        src, a = re.subn(r"(?s)(\$ModelFiles = @\(\n).*?\n\)", lambda m: m.group(1) + listing + ")", src, count=1)
        src, b = re.subn(r"(?m)^\$HfBase = .*$", lambda m: "$HfBase = '%s'" % base, src, count=1)
        assert a == b == 1, "install.ps1 changed: adapt this test"
        script = os.path.join(root, "install.ps1")
        with open(script, "w", encoding="utf-8-sig") as f:
            f.write(src)
        log = os.path.join(root, "logs", "install.log")
        run = ("try { & '%s' -ModelDir '%s' -SkipExpertFile -NoStart %%s } catch { \"ERROR $_\" }; "
               "'STATE slept={0} awake={1} after={2:x8}' -f $Slept, ($Awake.Keys -join ','), [T.P]::SetThreadExecutionState([uint32]2147483648)" % (script, model))
        env = {"NC_T_AWAKE": "1", "HF_TOKEN": "hf_secret0123456789"}

        out = powershell(run % "-DryRun", **env)
        check("a dry run writes nothing", "Dry run complete" in out and not os.path.exists(os.path.dirname(log)) and not os.path.exists(model), out)

        srv.dead = {"big.safetensors"}
        out = powershell(run % "-Yes", **env)
        state = re.search(r"STATE slept=(\d+) awake=(\w*) after=(\w+)", out)
        # (.NET itself repeats a request once when the connection closes without an answer)
        check("a dead server ends it after 30 attempts, about half an hour of pauses",
              30 <= srv.hits["big.safetensors"] <= 60 and "30 attempts in a row brought nothing" in out and state and 1200 < int(state.group(1)) < 1900, (srv.hits, out))
        check("after a failure the PC may sleep again", state and state.group(3) == "80000000", out)
        check("the failure says where the log is", "logs\\install.log" in out and "bugreport.ps1" in out, out)

        srv.dead, srv.refuse, srv.hits = set(), {"big.safetensors"}, {}
        out = powershell(run % "-Yes", **env)
        check("a refusal (404) is final at once", srv.hits["big.safetensors"] == 1 and "ERROR" in out, (srv.hits, out))

        out = powershell("& '%s' -SkipExpertFile -DryRun" % script)
        check("after a stop, the same folder is found without -ModelDir", "Model folder : " + model in out, out)

        # a file of another model with the same name
        with open(os.path.join(model, "params.json"), "w") as f:
            f.write("mine, another model")
        srv.refuse, srv.hits = set(), {}
        out = powershell(run % "-Yes", **env)
        with open(os.path.join(model, "params.json.old")) as f:
            check("a file of another size is kept as .old", f.read() == "mine, another model" and "kept as params.json.old" in out, out)
        state = re.search(r"STATE slept=(\d+) awake=(\w*) after=(\w+)", out)
        with open(os.path.join(model, "big.safetensors"), "rb") as f:
            got = f.read()
        check("53 pieces, 52 cuts: every byte is there", got == srv.files["big.safetensors"] and srv.hits["big.safetensors"] == 53 and "Installation complete" in out, (srv.hits, out))
        check("the guess map and the library of routings stay beside nc.exe as the ZIP brought them", all(open(os.path.join(root, "dist", f), "rb").read() == d for f, d in shipped.items()), os.listdir(os.path.join(root, "dist")))
        check("the PC is kept awake during the work and only then", state and state.group(2) == "80000001" and state.group(3) == "80000000", out)

        with open(log, encoding="utf-8") as f:
            text = f.read()
        print("".join("      | " + ln for ln in text.splitlines(True) if "interrupted" not in ln))
        check("the log tells what happened", all(w in text for w in ("started:", "interrupted at 20000 of 1048576 bytes", "failed:", "SHA-256 verified", "complete (")), text)
        private = [tmp, "private-folder", env["HF_TOKEN"], os.environ.get("USERPROFILE"), os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME")]
        check("the log has no folder, account, PC name or token", not any(p and len(p) >= 3 and re.search(r"(?i)(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(p), text) for p in private), text)

        # the same name, the same size, other content; and params.json.old is taken
        with open(os.path.join(model, "params.json"), "w") as f:
            f.write("me!")
        out = powershell(run % "-DryRun")
        check("the plan says what happens to a file that differs", "if it is another file: kept as params.json.old2" in out, out)
        out = powershell(run % "-Yes", **env)
        kept = [open(os.path.join(model, "params.json" + x)).read() for x in ("", ".old", ".old2")]
        check("a file of the same size with other content is kept, and the first .old too", kept == ["{}\n", "mine, another model", "me!"], (kept, out))

        # what the plan says before hours of download
        open(os.path.join(model, "model-00001-of-00014.safetensors"), "wb").close()
        free = next(c for c in "XYZWVUTSRQPONMLKJ" if not os.path.exists(c + ":\\"))
        for f in ("xf_expfile.exe", "xf_expfile2.exe"):
            open(os.path.join(root, "dist", f), "wb").close()
        out = powershell("& '%s' -DryRun -SkipExpertFile2 -ModelDir '%s\\' -ExpertFile '%s:\\nc\\experts.ncx'; \"CODE $LASTEXITCODE\"" % (script, model, free))
        check("a drive that is not there ends the plan", "cannot go through" in out and "the drive of -ExpertFile" in out and "CODE 1" in out, out)
        check("other weights in the model folder are named", "also holds model-00001-of-00014.safetensors" in out and "Model folder : " + model + "\n" in out, out)
        os.remove(os.path.join(model, "model-00001-of-00014.safetensors"))
        out = powershell("& '%s' -ModelDir 'D:\\my models\" -DryRun'; \"CODE $LASTEXITCODE\"" % script)
        check("a path with a quote in it is refused in plain words", "double quote" in out and "CODE 1" in out, out)
        with open(os.path.join(ROOT, "install.ps1"), encoding="utf-8-sig") as f:
            real = f.read()
        full = "return [double]$di.AvailableFreeSpace"
        assert real.count(full) == 1, "install.ps1 changed: adapt this test"
        plan = {}
        for gb in (130, 215, 400):
            with open(os.path.join(root, "plan.ps1"), "w", encoding="utf-8-sig") as f:
                f.write(real.replace(full, "return [double]%de9" % gb))
            out = powershell("& '%s' -DryRun -FastFiles -ModelDir '%s' -ExpertFile '%s' -ExpertFile2 '%s'" % tuple(os.path.join(root, x) for x in ("plan.ps1", "none", "e\\experts.ncx", "e\\experts2.ncx")))
            plan[gb] = [w in out for w in ("- Build %s (res" % os.path.join(root, "e\\experts.ncx"), "- Build %s from" % os.path.join(root, "e\\experts2.ncx"))]
        check("the plan counts the model that is still to come", plan == {130: [False, False], 215: [True, False], 400: [True, True]}, (plan, out))
        with open(os.path.join(root, "plan.ps1"), "w", encoding="utf-8-sig") as f:
            f.write(src.replace(full, "return [double]5e9"))
        exp = os.path.join(tmp, "chosen", "experts.ncx")
        out = powershell("& '%s' -Yes -NoStart -ModelDir '%s' -ExpertFile '%s' -SkipExpertFile2; & '%s' -DryRun" % (os.path.join(root, "plan.ps1"), model, exp, os.path.join(root, "plan.ps1")))
        check("a chosen place without room yet stays remembered", "not enough free space for expert file" in out and out.count("Expert file  : " + exp) == 2, out)
        os.remove(os.path.join(root, "dist", "nc.exe"))
        srv.hits = {}
        out = powershell(run % "-Yes" + "; \"CODE $LASTEXITCODE\"", **env)
        check("a release folder without nc.exe stops before the download", "missing from this release folder" in out and "antivirus" in out and "CODE 1" in out and not srv.hits, (srv.hits, out))

        # from the sources, with a relative model folder after cd (the .NET calls do not know the folder of PowerShell)
        src2, home = os.path.join(tmp, "from source"), os.path.join(tmp, "home")
        tc = os.path.join(src2, "tc", "llvm-mingw", "bin")
        for d in (os.path.join(src2, "dist"), tc, home):
            os.makedirs(d)
        for f in (os.path.join(tc, "clang++.exe"), os.path.join(src2, "dist", "nvrtc64_120_0.dll"), os.path.join(src2, "dist", "nvrtc-builtins64_129.dll")):
            open(f, "wb").close()
        shutil.copyfile(script, os.path.join(src2, "install.ps1"))
        with open(os.path.join(src2, "build.ps1"), "w") as f:
            f.write("New-Item -ItemType Directory -Force \"$PSScriptRoot\\build\" | Out-Null; foreach ($n in 'nc', 'nc-sandbox') { 'x' | Set-Content \"$PSScriptRoot\\build\\$n.exe\" }; exit 0")
        srv.hits = {}
        cmd = "[Environment]::CurrentDirectory = '%s'; Set-Location '%s'; .\\install.ps1 -ModelDir models\\rel -ToolchainDir tc -SkipExpertFile -NoStart -Yes" % (home, src2)
        out = powershell(cmd)
        check("a relative -ModelDir is meant from the folder of PowerShell", os.path.exists(os.path.join(src2, "models", "rel", "big.safetensors")) and not os.listdir(home), (srv.hits, out))
        sandbox = os.path.join(src2, "dist", "nc-sandbox.exe")
        check("from the sources, nc-sandbox.exe goes next to nc.exe", "Installation complete" in out and os.path.exists(sandbox), out)
        os.remove(sandbox)
        out = powershell(cmd)
        check("and a second run puts it back", "Installation complete" in out and os.path.exists(sandbox), out)

        # the compiler: a stand-in ZIP, and a tar that does not work first on the PATH (as the one of Git Bash with C:)
        name = re.search(r"(?m)^\$LlvmTag\s*= '(\d+)'", src).group(1)
        name = "llvm-mingw-%s-ucrt-x86_64" % name
        zp = os.path.join(tmp, "llvm.zip")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr(name + "/bin/clang++.exe", "x")
            z.writestr(name + "/LICENSE.TXT", "x")
        with open(zp, "rb") as f:
            srv.files["llvm.zip"] = f.read()
        s = src
        for k, v in (("LlvmUrl", "'%s/llvm.zip'" % base), ("LlvmSize", "[long]%d" % len(srv.files["llvm.zip"])), ("LlvmSha256", "'%s'" % hashlib.sha256(srv.files["llvm.zip"]).hexdigest())):
            s, n = re.subn(r"(?m)^\$%s\s*=.*$" % k, lambda m: "$%s = %s" % (k, v), s)
            assert n == 1, "install.ps1 changed: adapt this test"
        with open(os.path.join(src2, "install.ps1"), "w", encoding="utf-8-sig") as f:
            f.write(s)
        os.makedirs(os.path.join(tmp, "bin"))
        with open(os.path.join(tmp, "bin", "tar.cmd"), "w") as f:
            f.write("@exit /b 1\n")
        path = {"PATH": os.path.join(tmp, "bin") + ";" + os.environ["PATH"]}
        dev = os.path.join(tmp, "dev")
        theirs = [os.path.join(dev, "llvm-mingw", *x) for x in (("2024-ucrt", "bin", "clang++.exe"), ("my patches", "work.diff"))]
        for f in theirs:
            os.makedirs(os.path.dirname(f))
            open(f, "wb").close()

        def install(tc, model="rel"):
            for f in ("nc.exe", "nc-sandbox.exe"):
                for d in ("dist", "build"):
                    if os.path.exists(os.path.join(src2, d, f)):
                        os.remove(os.path.join(src2, d, f))
            srv.hits = {}
            return powershell("Set-Location '%s'; .\\install.ps1 -ModelDir 'models\\%s' -ToolchainDir '%s' -SkipExpertFile -NoStart -Yes" % (src2, model, tc), **path)
        out = install(dev, "new")
        check("an llvm-mingw folder of somebody else: it stops before the download and touches nothing", "cannot go through" in out and "It is left as it is" in out and not srv.hits and all(os.path.exists(f) for f in theirs), (srv.hits, out))
        tc = os.path.join(tmp, "new tc")
        out = install(tc)
        check("the compiler is unpacked with the tar of Windows, and nothing is left over", "Installation complete" in out and sorted(os.listdir(tc)) == ["llvm-mingw", "nvrtc"] and os.path.exists(os.path.join(tc, "llvm-mingw", "bin", "clang++.exe")), (os.listdir(tc), out))
        for ext, left in ((".zip.part", []), (".zip", [name + ".zip"])):
            tc = os.path.join(tmp, "tc" + ext)
            os.makedirs(tc)
            shutil.copyfile(zp, os.path.join(tc, name + ext))
            out = install(tc)
            check("an archive that is there (%s) is not downloaded again" % ext, "Installation complete" in out and "llvm.zip" not in srv.hits and sorted(os.listdir(tc)) == sorted(left + ["llvm-mingw", "nvrtc"]), (srv.hits, os.listdir(tc), out))

        # the small start and the faster files: stand-ins for the two builders write a file of 4 KB with the real header
        fast = os.path.join(tmp, "fast")
        os.makedirs(os.path.join(fast, "dist"))
        os.makedirs(os.path.join(fast, "data"))
        for f in ("nc.exe", "nvrtc64_120_0.dll", "nvrtc-builtins64_129.dll"):
            open(os.path.join(fast, "dist", f), "wb").close()
        s = src
        for a, b in (("xf_expfile.exe'", "xf_expfile.cmd'"), ("xf_expfile2.exe'", "xf_expfile2.cmd'"), (full, "return [double]$env:NC_T_FREE")):
            assert a in s, "install.ps1 changed: adapt this test"
            s = s.replace(a, b)
        inst = os.path.join(fast, "install.ps1")
        with open(inst, "w", encoding="utf-8-sig") as f:
            f.write(s)
        with open(os.path.join(fast, "builder.py"), "w") as f:
            f.write(BUILDER)
        for f, n in (("xf_expfile.cmd", 1), ("xf_expfile2.cmd", 2)):
            with open(os.path.join(fast, "dist", f), "w") as g:
                g.write('@"%s" "%%~dp0..\\builder.py" %d %%*\n' % (sys.executable, n))
        settings, calls = os.path.join(fast, "start.settings.json"), os.path.join(fast, "calls.txt")
        e1, e2 = (os.path.join(fast, "data", x) for x in ("experts.ncx", "experts2.ncx"))

        def go(options="", free=400e9, stop="", yes="-Yes -NoStart"):
            """One run; (output, what the builders were asked, the settings)."""
            if os.path.exists(calls):
                os.remove(calls)
            o = powershell("function global:Get-Process { }; try { & '%s' %s %s; \"CODE $LASTEXITCODE\" } catch { \"ERROR $_\" }" % (inst, options, yes), NC_T_FREE="%d" % free, NC_T_STOP=stop, NC_CPUCHECK_TEST="")
            asked = open(calls).read().split() if os.path.exists(calls) else []
            return o, asked, json.load(open(settings, encoding="utf-8-sig")) if os.path.exists(settings) else {}

        avx512 = "True" in powershell(PF512)
        both = ["1:selftest", "1:build", "1:verify"] + (["2:selftest", "2:build", "2:verify"] if avx512 else [])
        o, asked, _ = go("-ModelDir '%s'" % model, yes="-DryRun")
        check("the plan of the small start says the download, the disk and the faster files", all(w in o for w in ("Total remaining download:", "Small start:", "-FastFiles", "GB free on")) and not asked, o)
        o, asked, st = go("-ModelDir '%s'" % model)
        check("a plain installation builds no expert file, says so and offers them", "Installation complete" in o and not asked and st["BuildFastFiles"] is False and "Whenever you want: " in o and "install.ps1 -FastFiles" in o, (asked, st, o))
        o, asked, st = go()
        check("a second run builds nothing by surprise", "Installation complete" in o and not asked and not os.path.exists(e1), (asked, o))
        o, asked, st = go("-FastFiles", free=80e9)
        check("-FastFiles without the space: said, nothing begun, nothing left pending", "not enough free space for expert file" in o and not asked and st["BuildFastFiles"] is False, (asked, st, o))
        o, asked, st = go("-FastFiles", stop="1:none")
        o2, _, _ = go(yes="-DryRun")
        check("a builder that ended before its file was there: a plain run goes on", "ERROR" in o and not os.path.exists(e1) and st["BuildFastFiles"] is True and "- Build " + e1 in o2, (asked, st, o, o2))
        o, _, _ = go("-ExpertFile '%s'" % os.path.dirname(e1), yes="-DryRun")
        check("a folder given as -ExpertFile ends the plan", "is a folder" in o and "CODE 1" in o, o)
        o, asked, st = go("-FastFiles", stop="1:build")
        check("an interrupted build stays asked for", "ERROR" in o and asked[-1:] == ["1:build"] and st["BuildFastFiles"] is True and os.path.exists(e1), (asked, st, o))
        os.rename(e1, e1 + ".away")
        o, asked, _ = go(yes="-DryRun")
        os.rename(e1 + ".away", e1)
        check("an unfinished file that you deleted is given up, not begun again", "Small start:" in o and "- Build " not in o, o)
        o, asked, _ = go(yes="-DryRun", free=20e9)
        check("the plan says that it goes on, whatever space is left", "Resume the unfinished build of " + e1 in o, o)
        o, asked, st = go(stop="1:verify", free=20e9)
        check("the next plain run goes on with it", "going on with " + e1 in o and asked == ["1:selftest", "1:build", "1:verify"] and st["BuildFastFiles"] is True, (asked, st, o))
        o, asked, st = go()
        check("a file whose check was cut is checked again, then the rest follows", asked == both and st["BuildFastFiles"] is False and "Installation complete" in o, (asked, st, o))
        check("then nothing is offered any more", "-FastFiles" not in o, o)
        o, asked, st = go()
        check("a finished installation keeps its files and builds nothing", not asked and o.count("already complete") >= (2 if avx512 else 1) and st["ExpertFile"] == e1 and (not avx512 or st["ExpertFile2"] == e2), (asked, st, o))
        check("what the processor lacks is remembered for start.ps1", st["ExpertFile2NoUse"] is (not avx512), st)
        if avx512:
            os.rename(e2, e2 + ".away")
            o, _, _ = go("-ExpertFile '%s'" % e1, yes="-DryRun")
            os.rename(e2 + ".away", e2)
            check("naming a complete file does not ask for the other one", "Small start:" in o and "- Build " not in o, o)
        # an installation of 1.4.0 with its files: no BuildFastFiles in the settings
        del st["BuildFastFiles"]
        json.dump(st, open(settings, "w"))
        o, asked, st = go()
        check("an installation of 1.4.0 with the files goes on unchanged", not asked and st["ExpertFile"] == e1 and "Installation complete" in o, (asked, st, o))
        os.remove(e1)
        o, asked, st = go()
        check("a deleted expert file is not built again by itself", not asked and not os.path.exists(e1) and "Whenever you want: " in o, (asked, o))
        # an unfinished file of 1.4.0, whose text said: run install.ps1 again
        with open(e1, "wb") as f:
            f.write(header(1, b"BUIL"))
        del st["BuildFastFiles"]
        json.dump(st, open(settings, "w"))
        o, asked, _ = go(yes="-DryRun")
        check("an unfinished build of 1.4.0 goes on", "Resume the unfinished build" in o, o)
        o, asked, st = go("-SkipExpertFile")
        check("-SkipExpertFile gives it up, keeps the file and says how to go on or clean up", not asked and st["BuildFastFiles"] is False and "keeps its" in o and "delete the file" in o and os.path.exists(e1), (asked, st, o))
        o, asked, _ = go()
        check("and the next plain run leaves it alone", not asked and "keeps its" in o, (asked, o))
        o, asked, _ = go("-FastFiles -SkipExpertFile")
        check("-FastFiles with -SkipExpertFile is refused", not asked and "give one of the two" in o and "CODE 1" in o, o)
        with open(e1, "wb") as f:
            f.write(b"something else")
        o, asked, _ = go("-FastFiles")
        check("a file that is no expert file is left as it is", "1:build" not in asked and open(e1, "rb").read() == b"something else" and "Delete it and run" in o, (asked, o))

        # the same loop in tools/get_nvrtc.ps1, taken out of the script
        srv.hits = {}
        part = os.path.join(tmp, "wheel.part")
        out = powershell("$ErrorActionPreference = 'Stop'; $ast = [Management.Automation.Language.Parser]::ParseFile('%s', [ref]$null, [ref]$null); "
                         "$f = $ast.Find({ $args[0] -is [Management.Automation.Language.FunctionDefinitionAst] -and $args[0].Name -eq 'Invoke-ResumableDownload' }, $true); "
                         "Invoke-Expression $f.Extent.Text; Invoke-ResumableDownload '%s/big.safetensors' '%s' 1048576; 'DONE'"
                         % (os.path.join(ROOT, "tools", "get_nvrtc.ps1"), base, part))
        with open(part, "rb") as f:
            check("get_nvrtc.ps1 survives the same cuts", f.read() == srv.files["big.safetensors"] and "DONE" in out, out)
    finally:
        srv.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)
    print("failed: %d" % fails if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
