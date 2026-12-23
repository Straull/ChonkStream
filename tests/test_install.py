#!/usr/bin/env python3
"""install.ps1 and tools/get_nvrtc.ps1 against a small local server that cuts the connection (Windows, standard library only).

    python tests\\test_install.py

A copy of install.ps1 in a temporary folder is pointed at files of a few hundred KB on 127.0.0.1: no weights, no network, no
engine, and the pauses between two attempts are only counted. Checked: a download survives more cuts than there are attempts
as long as it advances, a dead or refusing server ends it, the log has what a problem report needs and nothing private, and
the request to keep the PC awake is there during the work and gone after it, also after a failure. Then an installation from
the sources with a build.ps1 that builds nothing: folders, and which programs end up in dist\\."""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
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
    tmp = tempfile.mkdtemp(prefix="nc_install_")
    try:
        root, model = os.path.join(tmp, "engine"), os.path.join(tmp, "private-folder", "model")
        os.makedirs(os.path.join(root, "dist"))
        for f in ("nc.exe", "nvrtc64_120_0.dll", "nvrtc-builtins64_129.dll"):
            open(os.path.join(root, "dist", f), "wb").close()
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
        check("the PC is kept awake during the work and only then", state and state.group(2) == "80000001" and state.group(3) == "80000000", out)

        with open(log, encoding="utf-8") as f:
            text = f.read()
        print("".join("      | " + ln for ln in text.splitlines(True) if "interrupted" not in ln))
        check("the log tells what happened", all(w in text for w in ("started:", "interrupted at 20000 of 1048576 bytes", "failed:", "SHA-256 verified", "complete (")), text)
        private = [tmp, "private-folder", env["HF_TOKEN"], os.environ.get("USERPROFILE"), os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME")]
        check("the log has no folder, account, PC name or token", not any(p and len(p) >= 3 and re.search(r"(?i)(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(p), text) for p in private), text)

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
