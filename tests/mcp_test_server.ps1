# mcp_test_server.ps1 - a tiny MCP server over stdio for t_caps_mcp (newline-delimited JSON-RPC 2.0, protocol
# 2025-03-26). Tools, listed over two pages: echo, add (page 1), fail, picture (page 2).
# Not a product: it exists only to exercise the MCP client of nc serve without any third-party server.
# With -Root DIR it behaves like a server that serves a folder: it refuses to start without that folder, and the tool "add" is
# replaced by "count" (the number of entries of the folder).
# With -Odd it has only "echo" and two tools that go wrong: "die" ends the server with the code 3, "hang" never answers and reads
# nothing more. -Label TEXT: "echo" adds that text.
param([string]$Root = '', [switch]$Odd, [string]$Label = '')
$ErrorActionPreference = 'Stop'
if ($Root) {
    if (-not (Test-Path -LiteralPath $Root -PathType Container)) { [Console]::Error.WriteLine("no such folder: $Root"); exit 1 }
    [Console]::Error.WriteLine("serving $Root, entries: " + @(Get-ChildItem -LiteralPath $Root).Count)
}
$utf8 = New-Object System.Text.UTF8Encoding($false)
$reader = New-Object System.IO.StreamReader([Console]::OpenStandardInput(), $utf8)
$out = [Console]::OpenStandardOutput()
function Send($obj) {
    $b = $utf8.GetBytes((ConvertTo-Json $obj -Depth 20 -Compress) + "`n")
    $out.Write($b, 0, $b.Length)
    $out.Flush()
}
function Text($id, [string]$t, [bool]$err = $false) {
    Send @{ jsonrpc = '2.0'; id = $id; result = @{ content = @(@{ type = 'text'; text = $t }); isError = $err } }
}
[Console]::Error.WriteLine('mcp_test_server: started')
while ($null -ne ($line = $reader.ReadLine())) {
    if (-not $line.Trim()) { continue }
    $m = ConvertFrom-Json $line
    if ($null -eq $m.method -or $null -eq $m.id) { continue }      # answers and notifications
    switch ($m.method) {
        'initialize' {
            Send @{ jsonrpc = '2.0'; id = $m.id; result = @{ protocolVersion = '2025-03-26'; capabilities = @{ tools = @{} }; serverInfo = @{ name = 'ps-test'; version = '1' } } }
        }
        'tools/list' {
            if ($Root) {
                Send @{ jsonrpc = '2.0'; id = $m.id; result = @{ tools = @(@{ name = 'count'; description = 'Counts the entries of the folder.'; inputSchema = @{ type = 'object' } }) } }
            } elseif ($Odd) {
                Send @{ jsonrpc = '2.0'; id = $m.id; result = @{ tools = @(foreach ($n in 'echo', 'die', 'hang') { @{ name = $n; description = $n; inputSchema = @{ type = 'object' } } }) } }
            } elseif ($null -eq $m.params.cursor) {
                Send @{ jsonrpc = '2.0'; id = $m.id; result = @{ nextCursor = 'page2'; tools = @(
                    @{ name = 'echo'; description = 'Echo a text.'; inputSchema = @{ type = 'object'; properties = @{ text = @{ type = 'string' } }; required = @('text') } },
                    @{ name = 'add'; description = 'Add two numbers.'; inputSchema = @{ type = 'object'; properties = @{ a = @{ type = 'number' }; b = @{ type = 'number' } } } }) } }
            } else {
                Send @{ jsonrpc = '2.0'; id = $m.id; result = @{ tools = @(
                    @{ name = 'fail'; description = 'Always fails.' },
                    @{ name = 'picture'; description = 'Returns an image and a text.'; inputSchema = @{ type = 'object' } }) } }
            }
        }
        'tools/call' {
            $a = $m.params.arguments
            switch ($m.params.name) {
                'die' { exit 3 }
                'hang' { while ($true) { Start-Sleep 60 } }
                'echo' { Text $m.id ("echo: " + $a.text + " (env " + $env:NC_TEST_VAR + ")" + $Label) }
                'add' { Text $m.id ([string]([double]$a.a + [double]$a.b)) }
                'count' { Text $m.id ([string]@(Get-ChildItem -LiteralPath $Root).Count) }
                'fail' { Text $m.id 'it failed' $true }
                'picture' { Send @{ jsonrpc = '2.0'; id = $m.id; result = @{ content = @(@{ type = 'image'; data = 'iVBORw0KGgo='; mimeType = 'image/png' }, @{ type = 'text'; text = 'after' }) } } }
                default { Send @{ jsonrpc = '2.0'; id = $m.id; error = @{ code = -32602; message = 'unknown tool' } } }
            }
        }
        default { Send @{ jsonrpc = '2.0'; id = $m.id; error = @{ code = -32601; message = 'method not found' } } }
    }
}
