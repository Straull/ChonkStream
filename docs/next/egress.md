# The network exit (src/net)

Version 1.2 gives the model tools that can reach the web (web_fetch, web_search providers) and lets sandboxed tools
and MCP servers run. All of their network traffic has to leave the engine through one module, `src/net/egress.*`.
Nothing else in the engine opens an outgoing connection.

It has two entry points:

- `Egress::fetch()`: one HTTP or HTTPS request, used by web_fetch. It uses WinHTTP, but WinHTTP only ever talks to
  a private tunnel inside the engine. The tunnel runs for one fetch at a time, accepts connections from the engine's
  own process only (it checks which process owns the connecting socket), and connects only to the host and port that
  fetch approved for the current hop. So the address checks below are applied to the address that is really used.
- `Proxy`: a CONNECT and forward-HTTP proxy bound to 127.0.0.1 on a random port, for sandboxed processes and level-2
  MCP servers. Every client gets its own token. Give the client `proxy_url(token)` (`http://nc:<token>@127.0.0.1:<port>`)
  as its HTTP(S) proxy. Requests that have no token or a wrong one get 407.

## What is enforced

On every hop and every connection:

- **Schemes.** Only http and https. A redirect from https to http is refused.
- **Strict URLs.** These are refused: user info (`user@host`), percent-encoded or non-ASCII hosts (use the `xn--`
  form), trailing dots, backslashes, control characters, and IPv6 zone ids. IPv4 written in decimal, octal or
  hexadecimal, or in short forms (`127.1`, `2130706433`, `0x7f.1`, `0177.0.0.1`), is refused. So are single-label
  names and local or reserved names (`localhost`, `.local`, `.internal`, `.lan`, `.home.arpa`, `.onion`, `.test`,
  `.invalid`, ...). Upper or mixed case in the scheme and host is lowered before any check.
- **Addresses.** The host name is resolved once per connection, and the connection goes only to an address that
  passed the check. Nothing is resolved a second time, which is the protection against DNS rebinding. If any
  address of a name is refused, the whole name is refused. Refused classes:
  - IPv4: loopback, private, link-local (which includes cloud metadata at 169.254.169.254), carrier-grade NAT,
    multicast, 0.0.0.0/8, broadcast, documentation, benchmark and other reserved ranges.
  - IPv6: `::`, `::1`, IPv4-mapped, IPv4-compatible, 6to4, Teredo, NAT64 forms of non-public IPv4 addresses,
    unique-local, site-local, link-local, multicast, documentation, and everything outside 2000::/3.
- **Ports.** 80 and 443 by default (`Policy::ports`).
- **Host policy.** Each project has an allow-list (exact names or `*.suffix`). Other hosts are either refused or
  asked about (`ask_other_hosts`). The approval callback answers. **With no callback the answer is no.** Within one
  fetch, a redirect to a different host is asked about again.
- **Redirects.** WinHTTP never follows them. The fetch follows at most 5 itself (`Limits::max_redirects`), and each
  hop is checked again with all of the rules above.
- **WinHTTP settings.** Cookies, automatic authentication, automatic logon, keep-alive, redirects, client
  certificates and proxy auto-detection (WPAD) are all off. Certificate validation is always on, and TLS must be 1.2
  or later. No Authorization header is ever added.
- **Caps.** Time for the whole fetch with all its hops (20 s). Bytes received on the wire per hop (8 MB), which the
  tunnel enforces by closing the connection. Body after decompression (16 MB), which stops decompression bombs.
  Request body (1 MB). For the proxy: life of a connection (10 min), bytes per connection (256 MB), 32 connections
  at once, and 10 s to send the request head.
- **Content types.** Only text is turned into text: HTML, XHTML, plain text, Markdown, CSV and TSV, XML, JSON,
  RSS and Atom. Other types are refused. A response with no type is accepted only if it holds no NUL byte.
  Content encodings: gzip and deflate only.
- **Text extraction** (`page_text`):
  - Fetched text comes back as a warning line, then `URL:` and `Title:` lines and the text inside
    `<untrusted_content id="<random>" source="...">...</untrusted_content id="<random>">`.
  - If the fetched text contains that marker itself, the marker is defaced, so a page cannot close the block early.
  - These are dropped: script, style, template, svg, iframe and similar elements, elements marked hidden (the
    `hidden` attribute, `aria-hidden="true"`, and inline `display:none`, `visibility:hidden`, `font-size:0`,
    `opacity:0` and similar), HTML comments, and invisible characters (zero-width, bidirectional controls, Unicode
    tag characters, variation selectors, soft hyphen, other control characters). The text gives the count of
    removed invisible characters.
  - Invalid UTF-8 becomes U+FFFD. The text is capped (40,000 characters by default).
- **Plain-HTTP forwarding by the proxy.** Cookie, Authorization and Proxy-* headers are removed. Each connection
  carries one request. Chunked request bodies are refused (411).
- **Ledger.** Every request writes one JSON line to a local file (16 MB, then rotated, 5 files kept). The line
  holds: time, client (`web_fetch`, `proxy:<label>`), project, conversation, method, scheme, host, port, path, wire
  bytes out and in, status, decision, reason, outcome and warnings. The line never holds the query string or a
  body. When an exfiltration signal fired, the path is replaced by `[redacted]`. `Ledger::summary_json(conversation)`
  answers "what left this machine during this conversation": totals, plus each host with its byte counts and
  clients.

## Exfiltration signals: signals, not guarantees

These are checked before the request is sent:
- base64-like runs of 40 or more characters, or hexadecimal runs of 32 or more, in the URL (decoded) or the body;
- long encoded-looking labels in the host name (DNS exfiltration);
- text that also appears in a private context the caller supplies (`PrivateContext`, a sampled 24-character
  shingle match, at most 4 MB).

A signal always goes to the approval callback, even for an allowed host. With no callback, the request is refused.
Signals are never dropped and never allowed without a question.

They do **not** catch: data that is encrypted, compressed or re-encoded with another alphabet, paraphrased, split
over many small requests, or hidden in the choice of URLs, in timing, or in which host is asked. Nor do they catch
anything inside TLS that the proxy forwards (see below). What goes into `PrivateContext` is the caller's choice. If
the user's own question goes in, a search query that repeats it will ask every time.

## What is NOT enforced (stated honestly)

- **Inside TLS the proxy is blind.** For https through the proxy it sees only the host name in CONNECT, the port, and
  byte counts. It does not see the path, the headers, the body, or the server name the client sends in TLS (SNI).
  A sandboxed tool that has been allowed to reach `api.example.org:443` can send anything there, and can try to use
  that server as a relay. The fetch function is different: it sees the full URL and body, because it builds them.
- **Allowed hosts are trusted with what is sent to them.** The engine cannot tell whether an allowed host stores or
  passes on what it receives (search engines, pastebins, URL shorteners, open redirectors on an allowed host).
  Keep the allow-list short.
- **The proxy only covers clients that use it.** Programs that ignore the proxy settings can still open sockets
  directly, unless the sandbox blocks direct network access (it does at levels 0 and 1, not at level 2).
  The proxy is an exit for well-behaved clients plus a ledger. It is not a firewall.
- **The proxy token can be read by other local processes.** Any local process that learns a token can use the proxy
  under that client's name, with the same rules. The private tunnel of a fetch does not have this weakness because
  it checks the owning process.
- **Windows certificate chain building may go to the network by itself.** To fetch a missing intermediate
  certificate, Windows may make its own request to the address the server's certificate names. That request does
  not go through this module. Revocation checking is left off for the same reason.
- **A name that changes its answers between connections.** Each connection is checked, so a rebinding answer is
  refused when it comes. A name that is public on one connection and private on a later one is refused on the later
  one.
- Proxied plain-HTTP responses are passed on unchanged. Their content type and size are capped per connection, not
  inspected.
- The HTML-to-text step is a small hand-written parser, not a browser. Text hidden by CSS classes or external style
  sheets is not detected; only inline styles are.

## Interface for the integration

- Headers: `src/net/egress.h` (rules, `Egress`, `Proxy`, `Ledger`, `PrivateContext`), `src/net/egress_text.h`
  (`page_text`), and `src/net/egress_cli.h` (`egress_command`, meant to be registered as `nc egress`).
- The web_fetch tool builds `Policy{allowed_hosts = tools.json web.allowed_hosts, approve = <the approval flow>}`,
  calls `fetch()`, then `page_text()`, and returns `PageText::inner` (toolbox.cpp adds the markers). An "always allow" answer becomes
  `set_allowed_hosts()`.
- Sandboxed tools and level-2 MCP servers: start one `Proxy` per server, `add_client(label, project, conversation)`,
  and pass `HTTP_PROXY` / `HTTPS_PROXY` = `proxy_url(token)` to the child. Call `stop()` at shutdown.
- WinHTTP, iphlpapi and bcrypt are loaded from System32 at run time, so build.ps1 needs no change (ws2_32 comes from
  the `<winsock2.h>` include).
- `Policy::test_allow_addresses` and `g_test_tunnel_hook` are for tests only. Never set them in the engine.

Command line (in the test binary for now: `t_egress cli ...`):

    egress fetch <url> [--allow HOST]... [--ask] [--text] [--max-chars N] [--ledger FILE]
    egress proxy [--allow HOST]... [--ask] [--ports 80,443] [--client NAME] [--ledger FILE]
    egress ledger <FILE> [--conversation ID]

## Tests

`build\t_egress.exe` needs no model, no GPU and no network. It checks:
- the URL parser and the address classifier on about 75 refused forms;
- the resolver check, with injected answers (public-looking names that resolve to private, mixed, mapped and
  metadata addresses);
- redirects: to a private address, to a private name, with user info, a chain longer than the limit, and https to
  http (checked on the redirect rule only, because the tests have no local TLS server);
- the caps: oversized body with and without Content-Length, a slow body, a gzip bomb;
- refused content types and encodings, and hidden text;
- the approval rules: a request to a host that is not allowed, with no callback, is refused and nothing is sent;
  signals on allowed hosts are asked about;
- the private tunnel refusing another process;
- the proxy: tokens, refused CONNECT targets, header stripping, origin-form and chunked refusals;
- the ledger: no query string, no body, rotation and summary.

`t_egress real <url>` makes one real request.
