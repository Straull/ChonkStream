// freshness.h - did the files that were loaded in a conversation change on the disk since? (docs/USAGE.md)
//
// The page loads files with the browser, which gives it names and contents, never paths. It keeps the SHA-256 of each file
// it loaded. When these files lie in a folder of the tool settings (tools.json), the server can find them again there and
// compare them at any time without asking; otherwise the page compares them itself (a folder handle of the browser, or the
// folder chosen again).
//
//   POST /api/context/locate  {"files":[{"path","sha256","size"}]}   -> {"folder":"notes","sub":"thesis","matched":n,"sampled":n}
//                             or {"folder":null}: the folder below which the same files with the same contents are found
//   POST /api/context/check   {"folder","sub","files":[{"path","sha256","size"}]} -> {"checked":n,"files":[{"path",
//                             "state":"changed"|"missing"|"unreadable","sha256","size"}]}: only those that differ
//   POST /api/context/read    {"folder","sub","paths":[..]} -> {"files":[{"path","text","sha256","size"} | {"path","error"}]}
//                             and "bytes" (one character per byte) when the file is not valid UTF-8: the page decodes it
//
// Only folders the user listed in the tool settings, with the confinement of the folder tools (fstools.h), and only while the
// tools are on. These routes serve the page (they need its token); the model cannot call them. Nothing is remembered.
#pragma once
