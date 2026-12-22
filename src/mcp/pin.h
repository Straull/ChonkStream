// pin.h - what the user approved for each MCP server, kept in <data>\mcp.lock, and the comparison made at every start.
//
// An MCP server is code and text written by others, and both can change after the user has looked at them (an update, a
// taken-over package, a server that shows other tools the second time). So the lock file keeps, for each approved server:
//   * the command, its arguments, the program it resolves to and the SHA-256 of that file;
//   * the SHA-256 of the package files named on the command line (a script, a .jar, a .js ...);
//   * the access asked for in mcp.json (network, folders, ...) and the names (never the values) of its variables;
//   * the name, description and input schema of every tool, with their SHA-256.
// client.cpp compares all of it at every start and at every tool listing. A difference stops the server until the user
// approves the diff. A server that is not in the file, or whose program or configuration changed, first runs in
// quarantine: sandbox level 0, none of its folders (empty ones take their place), no network, whatever mcp.json asks, only
// to list its tools; then it is stopped and waits for the approval. A lock file that cannot be read approves nothing.
//
// Not covered: the other files the program loads (modules, DLLs), and what a server answers to a call. pin_notes() says so
// where it matters. See docs/SECURITY-MODEL.md.
#pragma once
#include <string>
#include <vector>

#include "../tools/tjson.h"
#include "client.h"

namespace nc::mcp {

struct PinnedFile { std::string path, sha256; };
struct PinnedTool {
    std::string name;
    std::string description;      // what the model may see: valid UTF-8, no invisible character, cut to 4000 characters
    std::string schema;           // the input schema, members sorted
    std::string sha256;           // of the name, the whole description as received, and the schema
    size_t hidden = 0;            // invisible characters removed from the description
};
struct Pin {
    bool http = false;
    std::string url;                                    // http
    std::string command, program, program_sha256;       // stdio
    std::vector<std::string> args, names;               // names: of the variables (stdio) or headers (http), sorted
    std::vector<PinnedFile> files;
    std::string access;                                 // the "sandbox" object and cwd, in words
    std::vector<PinnedTool> tools;                      // sorted by name
    std::string marker;                                 // id of the untrusted markers around its descriptions: kept, so
                                                        // that the tool list has the same bytes after a restart
    long long approved = 0;                             // Unix time
};

// The files that were hashed, kept open without write or delete sharing until the server has read them.
struct FileLocks {
    std::vector<void*> h;
    ~FileLocks();
    FileLocks() = default;
    FileLocks(const FileLocks&) = delete;
    FileLocks& operator=(const FileLocks&) = delete;
};

std::string sha256_hex(const void* p, size_t n);

// Why this command may not start: it downloads code when it starts (a package runner such as npx or uvx, a shell line or a
// batch file that calls one, a script given by URL), so no hash can say what will run. "" when it does not. A word list:
// it catches the usual commands, not a program made to hide it. exe: the resolved program, or "".
std::string download_refusal(const ServerConf& c, const std::wstring& exe);

// The files of the command line that are code: they are hashed, and their folder is readable for the server.
std::vector<std::wstring> code_files(const ServerConf& c, const std::wstring& exe);
// The read-only folders a server needs to run at all: that of its program and of its code files (for a file in
// node_modules that folder, else the nearest parent with a package.json or pyproject.toml, at most 3 levels up). Never a
// personal folder: err then says which program to move.
bool code_folders(const ServerConf& c, const std::wstring& exe, std::vector<std::wstring>& out, std::string& err);
// What the lock file does not cover for this command, for the approval card.
std::vector<std::string> pin_notes(const ServerConf& c, const std::wstring& exe);

// Fills everything but the tools. false (with err) when a file cannot be read.
bool make_pin(const ServerConf& c, const std::wstring& exe, Pin& out, FileLocks& locks, std::string& err);
// One tool as listed by the server; description: as received.
PinnedTool pin_tool(const std::string& name, const std::string& description, const tj::Value& schema);

// The lock file: 1 = found, 0 = this server is not in it, -1 = the file is there and cannot be read.
int lock_find(const std::string& server, Pin& out);
bool lock_store(const std::string& server, const Pin& p, std::string& err);

struct Change { std::string what, before, after; };
std::vector<Change> compare_config(const Pin& approved, const Pin& now);      // command, program, files, access
std::vector<Change> compare_tools(const Pin& approved, const Pin& now);       // names, descriptions, schemas

// Sentences that look like an instruction to the model (taint::find_passages) in the tools of now that are new or
// different from approved (null: all), as [{"tool","text","why"}].
std::string flagged_json(const Pin* approved, const Pin& now);

// What the model gets of a tool. Its free text (description, and the titles, descriptions, examples and unknown members of
// the schema) goes between the untrusted markers in the description; the schema keeps names, types and allowed values.
std::string model_description(const std::string& server, const PinnedTool& t, const std::string& marker);
std::string model_schema(const PinnedTool& t);

} // namespace nc::mcp
