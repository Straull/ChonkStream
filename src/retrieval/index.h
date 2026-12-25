// index.h - local retrieval over a folder larger than the context (contract B6).
//
// A simple lexical index: the text files of a tools.json folder are cut into generous chunks (a whole file when it
// is at most 6,000 bytes, else pieces of about 6,000 bytes cut at line ends with one line of overlap), the terms of
// each chunk are counted, and a query ranks the chunks with BM25 (k1 1.2, b 0.75). The best chunks are read again from
// disk and returned as a <sources> block with numbered citations, cut at a token budget.
//
// Confinement is the folder tools' one: only tools.json folders, junctions and links are never followed, and every
// file is opened and checked with GetFinalPathNameByHandle at build time and again when it is read for a query.
// Indexes are built one at a time on one below-normal-priority thread and stored in <data>\retrieval\<name>\
// (index.bin + meta.json). The text of a source is data for the model, never an instruction to the engine.
#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "../tools/settings.h"
#include "../tools/tjson.h"
#include "../tools/types.h"

namespace nc::retrieval {

// ---- building blocks (exposed for the tests)
// Lower-cased runs (accents and other alphabets too) of letters, digits and '_'; a run that holds '_' or a lower-to-upper /
// letter-to-digit change also gives its parts ("parseHttpRequest_v2" -> parsehttprequest_v2 parse http request v2).
// Runs longer than 64 characters are skipped. Typographic apostrophes, quotes, dashes, spaces and symbols separate words like
// their ASCII forms. Chinese and Japanese put no space between words: such text gives each pair of neighbours (one character alone: itself).
void split_terms(std::string_view text, std::vector<std::string>& out);
struct Span { size_t off = 0, len = 0; int start_line = 1, end_line = 1; };
std::vector<Span> chunk_text(std::string_view text, size_t target = 6000);
// Does a file name belong to the store's text-file list?
bool is_text_name(std::string_view name);

// ---- routes (bodies of the answers; status set by each call)
std::string create_index(const tj::Value& body, int& status);       // POST /api/retrieval/indexes -> 202
std::string list_indexes();                                          // GET  /api/retrieval/indexes
std::string get_index(const std::string& name, int& status);         // GET  /api/retrieval/indexes/{name}
std::string delete_index(const std::string& name, int& status);      // DELETE
std::string query_index(const std::string& name, const tj::Value& body, int& status);   // POST .../{name}/query

// The retrieval_search tool (B2): content = the context block.
tools::ToolOut search_tool(const tools::Settings& s, const tj::Value& args);
// Names of the ready indexes (for the tool's description and "offered").
std::vector<std::string> ready_names();

// For tests: waits until no build is queued or running (at most timeout_ms). Returns false on timeout.
bool wait_idle(int timeout_ms);
// For tests: forget the in-memory state (the next call scans <data>\retrieval again).
void reset_for_tests();

} // namespace nc::retrieval
