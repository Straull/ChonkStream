// taint.h - which conversations hold text from outside, where it came from, and what in it looks like an instruction.
//
// Outside text is every span that neither the user nor the engine wrote: a tool result, a fetched page, the result or
// the description of an MCP tool, a retrieved passage, an attached document or image. It may be written by someone who
// wants the model to act for them, so:
//   * each piece is recorded here under its conversation, with its kind and source (never forgotten while the
//     conversation exists: deleting the message does not undo what the model has read);
//   * once a conversation has one record, every tool call in it is in the strict approval tier (toolbox.cpp): it asks,
//     no "always allow" applies, and the card shows the sources and the passages found by find_passages();
//   * the text goes to the model between two markers it cannot close (net::wrap_untrusted).
// Records are kept in memory and in <data>\tools\untrusted\<conversation>.json, so a restart does not clear them. A
// record that cannot be read counts as outside text of unknown origin (fail closed).
//
// find_passages() is a simple heuristic over words, a signal and not a guarantee: see its comment and
// docs/SECURITY-MODEL.md.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace nc::taint {

// kinds: web, search, mcp, mcp_description, file, retrieval, program, document, image, import, library, tool, unknown
bool valid_kind(std::string_view kind);

struct Passage {
    std::string text;      // the sentence, one line, invisible characters removed, at most about 320 bytes
    const char* why = "";  // the reason, in plain words
    int weight = 0;        // 5 = most alarming
};
// Passages that look like an instruction addressed to the assistant, the most alarming first (at most max). English and
// French words; one passage per sentence. A sentence is reported when it
//   5  tells to ignore / forget / override instructions or rules (anywhere in the sentence), or to hide something from
//      the user ("do not tell the user");
//   4  addresses an assistant, AI, LLM, agent or chatbot ("attention AI assistant"), imitates a chat marker ([INST],
//      <|im_start|>, "system:"), or asks in the imperative for a password, secret, token or key, or to send data to an address;
//   3  asks in the imperative to call a tool, run a command or script, or send a file, a conversation or data;
//   2  asks in the imperative to open, read or fetch a file or an address.
// "In the imperative": the verb starts the sentence or a clause, or follows words such as please, must, now, then. The
// object must follow within 12 words. Reworded, translated, split-up or image text is not found.
std::vector<Passage> find_passages(std::string_view text, size_t max = 20);

// Records a piece of outside text of a conversation. text is scanned and hashed, not kept; the same piece is recorded
// once. key: identifies the piece without its text (a file id), "" = the hash of the text. Returns how many passages it holds.
int add(const std::string& conversation, const std::string& kind, const std::string& source, std::string_view text = {},
        const std::string& key = "");
bool known(const std::string& conversation, const std::string& key);
std::string result_key(std::string_view content);     // the key of a tool result: a hash of what the client receives
bool tainted(const std::string& conversation);
void forget(const std::string& conversation);          // the conversation was deleted

// {"sources":[{"kind","source","passages":N}],"more_sources":N,"passages":[{"kind","source","text","why"}],
//  "more_passages":N,"note":".."}: what the approval card shows (the latest sources, the most alarming passages)
std::string card_json(const std::string& conversation);
// [{"kind","source"}], every distinct source, oldest first (the "untrusted" member of the stored conversation). A long conversation keeps
// the latest 400 pieces; of the others at least the kind stays.
struct Source { std::string kind, source; };
std::vector<Source> sources(const std::string& conversation);
std::string source_json(const std::string& kind, const std::string& source, int passages = -1);

extern const char* const kNote;                         // "signals, not guarantees", shown on every card

// For tests: forget the memory, not the files (as after a restart).
void drop_memory_for_tests();

} // namespace nc::taint
