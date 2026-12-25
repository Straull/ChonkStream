// chat.h — Mistral v15 chat template as a TOKEN-level grammar, and the parser of generated ids.
// Spec: docs/spec/07-tokenizer-and-chat-template.md sections 4-6.
//
//   prompt    := BOS [SYSTEM_PROMPT T(system) /SYSTEM_PROMPT] [AVAILABLE_TOOLS T(tools_json) /AVAILABLE_TOOLS]
//                MODEL_SETTINGS T({"reasoning_effort": "<effort>"}) /MODEL_SETTINGS  turn*
//   user      := INST T(content) /INST
//   assistant := [THINK T(reasoning) /THINK] T(content) (TOOL_CALLS T(name) ARGS T(arguments))* EOS
//   tool      := TOOL_RESULTS T(content) /TOOL_RESULTS
//
// Special tokens are emitted as ids (looked up by token_str in the Tekken file, never hard-coded); every text
// segment T(x) is BPE-encoded on its own, so text typed by the user can never become a control token and no BPE
// piece spans a segment boundary. There is no generation-prompt token: the model continues after the last /INST.
//
// Additions to the interface of the assignment: ChatMessage has two optional members (reasoning, tool_calls),
// build_prompt has an optional tools_json argument, and the turn-level helpers (chat_begin, chat_user, ...) are
// exposed so that a front-end can extend a prompt incrementally (the previous ids stay a prefix: cache friendly).
#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "tekken.h"

namespace nc {

struct Json;

struct ToolCall {
    std::string name;
    std::string arguments;      // JSON text, used verbatim ("" is rendered as {})
};

struct ContentPart {
    enum Kind { TEXT = 0, IMAGE = 1 };
    Kind kind = TEXT;
    std::string text;           // TEXT: UTF-8 text chunk
    std::string mime;           // IMAGE: MIME type (e.g. "image/png")
    std::vector<u8> image;      // IMAGE: raw encoded image bytes
    u64 hash = 0;               // IMAGE: 64-bit content hash (for embedding & prefix cache keys)
};

struct ChatMessage {
    std::string role;           // "system" (first message only), "user", "assistant", "tool"
    std::string content;
    std::string reasoning;      // assistant only: replayed as [THINK]..[/THINK] before the content
    std::vector<ToolCall> tool_calls;   // assistant only
    std::vector<ContentPart> parts;     // optional multimodal parts (user only; empty => plain `content`)
    int index = -1;                     // its place in the request, for messages and counts that name it (the server joins user messages
                                        // that follow each other); -1: its place in the list
};

struct ImageLayout {
    int merged_h = 0;
    int merged_w = 0;
};

struct PromptEmbedRef {
    size_t token_index = 0;     // index in the rendered prompt token vector
    int image_ordinal = 0;      // 0-based index among all IMAGE parts across the conversation
    int patch_index = 0;        // 0 .. merged_h * merged_w - 1
};

bool chat_has_images(const std::vector<ChatMessage>& messages);

// Validation of spec section 4 (roles, alternation, effort). Returns "" if the conversation can be rendered,
// otherwise the reason.
std::string chat_error(const std::vector<ChatMessage>& messages, const std::string& reasoning_effort);

// messages[i] is a user message that follows tool results, or calls without results, while the user's turn before them has no
// answer yet (the tool loop was given up). The template wants an answer there: an empty one is rendered, its EOS alone, in front of the
// user message. It is what the chat page sends for this case.
bool chat_implied_turn(const std::vector<ChatMessage>& messages, size_t i);

// Exactly {"reasoning_effort": "<effort>"} (one space after the colon). Dies unless effort is low, high or max.
std::string model_settings_json(const std::string& reasoning_effort);

// The whole prompt, ready for prefill. Dies with the message of chat_error() on an invalid conversation and if a
// special token the conversation needs is absent from the tokenizer. tools_json, if not empty, is the already
// serialised tool list (JSON with ", " and ": " separators, spec section 4); it is encoded verbatim. An empty list
// ("", "[]" or "null") emits no tools block at all, as in the reference template.
std::vector<int> build_prompt(const Tekken& tok, const std::vector<ChatMessage>& messages,
                              const std::string& reasoning_effort, const std::string& tools_json = "");

// Building blocks (append to ids; no validation of the conversation structure).
void chat_begin(const Tekken& tok, const std::string* system, const std::string& reasoning_effort,
                const std::string& tools_json, std::vector<int>& ids);       // BOS [system] [tools] settings
void chat_user(const Tekken& tok, std::string_view content, std::vector<int>& ids);
void chat_user_mm(const Tekken& tok, const ChatMessage& m, int img_id, int img_break_id, int img_end_id,
                  const std::vector<ImageLayout>& layouts, int& img_cursor,
                  std::vector<int>& ids, std::vector<PromptEmbedRef>& refs);
std::vector<int> build_prompt_mm(const Tekken& tok, const std::vector<ChatMessage>& messages,
                                 const std::string& reasoning_effort, int img_id, int img_break_id, int img_end_id,
                                 const std::vector<ImageLayout>& layouts, std::vector<PromptEmbedRef>& refs,
                                 const std::string& tools_json = "");
void chat_assistant(const Tekken& tok, const ChatMessage& m, std::vector<int>& ids);     // ends with EOS
// A11 (continue, rendered path): the assistant message LEFT OPEN — no EOS; with reasoning and empty content, no
// [/THINK] either (the answer goes on inside the reasoning). Tool calls are not rendered (continue refuses them).
void chat_assistant_open(const Tekken& tok, const ChatMessage& m, std::vector<int>& ids);

// How many tokens each part of a rendered prompt takes (POST /v1/tokenize). header = BOS + the settings block;
// system and tools = their blocks with their control tokens (0 when absent); one entry per message after the leading
// system message (index = ChatMessage::index, else its place in `messages`), control tokens included; reasoning_tokens = the [THINK] block of
// an assistant message, image_tokens = the [IMG] / [IMG_BREAK] / [IMG_END] ids of a user message.
struct PromptCounts {
    struct Msg { int index = 0; std::string role; int tokens = 0, reasoning_tokens = 0, image_tokens = 0; };
    int header = 0, tools = 0, system = 0;
    std::vector<Msg> messages;
};
// Exactly the ids of build_prompt (no image) or build_prompt_mm (layouts / refs as there), with the counts. Expects a
// conversation that chat_error() accepts (dies otherwise, as build_prompt does). Thread-safe (const tokenizer).
std::vector<int> build_prompt_counted(const Tekken& tok, const std::vector<ChatMessage>& messages, const std::string& reasoning_effort,
                                      int img_id, int img_break_id, int img_end_id, const std::vector<ImageLayout>& layouts,
                                      std::vector<PromptEmbedRef>& refs, PromptCounts& counts, const std::string& tools_json = "");
void chat_tool_result(const Tekken& tok, std::string_view content, std::vector<int>& ids);

// ---- tool calling on the server (POST /v1/chat/completions "tools", contract A6)
// Python str.strip(): leading and trailing white space (str.isspace) removed. Used for tool names and arguments.
std::string strip_space(const std::string& s);
// True when every code point of s is white space (str.isspace), or s is empty.
bool all_space(std::string_view s);
// "" if `tools` is a valid OpenAI tool list (an array of at most 128 {"type":"function","function":{"name",
// "description"?,"parameters"?}}, name matching ^[A-Za-z0-9_-]{1,64}$), else the reason.
std::string tools_error(const Json& tools);
// The canonical text of a tool list for the [AVAILABLE_TOOLS] block: the value as received (key order kept) with the
// separators ", " and ": ", non-ASCII kept as UTF-8, '/' not escaped, numbers as Python's json.dumps writes them.
// The same JSON value always gives the same bytes (the cached prefix stays valid). "" for an empty array.
std::string tools_json_canonical(const Json& tools);

// State machine over GENERATED ids (spec section 6). Always starts in CONTENT, whatever the prompt contained.
//   output := [THINK reasoning /THINK] content (TOOL_CALLS name ARGS json)* EOS
struct OutputParser {
    enum Channel { CONTENT = 0, REASONING = 1, TOOL_NAME = 2, TOOL_ARGS = 3 };
    struct Delta {
        Channel channel;
        int tool_index;         // index into tool_calls for TOOL_NAME / TOOL_ARGS, else -1
        std::string text;       // complete UTF-8 (a sequence split over tokens is held back until it is complete)
    };
    struct Result {
        std::string reasoning;              // trailing whitespace stripped
        std::string content;                // stripped when tool calls are present (whitespace-only content dropped)
        std::vector<ToolCall> tool_calls;   // name stripped; arguments stripped, "" -> {}; if they start with a complete
                                            // JSON value only that value is kept (text after it is dropped), otherwise
                                            // (incomplete or not JSON) the stripped text is returned as generated
        bool has_reasoning = false;         // a [THINK] was generated
        bool finished = false;              // EOS was generated
    };

    explicit OutputParser(const Tekken& tok);
    // Feeds one generated id. Returns false when the id was EOS (generation must stop) or EOS was seen before.
    // Text produced by this id is appended to *deltas (0..2 entries) if deltas is not null.
    bool feed(int id, std::vector<Delta>* deltas = nullptr);
    void finish(std::vector<Delta>* deltas = nullptr);     // end of generation without EOS: flush a partial sequence
    void reset();
    Result result() const;

    // raw accumulated text per channel (no stripping)
    Channel state = CONTENT;
    bool done = false, saw_think = false;
    std::string reasoning, content;
    std::vector<ToolCall> tool_calls;

    const Tekken* tok;
    int id_think, id_end_think, id_tool_calls, id_args;    // -1 if the tokenizer has no such token
    StreamDecoder dec;

  private:
    std::string& target();
    void emit(std::string_view bytes, std::vector<Delta>* deltas);
    void flush(std::vector<Delta>* deltas);
    void append(const std::string& text, std::vector<Delta>* deltas);
};

} // namespace nc
