// chat.cpp — see chat.h. Spec: docs/spec/07-tokenizer-and-chat-template.md sections 4-6.
#include "chat.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "../load/json.h"

namespace nc {

static bool effort_ok(const std::string& e) { return e == "low" || e == "high" || e == "max"; }

bool chat_implied_turn(const std::vector<ChatMessage>& messages, size_t i) {
    if (messages[i].role != "user") return false;
    size_t k = i;
    while (k > 0 && (messages[k - 1].role == "tool" || (messages[k - 1].role == "assistant" && !messages[k - 1].tool_calls.empty()))) k--;
    return k < i && k > 0 && messages[k - 1].role == "user";
}

std::string chat_error(const std::vector<ChatMessage>& messages, const std::string& effort) {
    if (!effort_ok(effort)) return "reasoning_effort should be one of low, high, max, got '" + effort + "'";
    int index = 0;                                  // counts user messages and assistant messages without tool calls
    for (size_t i = 0; i < messages.size(); i++) {
        const ChatMessage& m = messages[i];
        const size_t at = m.index >= 0 ? (size_t)m.index : i;          // as the client counts
        if (m.role == "system") {
            if (i != 0) return strf("message %zu: a system message is only accepted as the first message", at);
            if (!m.reasoning.empty() || !m.tool_calls.empty()) return "the system message cannot carry reasoning or tool calls";
            continue;
        }
        if (m.role != "user" && m.role != "assistant" && m.role != "tool")
            return strf("message %zu: only system, user, assistant and tool roles are supported, got '%s'", at, m.role.c_str());
        if (m.role != "assistant" && (!m.reasoning.empty() || !m.tool_calls.empty()))
            return strf("message %zu: only assistant messages can carry reasoning or tool calls", at);
        if (m.role == "assistant") {
            // An answer that ended while the model was still thinking has no text. A client that does not know "reasoning_content"
            // sends it back empty: a turn with nothing in it. As the last message there is nothing it could mean.
            if (i + 1 == messages.size() && m.content.empty() && m.reasoning.empty() && m.tool_calls.empty())
                return strf("message %zu: the last assistant message needs content or tool calls", at);
            for (const ToolCall& c : m.tool_calls)
                if (c.name.empty()) return strf("message %zu: tool call without a name", at);
        }
        if (chat_implied_turn(messages, i)) index++;
        if (m.role == "user" || (m.role == "assistant" && m.tool_calls.empty())) {
            if ((m.role == "user") != (index % 2 == 0))
                return strf("message %zu: after the optional system message, roles must alternate user and assistant "
                            "(tool calls and tool results excepted); put answers that follow each other into one message", at);
            index++;
        }
    }
    return std::string();
}

std::string model_settings_json(const std::string& effort) {
    if (!effort_ok(effort)) die("reasoning_effort should be one of low, high, max, got '%s'", effort.c_str());
    return "{\"reasoning_effort\": \"" + effort + "\"}";
}

// The tools block is emitted iff the tool list is non-empty (spec section 4, jinja:33-35): "" and a serialised
// EMPTY list ("[]", "null", possibly with JSON whitespace) both mean "no tools".
static bool has_tools(const std::string& tools_json) {
    std::string t;
    for (char c : tools_json)
        if (!(c == ' ' || c == '\t' || c == '\n' || c == '\r')) t.push_back(c);
    return !(t.empty() || t == "[]" || t == "null");
}

void chat_begin(const Tekken& tok, const std::string* system, const std::string& effort, const std::string& tools_json,
                std::vector<int>& ids) {
    const std::string settings = model_settings_json(effort);
    ids.push_back(tok.bos);
    if (system) {
        ids.push_back(tok.special("[SYSTEM_PROMPT]"));
        tok.encode(*system, ids);
        ids.push_back(tok.special("[/SYSTEM_PROMPT]"));
    }
    if (has_tools(tools_json)) {
        ids.push_back(tok.special("[AVAILABLE_TOOLS]"));
        tok.encode(tools_json, ids);
        ids.push_back(tok.special("[/AVAILABLE_TOOLS]"));
    }
    ids.push_back(tok.special("[MODEL_SETTINGS]"));
    tok.encode(settings, ids);
    ids.push_back(tok.special("[/MODEL_SETTINGS]"));
}

bool chat_has_images(const std::vector<ChatMessage>& messages) {
    for (const ChatMessage& m : messages)
        for (const ContentPart& p : m.parts)
            if (p.kind == ContentPart::IMAGE) return true;
    return false;
}

void chat_user(const Tekken& tok, std::string_view content, std::vector<int>& ids) {
    ids.push_back(tok.special("[INST]"));
    tok.encode(content, ids);
    ids.push_back(tok.special("[/INST]"));
}

void chat_user_mm(const Tekken& tok, const ChatMessage& m, int img_id, int img_break_id, int img_end_id,
                  const std::vector<ImageLayout>& layouts, int& img_cursor,
                  std::vector<int>& ids, std::vector<PromptEmbedRef>& refs) {
    if (m.parts.empty()) {
        chat_user(tok, m.content, ids);
        return;
    }
    ids.push_back(tok.special("[INST]"));
    for (const ContentPart& part : m.parts) {
        if (part.kind == ContentPart::TEXT) {
            if (!part.text.empty()) tok.encode(part.text, ids);
        } else {
            if (img_cursor < 0 || img_cursor >= (int)layouts.size())
                die("chat_user_mm: image layout %d missing (have %zu)", img_cursor, layouts.size());
            const ImageLayout& ly = layouts[(size_t)img_cursor];
            int patch = 0;
            for (int r = 0; r < ly.merged_h; r++) {
                for (int c = 0; c < ly.merged_w; c++) {
                    refs.push_back({ids.size(), img_cursor, patch++});
                    ids.push_back(img_id);
                }
                ids.push_back(r + 1 < ly.merged_h ? img_break_id : img_end_id);
            }
            img_cursor++;
        }
    }
    ids.push_back(tok.special("[/INST]"));
}

std::vector<int> build_prompt_mm(const Tekken& tok, const std::vector<ChatMessage>& messages, const std::string& effort,
                                 int img_id, int img_break_id, int img_end_id,
                                 const std::vector<ImageLayout>& layouts, std::vector<PromptEmbedRef>& refs,
                                 const std::string& tools_json) {
    std::string err = chat_error(messages, effort);
    if (!err.empty()) die("chat: %s", err.c_str());
    refs.clear();
    std::vector<int> ids;
    size_t first = 0;
    if (!messages.empty() && messages[0].role == "system") {
        chat_begin(tok, &messages[0].content, effort, tools_json, ids);
        first = 1;
    } else chat_begin(tok, nullptr, effort, tools_json, ids);
    int img_cursor = 0;
    for (size_t i = first; i < messages.size(); i++) {
        const ChatMessage& m = messages[i];
        if (chat_implied_turn(messages, i)) ids.push_back(tok.eos);
        if (m.role == "user") chat_user_mm(tok, m, img_id, img_break_id, img_end_id, layouts, img_cursor, ids, refs);
        else if (m.role == "assistant") chat_assistant(tok, m, ids);
        else chat_tool_result(tok, m.content, ids);
    }
    return ids;
}

void chat_assistant(const Tekken& tok, const ChatMessage& m, std::vector<int>& ids) {
    if (!m.reasoning.empty()) {
        ids.push_back(tok.special("[THINK]"));
        tok.encode(m.reasoning, ids);
        ids.push_back(tok.special("[/THINK]"));
    }
    tok.encode(m.content, ids);
    for (const ToolCall& c : m.tool_calls) {
        ids.push_back(tok.special("[TOOL_CALLS]"));
        tok.encode(c.name, ids);
        ids.push_back(tok.special("[ARGS]"));
        tok.encode(c.arguments.empty() ? std::string_view("{}") : std::string_view(c.arguments), ids);
    }
    ids.push_back(tok.eos);
}

void chat_assistant_open(const Tekken& tok, const ChatMessage& m, std::vector<int>& ids) {
    if (!m.reasoning.empty()) {
        ids.push_back(tok.special("[THINK]"));
        tok.encode(m.reasoning, ids);
        if (m.content.empty()) return;
        ids.push_back(tok.special("[/THINK]"));
    }
    tok.encode(m.content, ids);
}

void chat_tool_result(const Tekken& tok, std::string_view content, std::vector<int>& ids) {
    ids.push_back(tok.special("[TOOL_RESULTS]"));
    tok.encode(content, ids);
    ids.push_back(tok.special("[/TOOL_RESULTS]"));
}

std::vector<int> build_prompt(const Tekken& tok, const std::vector<ChatMessage>& messages, const std::string& effort,
                              const std::string& tools_json) {
    std::string err = chat_error(messages, effort);
    if (!err.empty()) die("chat: %s", err.c_str());
    std::vector<int> ids;
    size_t first = 0;
    if (!messages.empty() && messages[0].role == "system") {
        chat_begin(tok, &messages[0].content, effort, tools_json, ids);
        first = 1;
    } else chat_begin(tok, nullptr, effort, tools_json, ids);
    for (size_t i = first; i < messages.size(); i++) {
        const ChatMessage& m = messages[i];
        if (chat_implied_turn(messages, i)) ids.push_back(tok.eos);
        if (m.role == "user") chat_user(tok, m.content, ids);
        else if (m.role == "assistant") chat_assistant(tok, m, ids);
        else chat_tool_result(tok, m.content, ids);
    }
    return ids;
}

// The same rendering as chat_begin + the turn helpers, in the same order, measured between the parts (t_tok checks
// that the ids equal build_prompt's and build_prompt_mm's).
std::vector<int> build_prompt_counted(const Tekken& tok, const std::vector<ChatMessage>& messages, const std::string& effort,
                                      int img_id, int img_break_id, int img_end_id, const std::vector<ImageLayout>& layouts,
                                      std::vector<PromptEmbedRef>& refs, PromptCounts& c, const std::string& tools_json) {
    std::string err = chat_error(messages, effort);
    if (!err.empty()) die("chat: %s", err.c_str());
    refs.clear();
    c = PromptCounts();
    std::vector<int> ids;
    const std::string settings = model_settings_json(effort);
    const bool sys = !messages.empty() && messages[0].role == "system";
    ids.push_back(tok.bos);
    if (sys) {
        const size_t a = ids.size();
        ids.push_back(tok.special("[SYSTEM_PROMPT]"));
        tok.encode(messages[0].content, ids);
        ids.push_back(tok.special("[/SYSTEM_PROMPT]"));
        c.system = (int)(ids.size() - a);
    }
    if (has_tools(tools_json)) {
        const size_t a = ids.size();
        ids.push_back(tok.special("[AVAILABLE_TOOLS]"));
        tok.encode(tools_json, ids);
        ids.push_back(tok.special("[/AVAILABLE_TOOLS]"));
        c.tools = (int)(ids.size() - a);
    }
    {
        const size_t a = ids.size();
        ids.push_back(tok.special("[MODEL_SETTINGS]"));
        tok.encode(settings, ids);
        ids.push_back(tok.special("[/MODEL_SETTINGS]"));
        c.header = 1 + (int)(ids.size() - a);
    }
    int img_cursor = 0;
    for (size_t i = sys ? 1 : 0; i < messages.size(); i++) {
        const ChatMessage& m = messages[i];
        PromptCounts::Msg e;
        e.index = messages[i].index >= 0 ? messages[i].index : (int)i;
        e.role = m.role;
        const size_t a = ids.size();
        if (chat_implied_turn(messages, i)) ids.push_back(tok.eos);
        if (m.role == "user") {
            const int c0 = img_cursor;
            chat_user_mm(tok, m, img_id, img_break_id, img_end_id, layouts, img_cursor, ids, refs);
            for (int k = c0; k < img_cursor; k++) e.image_tokens += layouts[(size_t)k].merged_h * (layouts[(size_t)k].merged_w + 1);
        } else if (m.role == "assistant") {
            chat_assistant(tok, m, ids);
            if (!m.reasoning.empty()) e.reasoning_tokens = 2 + (int)tok.encode(m.reasoning).size();
        } else {
            chat_tool_result(tok, m.content, ids);
        }
        e.tokens = (int)(ids.size() - a);
        c.messages.push_back(std::move(e));
    }
    return ids;
}

// ====================================================================================================== output parser
OutputParser::OutputParser(const Tekken& t)
    : tok(&t),
      id_think(t.find_special("[THINK]")), id_end_think(t.find_special("[/THINK]")),
      id_tool_calls(t.find_special("[TOOL_CALLS]")), id_args(t.find_special("[ARGS]")),
      dec(t, false) {}

void OutputParser::reset() {
    state = CONTENT;
    done = saw_think = false;
    reasoning.clear();
    content.clear();
    tool_calls.clear();
    dec.buf.clear();
}

std::string& OutputParser::target() {
    switch (state) {
        case REASONING: return reasoning;
        case TOOL_NAME: return tool_calls.back().name;
        case TOOL_ARGS: return tool_calls.back().arguments;
        default: return content;
    }
}

void OutputParser::append(const std::string& text, std::vector<Delta>* deltas) {
    if (text.empty()) return;
    target() += text;
    if (!deltas) return;
    int ti = (state == TOOL_NAME || state == TOOL_ARGS) ? (int)tool_calls.size() - 1 : -1;
    if (!deltas->empty() && deltas->back().channel == state && deltas->back().tool_index == ti) deltas->back().text += text;
    else deltas->push_back(Delta{state, ti, text});
}

void OutputParser::emit(std::string_view bytes, std::vector<Delta>* deltas) { append(dec.feed_bytes(bytes), deltas); }

// a channel ends: a UTF-8 sequence that is still incomplete can never be completed
void OutputParser::flush(std::vector<Delta>* deltas) { append(dec.finish(), deltas); }

void OutputParser::finish(std::vector<Delta>* deltas) { flush(deltas); }

bool OutputParser::feed(int id, std::vector<Delta>* deltas) {
    if (done) return false;
    if (id < 0 || id >= tok->vocab_size) die("OutputParser: token id %d out of range (vocab_size %d)", id, tok->vocab_size);
    if (id == tok->eos) {
        flush(deltas);
        done = true;
        return false;
    }
    if (id < tok->n_special) {
        if (id == id_think) {
            if (state == CONTENT) { flush(deltas); state = REASONING; saw_think = true; }     // duplicate inside reasoning: ignored
        } else if (id == id_end_think) {
            if (state == REASONING) { flush(deltas); state = CONTENT; }                       // stray end: ignored
        } else if (id == id_tool_calls) {
            flush(deltas);                          // ends reasoning / content / the previous call
            tool_calls.emplace_back();
            state = TOOL_NAME;
        } else if (id == id_args) {
            if (state == TOOL_NAME) { flush(deltas); state = TOOL_ARGS; }
        }
        // every other special token is dropped from the visible text
        return true;
    }
    std::string_view bytes = tok->bpe_bytes(id);
    if (state == TOOL_NAME) {
        size_t k = bytes.find('{');                 // fallback "name{json}": the brace opens the arguments
        if (k != std::string_view::npos) {
            emit(bytes.substr(0, k), deltas);
            flush(deltas);
            state = TOOL_ARGS;
            emit(bytes.substr(k), deltas);
            return true;
        }
    }
    emit(bytes, deltas);
    return true;
}

// Python str.isspace(): White_Space plus the separators U+001C..U+001F
static bool py_space(u32 cp) { return uni::is_white_space(cp) || (cp >= 0x1C && cp <= 0x1F); }

static std::string strip_ws(const std::string& s, bool left, bool right) {
    const u8* p = (const u8*)s.data();
    size_t n = s.size(), i = 0, first = n, last = 0;      // [first, last) = span from the first to the last non-space
    while (i < n) {
        u32 cp; int len;
        bool space = utf8_next(p + i, n - i, &cp, &len) == Utf8::OK && py_space(cp);
        if (!space) { if (first == n) first = i; last = i + (size_t)len; }
        i += (size_t)len;
    }
    if (first == n) return std::string();
    size_t a = left ? first : 0, b = right ? last : n;
    return s.substr(a, b - a);
}

// Scanner for ONE JSON value with the grammar of Python's json.JSONDecoder().raw_decode (which the reference parser
// uses, spec section 6): strict strings (no raw control characters, only the JSON escapes), numbers
// -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?, the literals null/true/false/NaN/Infinity/-Infinity, no trailing
// commas. Every function returns the index just after the value that starts at i, or NPOS if there is none.
namespace {
struct JsonScan {
    const std::string& s;
    static constexpr size_t NPOS = std::string::npos;
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    static bool hex(char c) { return digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
    size_t skip(size_t i) const {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
        return i;
    }
    bool lit(size_t i, const char* w) const { return s.compare(i, strlen(w), w) == 0; }
    size_t string(size_t i) const {                 // s[i] == '"'
        const size_t n = s.size();
        for (i++; i < n; i++) {
            u8 c = (u8)s[i];
            if (c == '"') return i + 1;
            if (c < 0x20) return NPOS;
            if (c != '\\') continue;
            if (++i >= n) return NPOS;
            char e = s[i];
            if (e == 'u') {
                if (i + 4 >= n || !hex(s[i + 1]) || !hex(s[i + 2]) || !hex(s[i + 3]) || !hex(s[i + 4])) return NPOS;
                i += 4;
            } else if (!(e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't')) return NPOS;
        }
        return NPOS;
    }
    size_t number(size_t i) const {
        const size_t n = s.size();
        if (i < n && s[i] == '-') i++;
        if (i >= n || !digit(s[i])) return NPOS;
        if (s[i] == '0') i++;
        else while (i < n && digit(s[i])) i++;
        if (i + 1 < n && s[i] == '.' && digit(s[i + 1])) { i += 2; while (i < n && digit(s[i])) i++; }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            size_t k = i + 1;
            if (k < n && (s[k] == '+' || s[k] == '-')) k++;
            if (k < n && digit(s[k])) { while (k < n && digit(s[k])) k++; i = k; }
        }
        return i;
    }
    size_t value(size_t i, int depth) const {
        const size_t n = s.size();
        if (i >= n || depth > 200) return NPOS;
        char c = s[i];
        if (c == '"') return string(i);
        if (c == '{') {
            i = skip(i + 1);
            if (i < n && s[i] == '}') return i + 1;
            for (;;) {
                if (i >= n || s[i] != '"') return NPOS;
                if ((i = string(i)) == NPOS) return NPOS;
                i = skip(i);
                if (i >= n || s[i] != ':') return NPOS;
                if ((i = value(skip(i + 1), depth + 1)) == NPOS) return NPOS;
                i = skip(i);
                if (i >= n) return NPOS;
                if (s[i] == '}') return i + 1;
                if (s[i] != ',') return NPOS;
                i = skip(i + 1);
            }
        }
        if (c == '[') {
            i = skip(i + 1);
            if (i < n && s[i] == ']') return i + 1;
            for (;;) {
                if ((i = value(i, depth + 1)) == NPOS) return NPOS;
                i = skip(i);
                if (i >= n) return NPOS;
                if (s[i] == ']') return i + 1;
                if (s[i] != ',') return NPOS;
                i = skip(i + 1);
            }
        }
        if (lit(i, "null") || lit(i, "true")) return i + 4;
        if (lit(i, "false")) return i + 5;
        size_t e = number(i);
        if (e != NPOS) return e;
        if (lit(i, "NaN")) return i + 3;
        if (lit(i, "Infinity")) return i + 8;
        if (lit(i, "-Infinity")) return i + 9;
        return NPOS;
    }
};
} // namespace

// Tool call arguments as the reference extracts them (_extract_args_json): strip; nothing -> {}; if the text starts
// with a complete JSON value, that value alone (trailing output dropped); otherwise the stripped text as generated.
static std::string first_json_value(const std::string& raw) {
    const std::string s = strip_ws(raw, true, true);
    if (s.empty()) return "{}";
    size_t e = JsonScan{s}.value(0, 0);
    return e == std::string::npos ? s : s.substr(0, e);
}

OutputParser::Result OutputParser::result() const {
    Result r;
    r.reasoning = strip_ws(reasoning, false, true);
    r.content = tool_calls.empty() ? content : strip_ws(content, true, true);
    for (const ToolCall& c : tool_calls) r.tool_calls.push_back(ToolCall{strip_ws(c.name, true, true), first_json_value(c.arguments)});
    r.has_reasoning = saw_think;
    r.finished = done;
    return r;
}

// ====================================================================================================== tools (A6)
std::string strip_space(const std::string& s) { return strip_ws(s, true, true); }

bool all_space(std::string_view s) {
    const u8* p = (const u8*)s.data();
    size_t n = s.size(), i = 0;
    while (i < n) {
        u32 cp; int len;
        if (utf8_next(p + i, n - i, &cp, &len) != Utf8::OK || !py_space(cp)) return false;
        i += (size_t)len;
    }
    return true;
}

static bool tool_name_ok(const std::string& n) {
    if (n.empty() || n.size() > 64) return false;
    for (char c : n)
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-')) return false;
    return true;
}

std::string tools_error(const Json& t) {
    if (!t.is_array()) return "'tools' must be an array";
    if (t.size() > 128) return "'tools' has more than 128 entries";
    for (size_t i = 0; i < t.size(); i++) {
        const Json& e = t.at(i);
        const std::string p = strf("tools[%zu]", i);
        if (!e.is_object()) return p + " must be an object";
        const Json* ty = e.find("type");
        if (!ty || !ty->is_string() || ty->as_string() != "function") return p + ".type must be \"function\"";
        const Json* f = e.find("function");
        if (!f || !f->is_object()) return p + ".function must be an object";
        const Json* n = f->find("name");
        if (!n || !n->is_string() || !tool_name_ok(n->as_string())) return p + ".function.name must match ^[A-Za-z0-9_-]{1,64}$";
        if (const Json* d = f->find("description"); d && !d->is_null() && !d->is_string()) return p + ".function.description must be a string";
        if (const Json* q = f->find("parameters"); q && !q->is_null() && !q->is_object()) return p + ".function.parameters must be an object";
    }
    return std::string();
}

// repr() of a Python float (shortest round-trip digits; fixed notation for 1e-4 <= |x| < 1e16, else d.ddde+XX)
static void py_float(std::string& o, double d) {
    if (!std::isfinite(d)) { o += std::isnan(d) ? "NaN" : (d > 0 ? "Infinity" : "-Infinity"); return; }
    char buf[64];
    for (int prec = 1; prec <= 17; prec++) {
        snprintf(buf, sizeof buf, "%.*e", prec - 1, d);
        if (strtod(buf, nullptr) == d) break;
    }
    std::string m(buf);
    bool neg = !m.empty() && m[0] == '-';
    if (neg) m.erase(0, 1);
    size_t e = m.find('e');
    int ex = atoi(m.c_str() + e + 1);
    std::string dig;
    for (size_t i = 0; i < e; i++) if (m[i] != '.') dig += m[i];
    while (dig.size() > 1 && dig.back() == '0') dig.pop_back();
    if (neg) o += '-';
    if (ex >= -4 && ex < 16) {
        if (ex >= 0) {
            std::string ip = dig.substr(0, std::min(dig.size(), (size_t)ex + 1));
            while ((int)ip.size() < ex + 1) ip += '0';
            std::string fp = dig.size() > (size_t)ex + 1 ? dig.substr((size_t)ex + 1) : std::string("0");
            o += ip + "." + fp;
        } else {
            o += "0." + std::string((size_t)(-ex - 1), '0') + dig;
        }
    } else {
        o += dig.substr(0, 1);
        if (dig.size() > 1) o += "." + dig.substr(1);
        o += strf("e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
    }
}

static void py_str(std::string& o, const std::string& s) {     // json.dumps(ensure_ascii=False)
    o += '"';
    for (char ch : s) {
        const u8 c = (u8)ch;
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            default:
                if (c < 0x20) o += strf("\\u%04x", c);
                else o += ch;
        }
    }
    o += '"';
}

static void py_dump(std::string& o, const Json& v) {
    switch (v.type()) {
        case Json::NUL: o += "null"; break;
        case Json::BOOL: o += v.as_bool() ? "true" : "false"; break;
        case Json::NUM:
            if (v.is_int()) o += strf("%lld", (long long)v.as_i64());
            else py_float(o, v.as_double());
            break;
        case Json::STR: py_str(o, v.as_string()); break;
        case Json::ARR:
            o += '[';
            for (size_t i = 0; i < v.size(); i++) { if (i) o += ", "; py_dump(o, v.at(i)); }
            o += ']';
            break;
        case Json::OBJ:
            o += '{';
            for (size_t i = 0; i < v.size(); i++) {
                if (i) o += ", ";
                py_str(o, v.key(i));
                o += ": ";
                py_dump(o, v.at(i));
            }
            o += '}';
            break;
    }
}

std::string tools_json_canonical(const Json& tools) {
    if (!tools.is_array() || tools.size() == 0) return std::string();
    std::string o;
    py_dump(o, tools);
    return o;
}

} // namespace nc
