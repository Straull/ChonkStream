// egress_text.h - fetched pages to plain text, marked as untrusted content (see egress.h for the network rules).
#pragma once
#include <string>
#include <string_view>

#include "egress.h"

namespace nc::net {

// ------------------------------------------------------------------------------------------------ text
bool content_type_is_text(std::string_view content_type);   // the allow-list of what is turned into text
struct PageText {
    bool ok = false;
    std::string why;        // when !ok
    std::string title;
    std::string inner;      // "URL:" and "Title:" lines, then the page text; NOT wrapped (the tool runtime wraps it)
    std::string text;       // the same, wrapped by wrap_untrusted()
    size_t hidden_removed = 0;
    bool truncated = false;
};
PageText page_text(const FetchResult& r, size_t max_chars = 40000);
// helpers (exposed for tests)
// Text from outside, ready for the model: one line that says it is data, then the text between two markers that carry
// the same random id. Anything in the text that looks like one of the markers is defaced, so the text cannot close the
// block; the id also makes a forged marker recognisable. source is cleaned (one line, no quotes or brackets, 300
// characters at most). id: hexadecimal, to get the same bytes again for a text that is given many times (the description of a
// tool); by default a new random one.
std::string wrap_untrusted(std::string_view source, std::string_view text, std::string_view id = {});
// The text between the markers of wrap_untrusted() (the whole text when there are none).
std::string unwrap_untrusted(std::string_view wrapped);
// "<untrusted_content" and "</untrusted_content" in any case and spacing, with invisible characters, full-width or
// look-alike letters, become "[defaced]untrusted_content". count receives how many were found.
std::string deface_markers(std::string_view text, size_t* count = nullptr);
std::string clean_source(std::string_view source);
std::string strip_hidden_chars(std::string_view utf8, size_t* removed = nullptr);
// Text that a person reads before saying yes holds characters that change the order of what is shown, or that take no room and
// show nothing. The joiners and selectors that emoji and some scripts need do not count.
// order_only: just the controls that turn the direction of the text (U+202A to U+202E, U+2066 to U+2069).
bool misleading_chars(std::string_view utf8, bool order_only = false);
std::string html_to_text(std::string_view html, const Url* base, std::string* title);

}  // namespace nc::net
