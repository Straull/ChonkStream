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
    std::string text;       // wrapped: header lines + <untrusted_content source="..."> ... </untrusted_content>
    size_t hidden_removed = 0;
    bool truncated = false;
};
PageText page_text(const FetchResult& r, size_t max_chars = 40000);
// helpers (exposed for tests)
std::string strip_hidden_chars(std::string_view utf8, size_t* removed = nullptr);
std::string html_to_text(std::string_view html, const Url* base, std::string* title);

}  // namespace nc::net
