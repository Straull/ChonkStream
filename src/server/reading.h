// reading.h - the reading companion: a book, its chapters, and how far its reader is (docs/next/context.md).
//
// The text after the reader's position is never given to the page, so it can be in no prompt, no summary and no search: the
// server answers 403 for it. The page puts the slices up to the position in the messages of a conversation; when the position
// moves forward, only the new slice is added, so the engine keeps everything it has read.
//
//   GET    /api/books                 {"data":[<book without chapters>]}, the last read first
//   POST   /api/books                 {"title","text"} -> 201, the book. At most 16 MB of UTF-8 text
//   GET    /api/books/{id}[?titles=1] the book with its chapters. The titles after the position are null, unless titles=1
//   PUT    /api/books/{id}            {"finished":k} the first k chapters are read | {"after_text":"the last words read"} |
//                                     {"position":byte} ; {"title"}. Going back: 409 would_go_back without "restart":true
//   GET    /api/books/{id}/text?from=&to=    that part of the text; 403 after_position when `to` lies after the position
//   DELETE /api/books/{id}
//
// Files: <workspace>\books\<id>.json and <id>.txt. The full-text search of the workspace does not look into them, and the
// model's tools cannot read the data folder.
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace nc::reading {

struct Chapter { std::string title; size_t start = 0; };
// The chapters of a text (exposed for the tests), the first one starting at 0. By Markdown headings, else lines such as
// "Chapter 3" / "CHAPITRE III" / "Prologue", else lines that hold only a number; a table of contents is left out.
// found = false: nothing was recognised, and the text is cut into parts of about 16 KB at paragraph ends.
std::vector<Chapter> find_chapters(std::string_view text, bool& found);
// The end of the last place where the words of `quote` occur after `from`, else before it (white space, case and quotation
// marks may differ). npos: not there. several: the words occur more than once.
size_t find_quote(std::string_view text, std::string_view quote, size_t from, bool& several);

// For privacy.h: the title ("" = no such book) and size of a book, and deleting it ("" or why not).
std::string book_title(const std::string& id, unsigned long long& bytes);
std::string book_delete(const std::string& id);

} // namespace nc::reading
