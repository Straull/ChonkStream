// pids.cpp — prints the token ids of a chat prompt (system + user, reasoning effort) as a comma-separated list.
// Usage: pids <tekken.json> <system> <user> <effort> [out.txt]      (the same thing as `nc tokens`; kept as a tiny tool)
#include "tok/chat.h"
using namespace nc;
int main(int argc, char** argv) {
    if (argc < 5) die("usage: pids tekken.json SYSTEM USER EFFORT [out.txt]");
    Tekken tok = Tekken::load(argv[1]);
    std::vector<ChatMessage> msgs;
    if (argv[2][0]) msgs.push_back({"system", argv[2], "", {}});
    msgs.push_back({"user", argv[3], "", {}});
    std::vector<int> ids = build_prompt(tok, msgs, argv[4]);
    std::string s;
    for (size_t i = 0; i < ids.size(); i++) s += strf(i ? ",%d" : "%d", ids[i]);
    printf("%s\n", s.c_str());
    fprintf(stderr, "%zu tokens: %s\n", ids.size(), tok.decode(ids, true).c_str());
    if (argc > 5) { FILE* f = fopen(argv[5], "wb"); if (!f) die("cannot write %s", argv[5]); fputs(s.c_str(), f); fclose(f); }
    return 0;
}
