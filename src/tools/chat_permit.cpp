// chat_permit.cpp - see chat_permit.h.
#include "chat_permit.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <set>

#include "program_input.h"

namespace nc::permit {

namespace {
struct Chat { bool on = false; std::string ended, question; int used = 0, runs = 0; };
std::mutex g_mu;
std::map<std::string, Chat>& chats() { static std::map<std::string, Chat> m; return m; }
std::set<std::string>& deleted() { static std::set<std::string> s; return s; }
Chat* find(const std::string& chat) { auto it = chats().find(chat); return it != chats().end() && it->second.on ? &it->second : nullptr; }
void at_question(Chat& c, const std::string& q) { if (c.question != q) { c.question = q; c.used = 0; } }
}

void give(const std::string& chat, const std::string& question, int used) {
    if (chat.empty() || question.empty()) return;
    std::lock_guard<std::mutex> g(g_mu);
    if (deleted().count(chat)) return;                       // a question of it was still open
    if (chats().size() >= 1000) chats().clear();             // never in practice; every chat then asks again
    Chat c;
    c.on = true;
    c.question = question;
    c.used = used;
    chats()[chat] = c;
}
bool held(const std::string& chat) { std::lock_guard<std::mutex> g(g_mu); return find(chat) != nullptr; }
bool take(const std::string& chat, const std::string& question, int left) {
    std::lock_guard<std::mutex> g(g_mu);
    Chat* c = find(chat);
    if (!c) return false;
    at_question(*c, question);
    if (c->used >= tools::kProgramRuns) return false;
    c->used = std::max(c->used + 1, tools::kProgramRuns - left);
    c->runs++;
    return true;
}
void count(const std::string& chat, const std::string& question) {
    std::lock_guard<std::mutex> g(g_mu);
    if (Chat* c = find(chat)) { at_question(*c, question); c->used++; }
}
int runs(const std::string& chat) { std::lock_guard<std::mutex> g(g_mu); const Chat* c = find(chat); return c ? c->runs : 0; }
bool end(const std::string& chat, const std::string& why) {
    std::lock_guard<std::mutex> g(g_mu);
    const bool was = find(chat) != nullptr;
    if (why.empty()) chats().erase(chat);
    else if (was) { Chat c; c.ended = why; chats()[chat] = c; }
    return was;
}
void chat_deleted(const std::string& chat) {
    std::lock_guard<std::mutex> g(g_mu);
    chats().erase(chat);
    deleted().insert(chat);
}
std::vector<std::string> end_all(const std::string& why) {
    std::vector<std::string> v;
    std::lock_guard<std::mutex> g(g_mu);
    for (auto it = chats().begin(); it != chats().end();) {
        const bool was = it->second.on;
        if (was) v.push_back(it->first);
        if (was && !why.empty()) { Chat c; c.ended = why; it->second = c; ++it; }
        else if (was) it = chats().erase(it);
        else ++it;
    }
    return v;
}
std::string ended(const std::string& chat) {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = chats().find(chat);
    return it == chats().end() ? "" : it->second.ended;
}

} // namespace nc::permit
