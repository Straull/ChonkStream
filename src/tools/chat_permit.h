// chat_permit.h - "do not ask me again": the chats whose programs of the option "Calculate with Python" run without a question.
//
// Kept in the memory of the engine only, so it ends with it. toolbox.cpp alone decides when it is given (by the answer of the user to
// a question, POST /api/tools/approvals/{id}), when it holds and when it ends; the workspace ends it with the chat. No other
// tool, no job, not the agent mode and no other computer ever asks this table.
#pragma once
#include <string>
#include <vector>

namespace nc::permit {

void give(const std::string& chat, const std::string& question, int used);      // used: programs already run for this question, this one included
bool held(const std::string& chat);
// One more program without a question; false when 5 were run for this question. left: what the page says is left after it.
bool take(const std::string& chat, const std::string& question, int left);
void count(const std::string& chat, const std::string& question);               // a program that the user was asked about
int runs(const std::string& chat);                                              // programs run without a question
// Ends it. why: a reason that the next cards tell, "" = none. true: it was held.
bool end(const std::string& chat, const std::string& why = "");
void chat_deleted(const std::string& chat);                                      // for good: a question that is still open does not give it back
std::vector<std::string> end_all(const std::string& why = "");                  // the chats that had it
std::string ended(const std::string& chat);                                     // why the chat lost it, "" = it did not, or no reason to tell

} // namespace nc::permit
