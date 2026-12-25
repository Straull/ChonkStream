// program_input.h - what the chat page gives to a program of the option "Calculate with Python": the texts of the chat as files,
// the count of runs, the limit of the output. The member "program" of POST /api/tools/call (docs/API.md).
//
// The files lie in the folder of the run, where the program can read them and not change them, and are deleted with it. Only
// question.txt and file1.txt to file50.txt exist: no name of the user or of the model reaches the disk.
#pragma once
#include <string>
#include <vector>

#include "tjson.h"

namespace nc::tools {

constexpr int kProgramRuns = 5;                             // programs for one question
constexpr size_t kProgramFiles = 50, kProgramBytes = 4u << 20;

struct ProgramInput {
    struct File { std::string name, label, text; };         // label: the name of the attachment, for the card only
    std::vector<File> files;
    std::string question;                                   // id of the message that is being answered; "" = not told
    int left = 0;                                           // runs left after this one
    size_t max_chars = 4000;                                // of the output, for the model
    size_t bytes() const { size_t n = 0; for (auto& f : files) n += f.text.size(); return n; }
};

bool program_input_parse(const tj::Value& v, ProgramInput& out, std::string& err);
std::string program_input_note(const ProgramInput& in);     // for the question card; "" without files
// Writes the files into a folder that exists. false: err says which one; the caller deletes the folder.
bool program_input_write(const ProgramInput& in, const std::wstring& folder, std::string& err);
std::string program_runs_left(int left);                    // the line for the model after the output
std::string program_output_cut(const std::string& text, size_t max_chars);   // the first two thirds and the last third

// The name of a run folder says which process made it, so that the next start can tell a leftover of a crash from a run of another
// engine: leftovers_remove deletes the folders in `runs` whose process is gone.
std::wstring program_run_id(const std::string& call_id);
void program_leftovers_remove(const std::wstring& runs);
void delete_run_folder(const std::wstring& dir);            // never follows a link

} // namespace nc::tools
