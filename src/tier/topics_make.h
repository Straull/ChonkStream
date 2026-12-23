// topics_make.h - `nc topics`: a library of routings (topics.h) from recorded ones (`nc run --route-log`)
#pragma once
#include "../load/config.h"
#include "topics.h"

namespace nc::topics {
// Every file becomes one row. A file is a sequence of int32 records [block, top_k expert ids], one per MoE block evaluation in
// block order; its first token, the warm-up token of the command that wrote it, is left out. Stops the program with a message on
// a file that is not that. Returns 0.
int make_library(const ModelConfig& c, u64 ident, const std::vector<std::string>& rlogs, const std::string& out);
} // namespace nc::topics
