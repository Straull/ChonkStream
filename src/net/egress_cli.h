// egress_cli.h - command line of the egress module (to be registered as `nc egress` by the integration).
#pragma once

namespace nc::net {

// ------------------------------------------------------------------------------------------------ command line
// nc egress fetch <url> [--allow HOST]... [--ask] [--text] [--max-chars N] [--ledger FILE]
// nc egress proxy [--allow HOST]... [--ask] [--ports 80,443] [--client NAME] [--ledger FILE]
// nc egress ledger <FILE> [--conversation ID]
int egress_command(int argc, char** argv);

}  // namespace nc::net
