// calc.h - the calculator tool: an own recursive-descent parser over doubles.
//
// Grammar: expr = term {(+|-) term}; term = unary {(*|/|%) unary}; unary = (+|-) unary | power;
// power = atom [^ unary] (right-associative, so 2^3^2 = 512 and -2^2 = -4); atom = number | constant | name(expr) |
// (expr). Numbers: 12, 1.5, .5, 1e-3. Constants: pi, e. Functions: sqrt, ln, log10, sin, cos, tan (radians), and
// also abs, exp, floor, ceil, round, asin, acos, atan. % is fmod. Implicit multiplication is not accepted.
// At most 4096 characters and 200 nesting levels.
#pragma once
#include <string>
#include <string_view>

namespace nc::tools {

// Evaluates the expression. Returns false with a message in err on a syntax error or a non-finite result.
bool calc_eval(std::string_view expr, double& value, std::string& err);
// The value as the tool prints it: an integer without fraction when exact (|v| < 1e15), else %.15g.
std::string calc_format(double v);

} // namespace nc::tools
