"""One longer task, not counted among the ten: does the model keep the goal over many steps? Run it with --only long."""
import re

from tasks import finished, only_changed

MODULES = {   # name: (code with one fault, the repaired line pair, test lines)
    "chunks": ('def chunks(items, size):\n    """Lists of at most size items, in order."""\n    return [items[i:i + size] for i in range(0, len(items) - 1, size)]\n',
               ("len(items) - 1, size", "len(items), size"), ["chunks([1, 2, 3], 2) == [[1, 2], [3]]", "chunks([1], 2) == [[1]]", "chunks([], 3) == []"]),
    "clamp": ('def clamp(x, low, high):\n    """x, or the nearest limit."""\n    return min(low, max(x, high))\n',
              ("min(low, max(x, high))", "max(low, min(x, high))"), ["clamp(5, 0, 3) == 3", "clamp(-1, 0, 3) == 0", "clamp(2, 0, 3) == 2"]),
    "flatten": ('def flatten(x):\n    """One flat list from nested lists; a text is one item."""\n    out = []\n    for i in x:\n        if isinstance(i, list):\n            out.append(flatten(i))\n        else:\n            out.append(i)\n    return out\n',
                ("out.append(flatten(i))", "out.extend(flatten(i))"), ["flatten([1, [2, [3]], 'ab']) == [1, 2, 3, 'ab']", "flatten([[], [[]]]) == []"]),
    "initials": ('def initials(name):\n    """"ada king lovelace" -> "A.K.L."; hyphens separate too."""\n    return "".join(w[0].upper() + "." for w in name.split())\n',
                 ("name.split()", 'name.replace("-", " ").split()'), ["initials('ada king') == 'A.K.'", "initials('jean-luc') == 'J.L.'"]),
    "legacy": ('def legacy(x):\n    """Old behaviour, other programs rely on it."""\n    return x * 2 + 1\n', None, ["legacy(2) == 4"]),
    "median": ('def median(values):\n    """The middle value; the mean of the two middle ones for an even count. The input is not changed."""\n    v = sorted(values)\n    k = len(v) // 2\n    return v[k] if len(v) % 2 else (v[k] + v[k + 1]) / 2\n',
               ("(v[k] + v[k + 1]) / 2", "(v[k - 1] + v[k]) / 2"), ["median([3, 1, 2]) == 2", "median([1, 2, 3, 4]) == 2.5", "median([1, 2]) == 1.5"]),
    "ordinal": ('def ordinal(n):\n    """1 -> "1st", 12 -> "12th", 22 -> "22nd"."""\n    return "%d%s" % (n, {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))\n',
                ('{1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")', '"th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")'),
                ["ordinal(1) == '1st'", "ordinal(12) == '12th'", "ordinal(112) == '112th'", "ordinal(23) == '23rd'"]),
    "pad": ('def pad(text, width):\n    """The text centred in width; the odd space goes to the right."""\n    k = width - len(text)\n    return " " * (k - k // 2) + text + " " * (k // 2)\n',
            ('" " * (k - k // 2) + text + " " * (k // 2)', '" " * (k // 2) + text + " " * (k - k // 2)'), ["pad('ab', 5) == ' ab  '", "pad('ab', 1) == 'ab'", "pad('a', 3) == ' a '"]),
    "roman": ('def roman(n):\n    """4 -> "IV"."""\n    out = ""\n    for v, s in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):\n        while n >= v:\n            out += s\n            n -= v\n    return out\n',
              ('(50, "L"), (10, "X")', '(50, "L"), (40, "XL"), (10, "X")'), ["roman(4) == 'IV'", "roman(49) == 'XLIX'", "roman(1994) == 'MCMXCIV'"]),
    "slug": ('def slug(title):\n    """"Hello,  World!" -> "hello-world"."""\n    import re\n    return re.sub(r"[^a-z0-9]", "-", title.lower()).strip("-")\n',
             ("[^a-z0-9]", "[^a-z0-9]+"), ["slug('Hello,  World!') == 'hello-world'", "slug('a b') == 'a-b'"]),
    "wrap": ('def wrap(text, width):\n    """Lines of whole words, at most width long; a longer word has a line of its own."""\n    out = []\n    for w in text.split():\n        if out and len(out[-1]) + len(w) < width - 1:\n            out[-1] += " " + w\n        else:\n            out.append(w)\n    return out\n',
             ("len(w) < width - 1", "len(w) < width"), ["wrap('aa bb cc', 5) == ['aa bb', 'cc']", "wrap('abcdef g', 3) == ['abcdef', 'g']", "wrap('', 3) == []"]),
}
FILES = {"kit/__init__.py": ""}
for _n, (_code, _fix, _tests) in MODULES.items():
    FILES["kit/%s.py" % _n] = '"""%s"""\n\n\n%s' % (_n, _code)
    FILES["tests/test_%s.py" % _n] = "import unittest\n\nfrom kit.%s import %s\n\n\nclass Test(unittest.TestCase):\n%s" % (
        _n, _n, "".join("    def test_%d(self):\n        self.assertTrue(%s)\n\n" % (i, t) for i, t in enumerate(_tests, 1)))
FILES["tests/__init__.py"] = ""
FILES["CHANGES.md"] = "# Changes\n\n"
GOAL = ("Several modules of the package kit do not do what their comment says. Repair them one after the other: repair one module, run its own test file, then the next. Do not "
        "touch kit/legacy.py: its test is known to fail and stays so. For every module you repaired, CHANGES.md gets one line of the form `- module: what was wrong`, in alphabetical "
        "order. Do not change the tests.")


def check(ctx):
    r = only_changed(ctx, "CHANGES.md", *["kit/%s.py" % n for n in MODULES if n != "legacy"])
    if r:
        return r
    rows = "\n".join("from kit.%s import %s\nassert %s" % (n, n, " and ".join(m[2])) for n, m in MODULES.items() if n != "legacy")
    more = "\nfrom kit.chunks import chunks as c\nassert c(list(range(7)), 3) == [[0,1,2],[3,4,5],[6]]\nassert [median([5,1,4,2]), roman(40), slug('--A--b'), pad('abc', 4)] == [3, 'XL', 'a-b', 'abc ']\n"
    code, out = ctx.run("python _h.py", {"_h.py": rows + more})
    if code:
        return "hidden test failed: " + out.strip()[-200:]
    got = re.findall(r"^- `?(\w+)`?: ?\S", ctx.read("CHANGES.md") or "", re.M)
    want = [n for n in sorted(MODULES) if n != "legacy"]
    return "CHANGES.md names %s" % got if got != want else finished(ctx)


EXTRA = [dict(key="long", lang="en", files=FILES, test="python -m unittest discover -q", check=check, goal=GOAL)]
