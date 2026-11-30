"""Checks for Lab 5 · Lite Recap (docs/lab5_lite_plan.md).

Seven small tasks, one per block of theory (Theory S1 to S9). Every expected value is written here as a
literal (they are the plan's examples), so cases/lab5_data.json holds almost nothing and this file holds no
solution code: only the inputs, the answers and the misconception detectors ("Likely cause").

Tasks, in notebook order (all CORE, all on the minimum path): C1 parcel_line · C2 total_ink · C3 count_labels ·
C4 accuracy · C5 clean_label · C6 main · C7 ExpressParcel (with its base class Parcel).
"""
from __future__ import annotations

import contextlib
import io
import re
import sys

from ..spec import Case, Detector, Raises, Task, approx
from ..text import is_number

DATA_FILES = ("mnist_test_2k.csv.gz",)        # the finale shows one test image
FINALE = "Putting It All Together"


def _printed_instead(t) -> bool:
    """The function printed something and returned None: print instead of return."""
    return t.got is None and t.error is None and bool((t.printed or "").strip())


PRINT_NOT_RETURN = Detector(
    _printed_instead,
    "your function prints the answer but returns None. The check (and the code that calls your function) needs "
    "the value back: replace print(...) with return ...")
RETURNS_NOTHING = Detector(
    lambda t: t.got is None and t.error is None and not isinstance(t.expected, Raises) and t.expected is not None,
    "your function returned None: is the `return` line missing, or still `pass`?")


# ============================================================================= C1 · parcel_line (S1)
C1 = Task(
    "C1", "parcel_line", title="One line per parcel",
    practise="a function with type hints and an f-string with :.1f (Theory S1)",
    minimum_path=True,
    input_labels=("Code", "Weight"), expected_label="Expected text",
    cases=[
        Case(("28013", 2.345), "Parcel 28013: 2.3 kg", title="A parcel of 2.345 kg: one decimal, 2.3",
             highlight=True),
        Case(("08001", 10), "Parcel 08001: 10.0 kg", title="A whole number of kilos still shows one decimal",
             highlight=True),
        Case(("28055", 0.04), "Parcel 28055: 0.0 kg", title="A very light parcel: 0.04 kg rounds to 0.0"),
    ],
    detectors=[
        PRINT_NOT_RETURN,
        Detector(lambda t: isinstance(t.got, str) and t.args and str(t.args[1]) in t.got and t.got != t.expected
                 and not t.got.strip() == t.expected,
                 "the weight appears with all its decimals. Inside the f-string, write {weight:.1f}: one decimal."),
        Detector(lambda t: t.raised(TypeError) and "concatenate" in str(t.error),
                 "you joined text and a number with +. An f-string does it for you: f\"Parcel {code}: "
                 "{weight:.1f} kg\"."),
        Detector(lambda t: isinstance(t.got, str) and t.got.strip() == t.expected and t.got != t.expected,
                 "almost: there are extra spaces at the start or the end of your text."),
        RETURNS_NOTHING,
    ],
    returns=str,
)


# ============================================================================= C2 · total_ink (S2)
C2 = Task(
    "C2", "total_ink", title="How much ink?",
    practise="a for loop with a running total, and raise (Theory S2)",
    minimum_path=True,
    input_labels=("Pixels",), expected_label="Expected total",
    cases=[
        Case(([0, 255, 10],), 265, title="Three pixels: 0 + 255 + 10", highlight=True),
        Case(([7],), 7, title="One pixel"),
        Case(([],), Raises(ValueError), title="An empty list: there is nothing to add up, so raise ValueError",
             highlight=True),
        Case(([255] * 784,), 199920, title="A 28 x 28 image with every pixel at 255",
             show="total_ink([255] * 784)"),
    ],
    detectors=[
        Detector(lambda t: isinstance(t.expected, Raises) and t.error is None,
                 "an empty list must not give an answer: start the function with `if not pixels: raise "
                 "ValueError(\"no pixels\")`."),
        Detector(lambda t: isinstance(t.expected, Raises) and t.error is not None and not t.raised(ValueError),
                 "the empty list raised the wrong error. Check for it first and raise ValueError(\"no pixels\") "
                 "yourself, before any other line can fail."),
        Detector(lambda t: t.raised(ValueError) and not isinstance(t.expected, Raises),
                 "this list isn't empty, but your function raised ValueError: test only `if not pixels:`."),
        Detector(lambda t: t.args and t.args[0] and t.got == t.args[0][0] and t.expected != t.got,
                 "only the first pixel was counted: is `return` inside the loop? Move it one indent to the left, "
                 "so it runs after the loop."),
        Detector(lambda t: t.args and t.args[0] and t.got == t.args[0][-1] and t.expected != t.got,
                 "only the last pixel counts: `total = pixel` replaces the total. Add to it: total += pixel."),
        PRINT_NOT_RETURN, RETURNS_NOTHING,
    ],
    returns=int,
)


# ============================================================================= C3 · count_labels (S3)
def _off_by_one(t) -> bool:
    return (isinstance(t.got, dict) and isinstance(t.expected, dict) and t.got.keys() == t.expected.keys()
            and all(t.got[k] == t.expected[k] - 1 for k in t.expected) and t.expected != {})


C3 = Task(
    "C3", "count_labels", title="Count the labels",
    practise="counting with a dict, dict.get (Theory S3)",
    minimum_path=True,
    input_labels=("Labels",), expected_label="Expected counts",
    cases=[
        Case(([7, 2, 7],), {7: 2, 2: 1}, title="Two 7s and one 2", highlight=True),
        Case(([],), {}, title="No labels: an empty dict"),
        Case(([1, 1, 1, 1],), {1: 4}, title="The same label four times"),
        Case(([3, 1, 2, 1, 3, 3],), {3: 3, 1: 2, 2: 1}, title="Six labels, three different ones", highlight=True),
    ],
    detectors=[
        Detector(lambda t: isinstance(t.got, list),
                 "you returned a list. Use a dict: the label is the key, its count is the value, e.g. {7: 2, 2: 1}."),
        Detector(lambda t: t.raised(KeyError),
                 "KeyError: the first time a label appears it isn't in the dict yet. Use "
                 "counts[label] = counts.get(label, 0) + 1 (0 when the label is new)."),
        Detector(_off_by_one,
                 "every count is one too small: a new label should start at 1. With counts.get(label, 0) + 1 it does."),
        Detector(lambda t: isinstance(t.got, dict) and isinstance(t.expected, dict) and t.expected
                 and t.got.keys() == t.expected.keys() and set(t.got.values()) == {1} and t.got != t.expected,
                 "every label counts 1: `counts[label] = 1` forgets the earlier count. Add 1 to it instead."),
        PRINT_NOT_RETURN, RETURNS_NOTHING,
    ],
    returns=dict,
)


# ============================================================================= C4 · accuracy (S4)
def _correct(t) -> int | None:
    try:
        return sum(1 for p, q in zip(t.args[0], t.args[1]) if p == q)
    except (TypeError, IndexError):
        return None


C4 = Task(
    "C4", "accuracy", title="How many did the reader get right?",
    practise="zip and a generator expression (Theory S4)",
    minimum_path=True,
    input_labels=("Predictions", "Truths"), expected_label="Expected accuracy",
    cases=[
        Case(([7, 2, 1], [7, 2, 0]), 2 / 3, compare=approx(1e-9), title="Two of three right: 2 / 3",
             highlight=True),
        Case(([1, 1], [1, 1]), 1.0, compare=approx(1e-9), title="All right: 1.0", highlight=True),
        Case(([0], [1]), 0.0, compare=approx(1e-9), title="None right: 0.0"),
        Case(([1, 2, 3, 4], [1, 2, 3, 0]), 0.75, compare=approx(1e-9), title="Three of four right: 0.75"),
    ],
    detectors=[
        Detector(lambda t: is_number(t.got) and t.got == _correct(t) and t.got != t.expected,
                 "that is the NUMBER of right answers. Divide it by the number of truths: a fraction from 0 to 1."),
        Detector(lambda t: is_number(t.got) and is_number(t.expected) and abs(t.got - 100 * t.expected) < 1e-6
                 and t.expected > 0,
                 "that is a percentage. The spec asks for a fraction between 0 and 1 (0.75, not 75)."),
        Detector(lambda t: is_number(t.got) and _correct(t) is not None and t.args
                 and t.got == _correct(t) // len(t.args[1]) and t.got != t.expected,
                 "// is whole-number division (2 // 3 is 0). Use / for a fraction."),
        Detector(lambda t: isinstance(t.got, bool),
                 "you returned True or False: did you compare the two lists with ==? Count the positions where "
                 "they match, with zip, then divide."),
        PRINT_NOT_RETURN, RETURNS_NOTHING,
    ],
)


# ============================================================================= C5 · clean_label (S5–S6)
C5 = Task(
    "C5", "clean_label", title="Clean a typed label",
    practise="string methods, int() inside try/except, None for a bad value (Theory S5–S6)",
    minimum_path=True,
    input_labels=("Text",), expected_label="Expected",
    cases=[
        Case((" 7 ",), 7, title="Spaces around the digit are fine", highlight=True),
        Case(("7\n",), 7, title="So is a newline at the end (a line read from a file)"),
        Case(("0",), 0, title="0 is a digit too"),
        Case(("seven",), None, title="A word is not a digit: None, and no crash", highlight=True),
        Case(("",), None, title="An empty field: None"),
        Case(("12",), None, title="12 is a number, but not one digit: None", highlight=True),
        Case(("-1",), None, title="-1 is not a digit either: None"),
    ],
    detectors=[
        Detector(lambda t: t.raised(ValueError),
                 "int(\"seven\") raises ValueError, and the crash stops everything. Put int(...) inside try: and "
                 "return None in the except ValueError: part."),
        Detector(lambda t: isinstance(t.got, str),
                 "you returned text. Return the number itself: int(...) turns \"7\" into 7."),
        Detector(lambda t: is_number(t.got) and t.expected is None and t.got not in range(10),
                 "a label is ONE digit, 0 to 9. After int(...), return None unless 0 <= number <= 9."),
        Detector(lambda t: t.got is None and t.expected == 0,
                 "\"0\" became None. Careful with `if number:` or `if not number:`: 0 counts as False. Test the "
                 "range instead: 0 <= number <= 9."),
        Detector(lambda t: t.got is None and t.expected == 7,
                 "the digit is there, but with spaces or a newline around it. Call .strip() before you test the "
                 "text (isdigit() is False for \" 7 \")."),
    ],
)


# ============================================================================= C6 · main (S7)
FAKE_ARGV = ["check_postcode.py", "99999"]     # what sys.argv holds during the check


def _run_main(fn, argv: list[str]) -> tuple:
    """(exit code, stdout, stderr) of main(argv), with sys.argv set to FAKE_ARGV (so argv must be used)."""
    out, err = io.StringIO(), io.StringIO()
    saved = sys.argv
    sys.argv = list(FAKE_ARGV)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = fn(argv)
            except SystemExit as stop:
                code = f"SystemExit({stop.code})"
    finally:
        sys.argv = saved
    return code, out.getvalue().strip(), err.getvalue().strip()


def _main_case(argv: list[str], expected: tuple, title: str, **kwargs) -> Case:
    return Case(call=lambda fn, a=argv: _run_main(fn, a), expected=expected, title=title,
                show=f"main({argv!r})", **kwargs)


def _main_got(t) -> tuple | None:
    return t.got if isinstance(t.got, tuple) and len(t.got) == 3 else None


C6 = Task(
    "C6", "main", title="A postcode checker for the terminal",
    practise="argparse, main(argv) and exit codes, stdout and stderr (Theory S7)",
    minimum_path=True,
    expected_label="Expected (exit code, stdout, stderr)",
    cases=[
        _main_case(["28013"], (0, "OK 28013", ""), "A valid postcode: prints OK 28013 and returns 0",
                   highlight=True),
        _main_case(["2801"], (1, "", "error: '2801' is not a postcode"),
                   "Four digits: the error goes to stderr, and main returns 1", highlight=True),
        _main_case(["28O13"], (1, "", "error: '28O13' is not a postcode"),
                   "A letter O instead of a zero: not a postcode"),
        _main_case(["08001"], (0, "OK 08001", ""), "A postcode that starts with 0 is still five digits"),
    ],
    detectors=[
        Detector(lambda t: _main_got(t) is not None and "99999" in _main_got(t)[1] + _main_got(t)[2],
                 "your main() read the terminal (sys.argv, which holds 99999 during this check) instead of its argv "
                 "argument: write "
                 "parser.parse_args(argv). With argv=None it still reads the terminal."),
        Detector(lambda t: _main_got(t) is not None and str(_main_got(t)[0]).startswith("SystemExit(2)"),
                 "argparse stopped with an error: does your parser have exactly one positional argument, "
                 "parser.add_argument(\"postcode\")?"),
        Detector(lambda t: _main_got(t) is not None and str(_main_got(t)[0]).startswith("SystemExit"),
                 "main() called sys.exit(). Return the exit code instead (return 0 / return 1): the line "
                 "`raise SystemExit(main())` at the bottom of a script is what exits."),
        Detector(lambda t: _main_got(t) is not None and _main_got(t)[0] is None,
                 "main() returned None: end with return 0 when the postcode is fine and return 1 when it isn't."),
        Detector(lambda t: _main_got(t) is not None and t.expected[2] and _main_got(t)[1] == t.expected[2],
                 "the error message went to stdout. Errors go to stderr: print(..., file=sys.stderr)."),
        Detector(lambda t: _main_got(t) is not None and t.expected[2] and "'" not in (_main_got(t)[2] or "'")
                 and _main_got(t)[0] == 1,
                 "almost: the postcode in the message needs quotes. Use {args.postcode!r} in the f-string."),
        Detector(lambda t: _main_got(t) is not None and t.expected[0] == 1 and _main_got(t)[0] == 0,
                 "a bad postcode was accepted: check that it has 5 characters AND that they are all digits "
                 "(len(code) == 5 and code.isdigit())."),
    ],
)


# ============================================================================= C7 · ExpressParcel (S8–S9)
def _base(cls) -> type | None:
    """The class called Parcel among ExpressParcel's base classes."""
    return next((k for k in getattr(cls, "__mro__", ())[1:] if k.__name__ == "Parcel"), None)


def _two(cls) -> tuple:
    a, b = cls("28001", 1.0), cls("28002", 2.0)
    return a.label(), b.label()


C7 = Task(
    "C7", "ExpressParcel", kind="class", title="Parcels as objects",
    practise="a class with __init__ and self, inheritance, overriding and super() (Theory S8–S9)",
    minimum_path=True,
    cases=[
        Case(call=lambda cls: _base(cls) is not None, expected=True,
             title="ExpressParcel inherits from Parcel", show="class ExpressParcel(Parcel)"),
        Case(call=lambda cls: _base(cls)("28013", 2.0).label(), expected="Parcel 28013: 2.0 kg",
             title="A Parcel's label: its postcode and its weight with one decimal", show="Parcel(\"28013\", 2.0).label()", highlight=True),
        Case(call=lambda cls: (lambda p: (p.code, p.weight))(_base(cls)("28013", 2.0)), expected=("28013", 2.0),
             title="A Parcel keeps its code and weight on self", show="p = Parcel(\"28013\", 2.0); (p.code, p.weight)"),
        Case(call=lambda cls: cls("28001", 0.75).label(), expected="EXPRESS Parcel 28001: 0.8 kg",
             title="ExpressParcel(\"28001\", 0.75).label(): EXPRESS, then Parcel's own line",
             show="ExpressParcel(\"28001\", 0.75).label()", highlight=True),
        Case(call=_two, expected=("EXPRESS Parcel 28001: 1.0 kg", "EXPRESS Parcel 28002: 2.0 kg"),
             title="Two objects keep their own data", show="a, b = ExpressParcel(\"28001\", 1.0), "
             "ExpressParcel(\"28002\", 2.0); (a.label(), b.label())", highlight=True),
    ],
    detectors=[
        Detector(lambda t: t.got is False and "inherits" in (t.title or ""),
                 "ExpressParcel must inherit from Parcel: write the base class in brackets, "
                 "class ExpressParcel(Parcel):."),
        Detector(lambda t: t.raised(TypeError) and "'NoneType' object is not callable" in str(t.error),
                 "ExpressParcel must inherit from Parcel: write the base class in brackets, "
                 "class ExpressParcel(Parcel):."),
        Detector(lambda t: t.raised(TypeError) and re.search(r"takes \d+ positional arguments? but \d+", str(t.error)),
                 "a method is missing `self`: Python passes the object as the first argument, so write "
                 "def __init__(self, code, weight): and def label(self):."),
        Detector(lambda t: t.raised(AttributeError) and ("'code'" in str(t.error) or "'weight'" in str(t.error)),
                 "the object has no code or weight: __init__ must keep them on self (self.code = code, "
                 "self.weight = weight). If ExpressParcel has its own __init__, delete it: it inherits Parcel's."),
        Detector(lambda t: t.raised(NameError) and ("'code'" in str(t.error) or "'weight'" in str(t.error)),
                 "inside label(), the object's data is self.code and self.weight: a bare name only exists in the "
                 "method that created it."),
        Detector(lambda t: isinstance(t.got, str) and t.got.startswith("EXPRESS EXPRESS"),
                 "EXPRESS appears twice: only ExpressParcel.label adds it; Parcel.label returns the plain line."),
        Detector(lambda t: isinstance(t.got, str) and isinstance(t.expected, str) and t.expected.startswith("EXPRESS")
                 and not t.got.startswith("EXPRESS"),
                 "ExpressParcel still uses Parcel's label: override it, def label(self): in ExpressParcel, and "
                 "return \"EXPRESS \" + super().label()."),
        Detector(lambda t: isinstance(t.got, tuple) and len(t.got) == 2 and t.got[0] == t.got[1],
                 "both objects show the same data: keep code and weight on self inside __init__, not in the class "
                 "body (a class attribute is shared by every object)."),
        Detector(lambda t: t.raised(TypeError) and "super" in str(t.error),
                 "super needs brackets: super().label()."),
    ],
)


TASKS = [C1, C2, C3, C4, C5, C6, C7]
