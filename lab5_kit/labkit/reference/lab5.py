"""Reference code for Lab 5 · Lite Recap.

Clear, commented versions of the seven small functions and classes of the recap: one per block of theory
(Theory S1 to S9). Read them to compare with your own code, or borrow one with rescue() when you are stuck:

    clean_label = rescue("C5")

Every function is short on purpose: the recap is about the Python of the course, not about new algorithms.
"""
from __future__ import annotations

import argparse
import sys


# ============================================================================= C1 · functions and f-strings (S1)
def parcel_line(code: str, weight: float) -> str:
    """Return one line for a parcel: its postcode and its weight with one decimal.

    >>> parcel_line("28013", 2.345)
    'Parcel 28013: 2.3 kg'
    """
    return f"Parcel {code}: {weight:.1f} kg"      # :.1f = a number with 1 decimal; return, don't print


# ============================================================================= C2 · loops and errors (S2)
def total_ink(pixels: list[int]) -> int:
    """Return the sum of the pixel values, with a running-total loop; ValueError for an empty list.

    >>> total_ink([0, 255, 10])
    265
    """
    if not pixels:                                # an empty list: there is nothing to add up
        raise ValueError("no pixels")
    total = 0                                     # the running total starts at zero
    for pixel in pixels:                          # visit every pixel once
        total += pixel
    return total                                  # after the loop, not inside it


# ============================================================================= C3 · collections (S3)
def count_labels(labels: list[int]) -> dict[int, int]:
    """Return how many times each label appears: {label: count}.

    >>> count_labels([7, 2, 7])
    {7: 2, 2: 1}
    """
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1  # get(label, 0): 0 the first time we see a label
    return counts


# ============================================================================= C4 · Pythonic tools (S4)
def accuracy(predictions: list[int], truths: list[int]) -> float:
    """Return the fraction of predictions equal to the truth, between 0.0 and 1.0.

    >>> accuracy([7, 2, 1], [7, 2, 0])
    0.6666666666666666
    """
    correct = sum(1 for predicted, truth in zip(predictions, truths) if predicted == truth)
    return correct / len(truths)                  # / always gives a float in Python 3


# ============================================================================= C5 · files and text (S5–S6)
def clean_label(text: str) -> int | None:
    """Return the digit written in `text` (spaces and newlines around it are fine), or None if it isn't one.

    >>> clean_label(" 7 "), clean_label("seven"), clean_label("12")
    (7, None, None)
    """
    try:
        number = int(text.strip())                # strip() removes spaces and newlines at both ends
    except ValueError:                            # "seven", "" or "7.5" are not whole numbers
        return None
    if 0 <= number <= 9:                          # a label is one digit
        return number
    return None


# ============================================================================= C6 · the command line (S7)
def main(argv: list[str] | None = None) -> int:
    """Check one postcode from the command line: print OK and return 0, or print an error and return 1.

        python check_postcode.py 28013      ->  OK 28013          (exit code 0)
        python check_postcode.py 2801       ->  error: '2801' is not a postcode   (on stderr, exit code 1)
    """
    parser = argparse.ArgumentParser(description="Check a Garabato postcode.")
    parser.add_argument("postcode", help="five digits, e.g. 28013")
    args = parser.parse_args(argv)                # argv=None reads the terminal; a list is used as it is
    if len(args.postcode) == 5 and args.postcode.isdigit():
        print(f"OK {args.postcode}")
        return 0
    print(f"error: {args.postcode!r} is not a postcode", file=sys.stderr)   # errors go to stderr
    return 1


# ============================================================================= C7 · classes (S8–S9)
class Parcel:
    """A parcel: its postcode and its weight, each object with its own data."""

    def __init__(self, code: str, weight: float) -> None:
        self.code = code                          # on self: this object's own data
        self.weight = weight

    def label(self) -> str:
        return f"Parcel {self.code}: {self.weight:.1f} kg"


class ExpressParcel(Parcel):
    """An express parcel IS a Parcel: it inherits __init__ and only changes label()."""

    def label(self) -> str:                       # overriding: same name, new behaviour
        return "EXPRESS " + super().label()       # super(): reuse the base class's label
