"""The model calls a Python function, after asking you.   python examples/tools.py [http://127.0.0.1:8080]"""
import datetime
import sys

from chonkstream import Client


def weekday(date: str) -> str:
    """The day of the week of a date.

    date: YYYY-MM-DD
    """
    return datetime.date.fromisoformat(date).strftime("%A")


def approve(call):
    return input("run %s(%s)? [y/N] " % (call.name, call.arguments)).strip().lower() == "y"


client = Client(*sys.argv[1:2])
answer, messages = client.run_tools("On which day of the week was 20 July 1969? Use the tool.", [weekday], approve=approve, max_tokens=1000)
print(answer.text)
