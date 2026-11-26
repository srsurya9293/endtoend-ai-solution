"""Your solution's tools. A tool is a normal Python function with a clear
docstring and typed inputs. The model reads the docstring to decide when to use it.

SAFETY RULES: a tool may READ, COMPUTE or DRAFT. It must never send,
delete, pay or change anything outside the app. Keep results short."""
from datetime import date, timedelta

from langchain_core.tools import tool

MAX_CHARS = 600


def clip(text, limit=MAX_CHARS):
    text = str(text)
    return text if len(text) <= limit else text[:limit] + " ...(cut)"


@tool
def today() -> str:
    """Return today's date as YYYY-MM-DD. Use it when the answer depends on the current date."""
    return date.today().isoformat()


@tool
def add_days(start_date: str, days: int) -> str:
    """Add a number of days to a date written as YYYY-MM-DD and return the new date. Use it for due dates and deadlines."""
    try:
        return (date.fromisoformat(start_date) + timedelta(days=days)).isoformat()
    except ValueError:
        return "Please give the date as YYYY-MM-DD."


# ---- ADD YOUR OWN TOOLS BELOW (at least two that fit your topic) ----
# @tool
# def my_tool(some_input: str) -> str:
#     """One clear sentence: what it does and when to use it."""
#     return clip("...")


TOOLS = [today, add_days]