"""CodeMind's edit tools: scope, functions, patch, file, and the folded view (nr5h)."""
import ast

from gaia_common.utils.codemind_edit import (
    apply_functions, code_view, read_answer, read_scope, read_tool, rules, scope_notes,
)

SRC = '''"""Accounts with whole amounts."""
import os


LIMIT = 3


class NoMoney(Exception):
    pass


class Bank:
    """A few accounts."""

    fee = 0

    def __init__(self):
        self._balance = {}

    @staticmethod
    def check(amount):
        if amount <= 0:
            raise ValueError("amount must be above 0")

    def deposit(self, name, amount):
        self.check(amount)
        self._balance[name] += amount


def helper(x):
    return x + 1
'''


def fn_answer(code, scope="change Bank.deposit", tool="functions"):
    return f"SCOPE: {scope}\nTOOL: {tool}\n```python\n{code}```\n"


def test_a_method_is_replaced_by_name_and_the_rest_stays():
    new = ("class Bank:\n    def deposit(self, name, amount, note=\"\"):\n"
           "        self.check(amount)\n        self._balance[name] += amount\n        self.note = note\n")
    edit = read_answer(fn_answer(new), SRC)
    assert edit.tool == "functions" and edit.why == ""
    assert "def deposit(self, name, amount, note=\"\"):" in edit.code
    assert "self.note = note" in edit.code
    assert "@staticmethod" in edit.code and "def helper(x):" in edit.code
    assert edit.code.count("def deposit") == 1
    assert edit.wrote == ["Bank.deposit"]
    ast.parse(edit.code)


def test_a_new_method_goes_at_the_end_of_its_class_with_its_indent():
    new = "class Bank:\n  def close(self, name):\n    del self._balance[name]\n"
    code, why, wrote = apply_functions(SRC, new)
    assert why == "" and wrote == ["Bank.close"]
    tree = ast.parse(code)
    bank = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Bank"][0]
    assert [m.name for m in bank.body if isinstance(m, ast.FunctionDef)][-1] == "close"
    assert "    def close(self, name):\n        del self._balance[name]" in code


def test_a_decorated_method_is_replaced_with_its_decorator():
    new = "class Bank:\n    @staticmethod\n    def check(amount):\n        if amount < 0:\n            raise ValueError\n"
    code, why, _ = apply_functions(SRC, new)
    assert why == "" and code.count("@staticmethod") == 1 and "amount < 0" in code


def test_functions_imports_constants_and_new_classes():
    new = "import json\nfrom os import path\nLIMIT = 5\nTAX = 2\n\ndef helper(x):\n    return x * 2\n\nclass Ledger:\n    pass\n"
    code, why, wrote = apply_functions(SRC, new)
    assert why == ""
    assert "LIMIT = 5" in code and "LIMIT = 3" not in code and "TAX = 2" in code
    assert code.index("import json") < code.index("class Bank")
    assert "return x * 2" in code and "return x + 1" not in code
    assert code.rstrip().endswith("pass") and "class Ledger" in code
    assert {"LIMIT", "TAX", "helper", "Ledger"} <= set(wrote)
    assert code.count("import os") == 1


def test_a_class_attribute_is_replaced_or_added():
    code, why, _ = apply_functions(SRC, "class Bank:\n    fee = 2\n    rate = 1\n")
    assert why == "" and "fee = 2" in code and "fee = 0" not in code and "rate = 1" in code
    ast.parse(code)


def test_a_function_written_where_the_file_has_a_class_is_refused():
    code, why, _ = apply_functions(SRC, "def Bank():\n    pass\n")
    assert code is None and "class in the file" in why


def test_other_top_level_statements_send_her_to_the_file_tool():
    code, why, _ = apply_functions(SRC, "print('hi')\n")
    assert code is None and "TOOL: file" in why


def test_bad_python_says_so():
    edit = read_answer(fn_answer("def helper(x:\n    pass\n"), SRC)
    assert edit.code is None and "isn't valid Python" in edit.why


def test_an_answer_that_changes_nothing_is_not_an_edit():
    edit = read_answer(fn_answer("def helper(x):\n    return x + 1\n", "change helper"), SRC)
    assert edit.code is None and edit.why == "it changes nothing"


def test_the_patch_tool_still_works_and_mismatches_still_fail():
    good = ("SCOPE: change helper\nTOOL: patch\n<<<<<<< SEARCH\n    return x + 1\n=======\n"
            "    return x + 2\n>>>>>>> REPLACE\n")
    edit = read_answer(good, SRC)
    assert edit.tool == "patch" and "return x + 2" in edit.code
    bad = good.replace("return x + 1\n=", "return x + 9  # mine\n=")
    edit = read_answer(bad, SRC)
    assert edit.code is None and "SEARCH" in edit.why


def test_the_file_tool_takes_the_whole_file():
    whole = "def helper(x):\n    return 0\n"
    edit = read_answer(f"SCOPE: change helper\nTOOL: file\n```python\n{whole}```", SRC)
    assert edit.tool == "file" and edit.code == whole


def test_the_tool_is_read_from_the_answer_when_she_doesnt_name_it():
    assert read_tool("<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE", SRC) == "patch"
    assert read_tool("```python\ndef helper(x):\n    return 2\n```", SRC) == "functions"
    whole = SRC.replace("x + 1", "x + 2")
    assert read_tool(f"```python\n{whole}```", SRC) == "file"
    assert read_tool("TOOL: **functions**\n```python\n" + whole + "```", SRC) == "functions"


def test_a_tool_with_no_code_block_says_so():
    edit = read_answer("SCOPE: change helper\nTOOL: functions\ndef helper(x): return 2\n", SRC)
    assert edit.code is None and "no ```python block" in edit.why


def test_scope_is_read_leniently():
    s = read_scope("SCOPE: change Bank.open, Bank.withdraw; add Bank.statement() and Bank.close")
    assert s.change == ["Bank.open", "Bank.withdraw"]
    assert s.add == ["Bank.statement", "Bank.close"]
    s = read_scope("**SCOPE:** add `merge`; change nothing")
    assert s.add == ["merge"] and s.change == []


def test_scope_notes_are_facts_about_the_file():
    s = read_scope("SCOPE: change Bank.withdraw, deposit; add helper")
    notes = scope_notes(s, SRC)
    assert "Bank.withdraw is under change but isn't in the file" in notes
    assert not any("deposit" in n for n in notes)
    assert "helper is under add but is already in the file" in notes


def test_a_small_file_is_shown_whole():
    view, folded = code_view(SRC, focus=["helper"])
    assert view == SRC and not folded


def big_source(n=60):
    parts = ['"""Many functions."""\n']
    for i in range(n):
        parts.append(f'\n\ndef f{i}(x):\n    """Function {i}."""\n' + "".join(f"    x += {j}\n" for j in range(8))
                     + "    return x\n")
    parts.append("\n\nclass Box:\n    def put(self, x):\n" + "".join(f"        x += {j}\n" for j in range(8))
                 + "        return x\n")
    return "".join(parts)


def test_a_long_file_is_folded_outside_the_focus():
    src = big_source()
    view, folded = code_view(src, focus=["f3", "Box"], limit=2000)
    assert folded and len(view) < len(src)
    assert "def f3(x):\n    \"\"\"Function 3.\"\"\"\n    x += 0" in view
    assert "def f4(x):\n    \"\"\"Function 4.\"\"\"\n    ...  # 9 lines folded: f4" in view
    assert "        x += 7\n        return x" in view.split("class Box:")[1]
    ast.parse(view)


def test_functions_work_on_a_folded_view_because_nothing_is_quoted():
    src = big_source()
    view, _ = code_view(src, focus=["f3"], limit=2000)
    assert "lines folded: f40" in view
    code, why, _ = apply_functions(src, "def f40(x):\n    return -x\n")
    assert why == "" and "def f40(x):\n    return -x\n" in code
    assert code.count("def f40") == 1 and "def f41(x):\n    \"\"\"Function 41.\"\"\"\n    x += 0" in code
    assert len(code.splitlines()) < len(src.splitlines())


def test_the_rules_mention_folding_only_when_folded():
    assert "folded" not in rules(False) and "folded" in rules(True)
    assert all(t in rules() for t in ("functions:", "patch:", "file:", "SCOPE:", "TOOL:"))


def test_a_changed_class_line_is_kept_and_a_new_base_goes_before_its_use():
    src = '"""Polls."""\n\n\nclass AlreadyVoted(Exception):\n    pass\n\n\nclass Poll:\n    def vote(self):\n        return 1\n'
    new = ("class PollError(Exception):\n    pass\n\n\nclass AlreadyVoted(PollError):\n    pass\n\n\n"
           "class Poll:\n    def vote(self):\n        self._open()\n        return 1\n\n    def _open(self):\n        pass\n")
    code, why, wrote = apply_functions(src, new)
    assert why == "", why
    assert code.index("class PollError") < code.index("class AlreadyVoted(PollError):")
    assert "class AlreadyVoted(Exception)" not in code
    assert "def _open(self)" in code and "self._open()" in code
    ns = {}
    exec(compile(code, "poll.py", "exec"), ns)
    assert issubclass(ns["AlreadyVoted"], ns["PollError"])


def test_a_new_field_goes_after_the_fields_a_dataclass_has():
    src = ("from dataclasses import dataclass\n\n\n@dataclass\nclass Command:\n    \"\"\"A command.\"\"\"\n"
           "    name: str\n    args: list\n\n    def show(self):\n        return self.name\n")
    code, why, _ = apply_functions(src, "class Command:\n    quoted: bool = False\n")
    assert why == ""
    assert code.index("args: list") < code.index("quoted: bool = False") < code.index("def show")
    exec(compile(code, "c.py", "exec"), {})


def test_a_replacement_and_an_insert_at_one_line_both_land():
    src = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
    code, why, _ = apply_functions(src, "def new():\n    return 0\n\n\ndef b():\n    return 3\n")
    assert why == ""
    assert code.index("def a") < code.index("def new") < code.index("def b") and "return 3" in code
    assert "return 2" not in code


def test_a_bare_class_line_keeps_the_decorator_and_bases():
    src = "from dataclasses import dataclass\n\n\n@dataclass\nclass Cmd(object):\n    name: str\n"
    code, why, _ = apply_functions(src, "class Cmd:\n    def show(self):\n        return self.name\n")
    assert why == "" and "@dataclass\nclass Cmd(object):" in code
    ns = {}
    exec(compile(code, "c.py", "exec"), ns)
    assert ns["Cmd"]("x").show() == "x"
