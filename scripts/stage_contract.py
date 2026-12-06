#!/usr/bin/env python3
"""The contract of a stage inside a long function (r7wf, the run_turn split).

    python3 scripts/stage_contract.py FILE FUNC START END

For lines START..END of FUNC: the local names the stage reads that were
assigned before it (inputs), and the names it assigns that are read after
it (outputs). Names assigned and read only inside the stage are its own.
Module names, builtins and attributes don't count; `self` is listed once.
Also flags `yield` / `return` inside the stage (a generator stage has to
hand its early exit back to the caller).
"""
import ast
import sys
from collections import defaultdict


def main(path, func, start, end):
    tree = ast.parse(open(path).read())
    fn = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func)
    stores, loads = defaultdict(list), defaultdict(list)
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    yields, returns = [], []

    class V(ast.NodeVisitor):
        def visit_FunctionDef(self, n):   # nested defs: their params are theirs
            for d in n.decorator_list:
                self.visit(d)
            stores[n.name].append(n.lineno)
            inner = {a.arg for a in n.args.args + n.args.kwonlyargs}
            for sub in ast.walk(n):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in inner:
                    loads[sub.id].append(sub.lineno)
        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Lambda(self, n):
            inner = {a.arg for a in n.args.args}
            for sub in ast.walk(n.body):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id not in inner:
                    loads[sub.id].append(sub.lineno)

        def visit_Name(self, n):
            (stores if isinstance(n.ctx, (ast.Store, ast.Del)) else loads)[n.id].append(n.lineno)

        def visit_ExceptHandler(self, n):
            if n.name:
                stores[n.name].append(n.lineno)
            self.generic_visit(n)

        def visit_alias(self, n):
            stores[(n.asname or n.name).split(".")[0]].append(getattr(n, "lineno", 0) or 0)

        def visit_Yield(self, n):
            yields.append(n.lineno); self.generic_visit(n)
        visit_YieldFrom = visit_Yield

        def visit_Return(self, n):
            returns.append(n.lineno); self.generic_visit(n)

    for stmt in fn.body:
        V().visit(stmt)
    # imports inside the function body record lineno 0 via alias; fix from Import nodes
    for n in ast.walk(fn):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                k = (a.asname or a.name).split(".")[0]
                stores[k] = [x for x in stores[k] if x] + [n.lineno]
    local = set(stores) | params
    inside = lambda ls: [x for x in ls if start <= x <= end]
    ins, outs = [], []
    # Flow by line order (good enough for straight-line stages; a loop that
    # reads a name before the line that sets it on the next pass isn't seen).
    for name in sorted(local):
        r_in = inside(loads[name])
        s_in = inside(stores[name])
        s_before = [x for x in stores[name] if x < start] or ([fn.lineno] if name in params else [])
        # an input: read in the stage before (or without) the stage setting it
        if r_in and s_before and (not s_in or min(r_in) <= min(s_in)):
            ins.append(name)
        # an output: set in the stage, and the next use after it is a read
        if s_in:
            after = sorted([(x, "load") for x in loads[name] if x > end] +
                           [(x, "store") for x in stores[name] if x > end])
            if after and after[0][1] == "load":
                outs.append(name)
    print(f"{func} {start}-{end}: {len(ins)} inputs, {len(outs)} outputs")
    print("inputs: ", " ".join(ins))
    print("outputs:", " ".join(outs))
    print("yield at:", inside(yields) or "none", "| return at:", inside(returns) or "none")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
