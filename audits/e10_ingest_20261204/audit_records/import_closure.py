"""Static import closure of job entry files at a git commit (repository modules only), plus dynamic-import sites.

    python import_closure.py <repo> <commit> <entry> [<entry> ...]

Module names are resolved against kaggle/, bench/gn/, kaggle/drafts/ and the repo root (the jobs' sys.path entries),
reading every file with `git show <commit>:<path>`; prints the closure and any importlib / __import__ / runpy /
subprocess site naming a .py file.
"""
import ast, re, subprocess, sys

repo, commit, entries = sys.argv[1], sys.argv[2], sys.argv[3:]
DIRS = ("kaggle", "bench/gn", "kaggle/drafts", "")
tree = set(subprocess.run(["git", "-C", repo, "ls-tree", "-r", "--name-only", commit], capture_output=True, text=True,
                          check=True).stdout.split("\n"))


def show(path):
    return subprocess.run(["git", "-C", repo, "show", f"{commit}:{path}"], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


def resolve(mod):
    head = mod.split(".")[0]
    out = []
    for d in DIRS:
        p = f"{d}/{head}.py" if d else f"{head}.py"
        if p in tree:
            out.append(p)
        pk = f"{d}/{head}/__init__.py" if d else f"{head}/__init__.py"
        if pk in tree:
            out.append(pk)
    return out


seen, todo, dyn = set(), list(entries), []
while todo:
    p = todo.pop()
    if p in seen:
        continue
    seen.add(p)
    src = show(p)
    for node in ast.walk(ast.parse(src)):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        for n in names:
            for q in resolve(n):
                if not q.endswith("__init__.py"):  # packages (gsplat/) are listed, not expanded
                    todo.append(q)
                else:
                    seen.add(q)
    for i, line in enumerate(src.split("\n"), 1):
        if re.search(r"importlib|__import__|runpy|exec_module", line) or re.search(r"[\w/]+\.py\b", line) and "subprocess" in src:
            m = re.findall(r"[\w/.-]+\.py\b", line)
            if re.search(r"importlib|__import__|runpy|exec_module", line) or m:
                dyn.append((p, i, line.strip()[:160]))
print(f"closure at {commit[:8]} from {entries}: {len(seen)} files")
for p in sorted(seen):
    print("  ", p)
print("dynamic-import / .py-naming sites:")
for d in dyn:
    if re.search(r"importlib|__import__|runpy|exec_module", d[2]) or ".py" in d[2]:
        print("  ", d)
