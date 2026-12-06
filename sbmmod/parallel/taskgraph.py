"""Task graph of a C++ ``main`` and a safe parallel driver generated from it.

The body of ``main`` is read with libclang.  Supported shape (anything else raises NotParallelizable):
  * declarations ``auto x = f(a, b);`` (a task: its value is computed by the initialiser),
  * plain call statements such as ``print_report(x, y);`` (run in order on the main thread),
  * ``return <literal>;`` last.
A task depends on every earlier task whose variable it uses.  A callee that could write through a
non-const reference/pointer to a local variable, or a use of the same variable by a call statement
that precedes a later task, is refused instead of guessed.  Tasks that call code of a module marked
stateful are chained in source order, so shared state is never touched concurrently.
"""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field

from ..extract.graph import SRC_EXT


class NotParallelizable(Exception):
    pass


@dataclass
class Task:
    idx: int
    name: str
    expr: str
    deps: list = field(default_factory=list)
    files: list = field(default_factory=list)      # source files of the functions it calls
    calls: list = field(default_factory=list)      # names of the functions it calls
    globals: list = field(default_factory=list)    # non-const namespace-scope variables it touches
    kind: str = "task"                              # task | stmt
    text: str = ""
    seconds: float = 0.0


def _builtin_includes():
    """libclang from pip has no builtin headers (stddef.h ...): borrow the compiler's."""
    import shutil
    import subprocess
    for cc in ("clang++", "g++", "c++"):
        if shutil.which(cc):
            try:
                d = subprocess.run([cc, "-print-file-name=include"], capture_output=True, text=True).stdout.strip()
                if d and os.path.isdir(d):
                    return ["-isystem", d]
            except OSError:
                pass
    return []


def _args_for(root, compdb, main_rel):
    extra = _builtin_includes()
    for e in compdb or []:
        f = e["file"] if os.path.isabs(e["file"]) else os.path.join(e.get("directory", root), e["file"])
        if os.path.relpath(os.path.normpath(f), root) == main_rel:
            a = shlex.split(e["command"]) if "command" in e else list(e.get("arguments", []))
            return [x for x in a[1:] if x.startswith(("-I", "-D", "-std", "-isystem"))] + extra
    return ["-std=c++17", f"-I{root}", f"-I{os.path.join(root, 'src')}", f"-I{os.path.join(root, 'include')}"] + extra


def _text(src, cur):
    e = cur.extent
    t = src[e.start.offset:e.end.offset]
    return t.decode("utf-8", "replace") if isinstance(t, bytes) else t


CONSOLE_RE = re.compile(r"\b(printf|fprintf|puts|putchar|std::cout|std::cerr|std::clog|perror|rand|srand|drand48|time|clock)\b")


def _global_refs(stmt, K):
    """Names of non-const namespace-scope variables a statement reads or writes."""
    out = set()
    for cur in stmt.walk_preorder():
        if cur.kind == K.DECL_REF_EXPR:
            r = cur.referenced
            if r is not None and r.kind == K.VAR_DECL and r.semantic_parent is not None \
                    and r.semantic_parent.kind in (K.TRANSLATION_UNIT, K.NAMESPACE) and not r.type.is_const_qualified():
                out.add(r.spelling)
    return out


def parse_body(src, body, root, params=(), is_main=False):
    """Tasks of a function body.  Raises NotParallelizable with the reason when the shape is unsupported."""
    from clang import cindex
    K = cindex.CursorKind
    tasks, var_task, known = [], {}, set(params)
    ret_text = None
    stmts = list(body.get_children())
    for si, st in enumerate(stmts):
        if st.kind == K.DECL_STMT:
            decls = list(st.get_children())
            if len(decls) != 1 or decls[0].kind != K.VAR_DECL:
                raise NotParallelizable("declaration with several variables: " + _text(src, st)[:60])
            vd = decls[0]
            if vd.type.kind in (cindex.TypeKind.LVALUEREFERENCE, cindex.TypeKind.RVALUEREFERENCE):
                raise NotParallelizable("reference variable: " + vd.spelling)
            init = [c for c in vd.get_children() if c.kind not in (K.TYPE_REF, K.NAMESPACE_REF, K.TEMPLATE_REF)]
            if not init:
                raise NotParallelizable("variable without initialiser: " + vd.spelling)
            t = Task(len(tasks), vd.spelling, _text(src, init[-1]), text=_text(src, st))
        elif st.kind == K.RETURN_STMT:
            if si != len(stmts) - 1:
                raise NotParallelizable("return before the end of the body")
            if is_main:
                continue
            ch = list(st.get_children())
            ret_text = _text(src, ch[0]) if ch else ""
            t = Task(len(tasks), "ret", ret_text, kind="ret", text=_text(src, st))
        elif st.kind in (K.CALL_EXPR, K.UNEXPOSED_EXPR):
            t = Task(len(tasks), "stmt%d" % len(tasks), _text(src, st), kind="stmt", text=_text(src, st))
        else:
            raise NotParallelizable("unsupported statement (%s): %s" % (st.kind.name.lower(), _text(src, st)[:50].replace("\n", " ")))
        used, written = set(), set()
        for cur in st.walk_preorder():
            if cur.kind == K.DECL_REF_EXPR and (cur.spelling in var_task or cur.spelling in known):
                used.add(cur.spelling)
            if cur.kind == K.CALL_EXPR:
                callee = cur.referenced
                if callee is not None:
                    d = callee.get_definition() or callee
                    if d.location.file is not None:
                        t.files.append(os.path.relpath(os.path.normpath(d.location.file.name), root))
                        t.calls.append(callee.spelling)
                    for a, p in zip(cur.get_arguments(), list(callee.get_arguments())):
                        ref = next((x for x in a.walk_preorder() if x.kind == K.DECL_REF_EXPR), None)
                        if ref is None or not (ref.spelling in var_task or ref.spelling in known):
                            continue
                        pt = p.type
                        if pt.kind in (cindex.TypeKind.LVALUEREFERENCE, cindex.TypeKind.POINTER) and not pt.get_pointee().is_const_qualified():
                            written.add(ref.spelling)
            if cur.kind in (K.BINARY_OPERATOR, K.COMPOUND_ASSIGNMENT_OPERATOR) and cur.spelling in ("", "="):
                pass
        if written:
            raise NotParallelizable("call may modify local variable(s) %s in: %s" % (sorted(written), t.text[:50].replace("\n", " ")))
        t.globals = sorted(_global_refs(st, K))
        t.deps = sorted({var_task[v] for v in used if v in var_task})
        t.files = sorted(set(t.files))
        if t.kind == "task":
            var_task[t.name] = t.idx
        tasks.append(t)
    stmt_idx = [t.idx for t in tasks if t.kind == "stmt"]
    for t in tasks:
        if t.kind == "task" and any(s < t.idx for s in stmt_idx):
            raise NotParallelizable("side-effect statement before declaration '%s'" % t.name)
    return tasks


def _tu(root, rel, compdb):
    from clang import cindex
    return cindex.Index.create().parse(os.path.join(root, rel), args=["-x", "c++"] + _args_for(root, compdb, rel))


def parse_main(root, main_rel, compdb=None):
    from clang import cindex
    K = cindex.CursorKind
    src = open(os.path.join(root, main_rel), "rb").read()
    tu = _tu(root, main_rel, compdb)
    main = next((c for c in tu.cursor.walk_preorder()
                 if c.kind == K.FUNCTION_DECL and c.spelling == "main" and c.is_definition()), None)
    if main is None:
        raise NotParallelizable("no main() definition")
    body = next((c for c in main.get_children() if c.kind == K.COMPOUND_STMT), None)
    return parse_body(src, body, root, is_main=True), src[:main.extent.start.offset].decode('utf-8', 'replace')


def chain_stateful(tasks, stateful_files):
    """Serialise tasks that call stateful code (or touch globals): each depends on the previous such task."""
    prev = None
    for t in tasks:
        if any(f in stateful_files for f in t.files) or t.globals:
            if prev is not None and prev not in t.deps:
                t.deps = sorted(set(t.deps) | {prev})
            prev = t.idx
    return tasks


def critical_path(tasks):
    finish = {}
    for t in tasks:
        finish[t.idx] = t.seconds + max((finish[d] for d in t.deps), default=0.0)
    return max(finish.values()) if finish else 0.0


def predict(tasks, cores):
    work = sum(t.seconds for t in tasks)
    span = critical_path(tasks)
    best = max(work / cores, span) if work else 0.0
    return dict(work=work, span=span, bound_infinite=(work / span if span else 1.0),
                bound_cores=(work / best if best else 1.0), cores=cores)


def render_driver(tasks, pre, trace_var="SBMMOD_SEQ"):
    """C++ source of a main() that runs independent tasks concurrently with std::async."""
    L = [pre.rstrip(), "#include <chrono>", "#include <cstdio>", "#include <cstdlib>", "#include <future>", "",
         "int main() {",
         f'  const bool seq_ = std::getenv("{trace_var}") != nullptr;      // run sequentially (for timing)',
         '  const bool trace_ = std::getenv("SBMMOD_TRACE") != nullptr;',
         "  auto launch_ = [&](auto fn) { return std::async(seq_ ? std::launch::deferred : std::launch::async, fn).share(); };",
         ""]
    var_of = {t.idx: t.name for t in tasks if t.kind == "task"}
    for t in tasks:
        gets = "".join(f"    const auto& {var_of[d]} = f_{var_of[d]}.get();\n" for d in t.deps if d in var_of)
        if t.kind == "task":
            L.append(f"  auto f_{t.name} = launch_([&] {{\n{gets}"
                     f"    auto t0_ = std::chrono::steady_clock::now();\n"
                     f"    auto r_ = ({t.expr});\n"
                     f'    if (trace_) std::fprintf(stderr, "TASK {t.name} %.6f\\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count());\n'
                     f"    return r_;\n  }});")
        else:
            L.append(f"  {{\n{gets}    auto t0_ = std::chrono::steady_clock::now();\n    {t.text.rstrip(';')};\n"
                     f'    if (trace_) std::fprintf(stderr, "TASK {t.name} %.6f\\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count());\n  }}')
    L.append("  return 0;\n}\n")
    return "\n".join(L)
