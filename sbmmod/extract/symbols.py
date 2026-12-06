"""Symbol-reference edges via libclang (optional, slower, more precise than #include)."""
from __future__ import annotations

import os
import shlex
from collections import defaultdict

from .graph import SRC_EXT


def symbol_edges(root, files, file_index, compdb, inc_dirs):
    from clang import cindex

    idx = cindex.Index.create()
    cmds = {}
    for e in compdb or []:
        f = e["file"]
        if not os.path.isabs(f):
            f = os.path.join(e.get("directory", root), f)
        args = shlex.split(e.get("command", "")) if "command" in e else list(e.get("arguments", []))
        keep = [a for a in args[1:] if a.startswith(("-I", "-D", "-std", "-isystem"))]
        cmds[os.path.relpath(os.path.normpath(f), root)] = keep
    out = defaultdict(float)
    interesting = (cindex.CursorKind.CALL_EXPR, cindex.CursorKind.TYPE_REF,
                   cindex.CursorKind.DECL_REF_EXPR, cindex.CursorKind.MEMBER_REF_EXPR)
    for rel in files:
        if os.path.splitext(rel)[1].lower() not in SRC_EXT:
            continue
        args = cmds.get(rel) or ["-std=c++17"] + [f"-I{os.path.join(root, d)}" for d in ("", "include")]
        args = ["-x", "c++"] + [a for a in args if a != "-x"]
        tu = idx.parse(os.path.join(root, rel), args=args,
                       options=cindex.TranslationUnit.PARSE_SKIP_FUNCTION_BODIES * 0)
        src = file_index[rel]
        own = os.path.normpath(os.path.join(root, rel))

        def _mine(c):
            f = c.location.file
            return f is not None and os.path.normpath(f.name) == own

        top = [c for c in tu.cursor.get_children() if _mine(c)]  # skip header subtrees
        stack = []
        for t in top:
            stack.extend(t.walk_preorder())
        for cur in stack:
            if cur.kind not in interesting:
                continue
            ref = cur.referenced
            if ref is None or ref.location.file is None:
                continue
            drel = os.path.relpath(ref.location.file.name, root)
            dst = file_index.get(drel)
            if dst and dst != src:
                out[(src, dst)] += 1.0
    return out
