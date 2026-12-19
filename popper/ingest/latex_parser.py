"""LaTeX source parser: flatten, section tree, appendix, tables to cell grids, captions, footnotes, bibliography.

A pure-python walker is used instead of plasTeX: it tolerates arbitrary conference style files, which
plasTeX does not. Math is dropped to a marker for display equations and kept raw inline.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..corpus.model import Block, Document
from ..util import sha256_file

BS = "\\"
SYMBOLS = {r"\pm": "±", r"\times": "×", r"\%": "%", r"\&": "&", r"\_": "_", r"\#": "#", r"\$": "$",
           r"\leq": "≤", r"\geq": "≥", r"\le": "≤", r"\ge": "≥", r"\approx": "≈", r"\sim": "~",
           r"\cdot": "·", r"\ldots": "...", r"\dots": "...", r"\,": " ", r"\;": " ", r"\!": "", r"\ ": " ",
           "~": " ", "---": "—", "--": "–", "``": '"', "''": '"', r"\alpha": "α", r"\beta": "β",
           r"\gamma": "γ", r"\mu": "μ", r"\sigma": "σ", r"\epsilon": "ε", r"\rightarrow": "→",
           r"\to": "→", r"\uparrow": "↑", r"\downarrow": "↓"}
KEEP_ARG = ("textbf", "textit", "emph", "texttt", "textsc", "textrm", "textsf", "underline", "mathrm", "mathbf",
            "mathcal", "text", "mbox", "hbox", "url", "textsuperscript", "textsubscript", "mathit", "boldsymbol",
            "bm", "ac", "acro")
DROP_ARG = ("label", "cite", "citep", "citet", "citeauthor", "citeyear", "vspace", "hspace", "vskip",
            "setlength", "addtolength", "includegraphics", "bibliographystyle", "bibliography", "index",
            "thispagestyle", "pagestyle", "captionsetup", "phantom", "hphantom", "vphantom", "arrayrulecolor",
            "addlinespace", "cellcolor", "rowcolor", "color")
DROP_BARE = r"noindent|centering|raggedright|newline|clearpage|newpage|medskip|bigskip|smallskip|small|footnotesize|scriptsize|tiny|large|Large|normalsize|bf|it|tt|em|hline|toprule|midrule|bottomrule"


def read_tex(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def strip_comments(s: str) -> str:
    out = []
    for line in s.split("\n"):
        m = re.search(r"(?<!\\)(?:\\\\)*%", line)
        if m:
            line = line[: m.end() - 1]
        out.append(line)
    return "\n".join(out)


def find_main(root: Path) -> Path | None:
    cands = [p for p in root.rglob("*.tex") if "begin{document}" in read_tex(p)]
    if not cands:
        return None
    cands.sort(key=lambda p: (len(p.relative_to(root).parts), -p.stat().st_size))
    pref = [p for p in cands if p.stem in ("main", "paper", "ms", "arXiv", "root")]
    return (pref or cands)[0]


def flatten(path: Path, root: Path, seen: set | None = None, depth: int = 0) -> str:
    seen = seen if seen is not None else {path.resolve()}
    s = strip_comments(read_tex(path))

    def repl(m):
        name = m.group(2).strip()
        for base in (path.parent, root):
            for cand in (base / name, base / (name + ".tex")):
                if cand.is_file() and cand.resolve() not in seen and depth < 12:
                    seen.add(cand.resolve())
                    return "\n" + flatten(cand, root, seen, depth + 1) + "\n"
        return ""
    return re.sub(r"\\(input|include|subfile)\s*\{([^}]*)\}", repl, s)


def match_brace(s: str, i: int, open_c="{", close_c="}") -> int:
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return -1


def cmd_arg(s: str, name: str, start: int = 0):
    """Find \\name[opt]{arg}; return (arg, begin, end) or None."""
    m = re.compile(r"\\" + re.escape(name) + r"\*?\s*(?:\[[^\]]*\])?\s*\{").search(s, start)
    if not m:
        return None
    ob = m.end() - 1
    cb = match_brace(s, ob)
    if cb < 0:
        return None
    return s[ob + 1:cb], m.start(), cb + 1


def extract_env(s: str, names: tuple[str, ...]):
    """Yield (name, body, start, end) for top-level environments in `names`."""
    pat = re.compile(r"\\begin\{(" + "|".join(re.escape(n) for n in names) + r")(\*?)\}")
    pos = 0
    while True:
        m = pat.search(s, pos)
        if not m:
            return
        full = m.group(1) + m.group(2)
        end_pat = re.compile(r"\\end\{" + re.escape(full) + r"\}")
        begin_pat = re.compile(r"\\begin\{" + re.escape(full) + r"\}")
        depth, j = 1, m.end()
        end = body_end = len(s)
        while depth:
            e = end_pat.search(s, j)
            if not e:
                break
            b = begin_pat.search(s, j, e.start())
            if b:
                depth += 1
                j = b.end()
            else:
                depth -= 1
                j = e.end()
                end, body_end = e.end(), e.start()
        yield m.group(1), s[m.end():body_end], m.start(), end
        pos = end


def latex_to_text(s: str) -> str:
    s = re.sub(r"\\begin\{(equation|align|eqnarray|gather|multline|displaymath)\*?\}.*?\\end\{\1\*?\}", " [EQUATION] ", s, flags=re.S)
    s = re.sub(r"\\\[.*?\\\]", " [EQUATION] ", s, flags=re.S)
    s = re.sub(r"\$\$.*?\$\$", " [EQUATION] ", s, flags=re.S)
    s = re.sub(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{[^}]*\}", "[CITE]", s)
    s = re.sub(r"\\(?:ref|eqref|autoref|cref|Cref|pageref)\{([^}]*)\}", lambda m: "[" + m.group(1) + "]", s)
    for name in DROP_ARG:
        while True:
            r = cmd_arg(s, name)
            if not r:
                break
            s = s[:r[1]] + s[r[2]:]
    for _ in range(4):
        s = re.sub(r"\\(?:" + "|".join(KEEP_ARG) + r")\*?(?:\[[^\]]*\])?\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:multirow|multicolumn)\{[^{}]*\}\{[^{}]*\}\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:" + DROP_BARE + r")(?![a-zA-Z])", " ", s)
    for k in sorted(SYMBOLS, key=len, reverse=True):
        s = s.replace(k, SYMBOLS[k])
    s = s.replace("$", "")
    s = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\.", " ", s)
    s = s.replace("{", "").replace("}", "").replace("^", "").replace("\\", " ")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


# ---------------- tables ----------------
_RULE = r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|specialrule\{[^}]*\}\{[^}]*\}\{[^}]*\})"


def parse_tabular(body: str) -> tuple[list[list[str]], int]:
    """Parse a float body or bare tabular into a cell grid. Returns (rows, header_rows)."""
    m = re.search(r"\\begin\{(tabular\*?|tabularx|longtable|array)\}", body)
    if not m:
        return [], 0
    rest = body[m.end():]
    if m.group(1) in ("tabular*", "tabularx"):
        rest = rest.lstrip()
        if rest.startswith("{"):
            rest = rest[match_brace(rest, 0) + 1:]
    rest = rest.lstrip()
    if rest.startswith("["):
        rest = rest[rest.index("]") + 1:].lstrip()
    if rest.startswith("{"):
        rest = rest[match_brace(rest, 0) + 1:]
    end = re.search(r"\\end\{" + re.escape(m.group(1)) + r"\}", rest)
    inner = rest[: end.start()] if end else rest
    inner = re.sub(r"\\(?:caption|label)\*?(?:\[[^\]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}", "", inner)
    raw_rows = re.split(r"\\\\(?:\[[^\]]*\])?", inner)
    rows: list[list[str]] = []
    header_rows = 0
    for rr in raw_rows:
        if rows and not header_rows and re.match(r"\s*\\(?:midrule|hline)", rr):
            header_rows = len(rows)
        txt = re.sub(_RULE, "\n", rr)
        cells: list[str] = []
        for p in re.split(r"(?<!\\)&", txt):
            span = 1
            mc = re.search(r"\\multicolumn\{(\d+)\}\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", p)
            if mc:
                span = int(mc.group(1))
                p = p.replace(mc.group(0), mc.group(2))
            cells.append(latex_to_text(p).replace("\n", " ").strip())
            cells.extend([""] * (span - 1))
        if any(cells):
            rows.append(cells)
    w = max((len(r) for r in rows), default=0)
    rows = [r + [""] * (w - len(r)) for r in rows]
    return rows, max(1, min(header_rows or 1, len(rows)))


# ---------------- bibliography ----------------
_BIBITEM = r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\}|\Z)"


def parse_bibliography(root: Path, flat: str) -> list[dict]:
    items: list[dict] = []
    for p in sorted(root.rglob("*.bbl")):
        for m in re.finditer(_BIBITEM, strip_comments(read_tex(p)), re.S):
            items.append({"key": m.group(1), "title": latex_to_text(m.group(2))[:400]})
    for p in sorted(root.rglob("*.bib")):
        for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,(.*?)(?=\n@|\Z)", read_tex(p), re.S):
            t = re.search(r"\btitle\s*=\s*[{\"](.*?)[}\"]\s*,?\s*\n", m.group(2), re.S | re.I)
            items.append({"key": m.group(1), "title": latex_to_text(t.group(1))[:400] if t else ""})
    for m in re.finditer(_BIBITEM, flat, re.S):
        items.append({"key": m.group(1), "title": latex_to_text(m.group(2))[:400]})
    seen, out = set(), []
    for it in items:
        if it["key"] not in seen:
            seen.add(it["key"])
            out.append(it)
    return out


# ---------------- main entry ----------------

def parse_latex_dir(root: Path, paper_id: str, source: dict, raw_path: str) -> Document:
    main = find_main(root)
    if main is None:
        raise ValueError(f"no main .tex with \\begin{{document}} in {root}")
    flat = flatten(main, root)
    t = next((r for r in (cmd_arg(flat, n) for n in ("title", "icmltitle", "Title", "aistatstitle", "mytitle")) if r and r[0].strip()), None)
    title = re.sub(r"^\d{3,5}\s+", "", latex_to_text(t[0]).replace("\n", " ")) if t else main.stem
    bibs = parse_bibliography(root, flat)
    dm = re.search(r"\\begin\{document\}", flat)
    body = (flat[dm.end():] if dm else flat).split("\\end{document}")[0]
    body = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", body, flags=re.S)
    doc = Document(paper_id=paper_id, title=title, source=source, raw_sha256=sha256_file(raw_path),
                   raw_path=raw_path, cites=bibs, parser="latex-walker")

    floats: dict[str, tuple[str, str]] = {}
    footnotes: dict[str, str] = {}

    def pull(text: str, names: tuple[str, ...]) -> str:
        out, pos = [], 0
        for name, fb, st, en in list(extract_env(text, names)):
            out.append(text[pos:st])
            key = f"@@FLOAT{len(floats)}@@"
            floats[key] = (name, text[st:en])
            out.append(f"\n\n{key}\n\n")
            pos = en
        out.append(text[pos:])
        return "".join(out)

    def pull_footnotes(text: str) -> str:
        while True:
            r = cmd_arg(text, "footnote")
            if not r:
                return text
            key = f"@@FN{len(footnotes)}@@"
            footnotes[key] = r[0]
            text = text[:r[1]] + key + text[r[2]:]

    body = pull(body, ("figure", "table", "wrapfigure", "wraptable", "sidewaystable", "sidewaysfigure"))
    body = pull(body, ("tabular", "tabularx", "longtable"))
    body = pull_footnotes(body)
    for k in list(floats):
        floats[k] = (floats[k][0], pull_footnotes(floats[k][1]))

    blocks: list[Block] = []
    sections: dict[str, str] = {}
    counters = {"T": 0, "F": 0, "FN": 0}
    st = {"sec": 0, "sub": 0, "app_n": 0, "app": "", "sub_app": 0, "p": 0, "anchor": f"{paper_id}.S0",
          "title": "", "in_app": False, "mode": "body"}

    def add(anchor, kind, text, **kw):
        blocks.append(Block(anchor=anchor, kind=kind, text=text, section=st["title"], **kw))

    def emit_float(key: str):
        name, fb = floats[key]
        cap = cmd_arg(fb, "caption")
        cap_txt = latex_to_text(cap[0]) if cap else ""
        if "figure" in name:
            counters["F"] += 1
            if cap_txt:
                add(f"{paper_id}.F{counters['F']}.cap", "caption", cap_txt)
            return
        rows, hdr = parse_tabular(fb)
        if not rows:
            return
        counters["T"] += 1
        add(f"{st['anchor']}.T{counters['T']}", "table", cap_txt,
            table={"label": f"Table {counters['T']}", "caption": cap_txt, "rows": rows, "header_rows": hdr})

    def flush(buf: list[str]):
        txt = "".join(buf)
        buf.clear()
        for chunk in re.split(r"\n\s*\n", txt):
            if not chunk.strip():
                continue
            for part in re.split(r"(@@FLOAT\d+@@)", chunk):
                part = part.strip()
                if not part:
                    continue
                if re.fullmatch(r"@@FLOAT\d+@@", part):
                    emit_float(part)
                    continue
                t = latex_to_text(re.sub(r"@@FN\d+@@", " ", part))
                if len(t) >= 25:
                    st["p"] += 1
                    if st["mode"] == "abstract":
                        add(f"{paper_id}.ABS.p{st['p']}", "abstract", t)
                    else:
                        kind = "ack" if re.match(r"(?i)acknowledg", st["title"]) else "para"
                        add(f"{st['anchor']}.p{st['p']}", kind, t)
                for fk in re.findall(r"@@FN\d+@@", part):
                    counters["FN"] += 1
                    add(f"{paper_id}.FN{counters['FN']}", "footnote", latex_to_text(footnotes[fk]))

    tokens = re.split(r"(\\appendix\b|\\(?:sub)*section\*?\s*(?:\[[^\]]*\])?\s*\{|\\paragraph\*?\s*\{|\\begin\{abstract\}|\\end\{abstract\})", body)
    buf: list[str] = []
    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if i % 2 == 0:
            buf.append(tk)
            i += 1
            continue
        if tk == "\\begin{abstract}":
            flush(buf)
            st.update(mode="abstract", p=0, title="Abstract")
        elif tk == "\\end{abstract}":
            flush(buf)
            st.update(mode="body", p=0)
        elif tk.startswith("\\appendix"):
            flush(buf)
            st.update(in_app=True, app_n=0)
        elif tk.startswith("\\paragraph"):
            nxt = tokens[i + 1]
            cb = match_brace("{" + nxt, 0)
            head = nxt[: cb - 1] if cb > 0 else ""
            buf.append("\n\n" + latex_to_text(head) + ". " + (nxt[cb:] if cb > 0 else nxt))
            tokens[i + 1] = ""
        else:
            flush(buf)
            level = tk.count("sub") + 1
            nxt = tokens[i + 1]
            cb = match_brace("{" + nxt, 0)
            title_raw = nxt[: cb - 1] if cb > 0 else nxt.split("}")[0]
            tokens[i + 1] = nxt[cb:] if cb > 0 else ""
            title = latex_to_text(title_raw).replace("\n", " ")
            st["mode"] = "body"
            if level <= 2 or (st["in_app"] and level == 1):
                st["p"] = 0
            st["title"] = title
            if st["in_app"]:
                if level == 1:
                    st["app_n"] += 1
                    st["app"] = chr(ord("A") + (st["app_n"] - 1) % 26) + (str((st["app_n"] - 1) // 26) if st["app_n"] > 26 else "")
                    st["sub_app"] = 0
                    st["anchor"] = f"{paper_id}.APP.{st['app']}"
                elif level == 2:
                    st["sub_app"] += 1
                    st["anchor"] = f"{paper_id}.APP.{st['app'] or 'A'}.S{st['sub_app']}"
            else:
                if level == 1:
                    st["sec"] += 1
                    st["sub"] = 0
                    st["anchor"] = f"{paper_id}.S{st['sec']}"
                elif level == 2:
                    st["sub"] += 1
                    st["anchor"] = f"{paper_id}.S{st['sec']}.{st['sub']}"
            if level <= 2:
                sections[st["anchor"]] = title
        i += 1
    flush(buf)
    if bibs:
        blocks.append(Block(anchor=f"{paper_id}.BIB", kind="bib",
                            text="References: " + " | ".join(b["title"] for b in bibs if b["title"])[:60000]))
    seen: dict[str, int] = {}
    for b in blocks:
        if b.anchor in seen:
            seen[b.anchor] += 1
            b.anchor = f"{b.anchor}d{seen[b.anchor]}"
        else:
            seen[b.anchor] = 0
    doc.blocks = blocks
    doc.meta.update(main_tex=str(main.relative_to(root)), sections=sections)
    return doc
