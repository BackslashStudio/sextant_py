"""Write src/sextant/_sextant.pyi, the type stub of the native module.

    uv run python tools/gen_stubs.py            # write it
    uv run python tools/gen_stubs.py --check    # exit 1 if it is out of date

nanobind.stubgen gives the classes and signatures. This adds what nanobind
cannot know, from the binding's own tables:

- each call's ``**opts`` as ``Unpack[<Struct>]``, a TypedDict of that option
  struct's fields (``_option_fields()``, the field tables of src/ext/options.h;
  the struct is the one the call's docstring names);
- ``<Enum>Like``, what an enum argument takes: the member, or one of the
  names and aliases the C++ caster matches verbatim (``_enum_tables()``).
  The caster also folds case and '_', '-', ' ', which a Literal cannot say;
- the other ``...Like`` names the C++ casters give as their input side (``LIKE``);
- for a call whose named parameters share names with its option struct, a copy
  of the TypedDict without those fields (those keywords bind to the parameter);
- ``@deprecated(...)`` on a call whose docstring starts "Deprecated (removed in ...".
"""

import json
import re
import sys
from pathlib import Path

from nanobind.stubgen import StubGen

import sextant._sextant as native

ROOT = Path(__file__).resolve().parents[1]
STUB = ROOT / "src" / "sextant" / "_sextant.pyi"

# A call whose options are one of several structs gets a TypedDict of them all.
MERGED = {("PngExportOptions", "SvgExportOptions"): "ExportOptions"}

# Input-side names of the non-enum casters (src/ext/casters.h), by what they take.
LIKE = {"ColorNormLike": "ColorNorm | str", "ZorderLike": "SupportsIndex | float"}


def enum_aliases():
    out = []
    for cls, table in native._enum_tables().items():
        values = list(table["names"]) + [a for a in table["aliases"] if a not in table["names"]]
        literal = ", ".join(json.dumps(v) for v in values)
        # An open set (Colormap: registered names, "_r") takes any str as well.
        tail = " | str" if table.get("open") else ""
        out.append(f"{cls}Like: TypeAlias = sextant._enums.{cls} | Literal[{literal}]{tail}")
    out += [f"{name}: TypeAlias = {ann}" for name, ann in LIKE.items()]
    return out


def typed_dict(struct, fields):
    if struct == "LegendEntry":
        fields = {**fields, "id": f"Required[{fields['id']}]"}
    return [f"class {struct}(TypedDict, total=False):"] + [f"    {n}: {a}" for n, a in fields.items()] + [""]


def typed_dicts(fields):
    out = []
    for struct, f in fields.items():
        out += typed_dict(struct, f)
    for parts, name in MERGED.items():
        out += [f"class {name}({', '.join(parts)}, total=False): ...", ""]
    return out


def option_fields():
    """Each TypedDict's fields by name, the merged ones included."""
    fields = dict(native._option_fields())
    for parts, name in MERGED.items():
        fields[name] = {k: v for p in parts for k, v in fields[p].items()}
    return fields


def options_struct(doc):
    """The TypedDict a docstring's "Keyword options" line names."""
    m = re.search(r"Keyword options \((\w+)\)", doc)
    if m:
        return m.group(1)
    m = re.search(r"Keyword options: (.*)", doc)
    if m:
        parts = tuple(re.findall(r"(\w+) \(", m.group(1)))
        if parts in MERGED:
            return MERGED[parts]
    return None


def type_kwargs(lines, fields):
    """`**opts` -> `**opts: Unpack[<Struct>]`, the struct from the docstring below.

    Returns the lines and the TypedDicts without the fields a call's named
    parameters take (Axes3D.annotate's dx, dy), which the call unpacks instead.
    """
    out = list(lines)
    reduced = {}
    for i, line in enumerate(out):
        if not line.lstrip().startswith("def ") or "**opts)" not in line:
            continue
        # The docstring runs until the next definition.
        doc = []
        for nxt in out[i + 1:]:
            if re.match(r"\s*(def |class |@)", nxt):
                break
            doc.append(nxt)
        struct = options_struct("\n".join(doc))
        if struct is None:
            sys.exit(f"gen_stubs: no 'Keyword options' struct in the docstring of:\n{line}")
        params = set(re.findall(r"(?:\(|,\s*)(\w+)\s*:", line[:line.index("**opts)")]))
        shared = sorted(params & fields[struct].keys())
        if shared:
            name = struct + "Except" + "".join(n.title().replace("_", "") for n in shared)
            reduced[name] = {k: v for k, v in fields[struct].items() if k not in shared}
            struct = name
        out[i] = line.replace("**opts)", f"**opts: Unpack[{struct}])")
    return out, reduced


def mark_deprecated(lines):
    """`@deprecated(<text>)` above each def whose docstring says "Deprecated (removed in ...)"."""
    out = []
    for i, line in enumerate(lines):
        if line.lstrip().startswith("def "):
            doc = []
            for nxt in lines[i + 1:]:
                if re.match(r"\s*(def |class |@)", nxt):
                    break
                doc.append(nxt.strip())
            text = next((d for d in doc if d.startswith("Deprecated (removed in ")), None)
            if text is not None:
                indent = line[: len(line) - len(line.lstrip())]
                out.append(f"{indent}@deprecated({json.dumps(text)})")
        out.append(line)
    return out


def generate():
    sg = StubGen(native, include_docstrings=True, quiet=True)
    sg.put(native)
    lines = sg.get().splitlines()

    # The generated block goes before the first class or function.
    first = next(i for i, l in enumerate(lines) if re.match(r"(class |def |@)", l))
    imports = lines[:first]
    while imports and not imports[-1].strip():
        imports.pop()
    head = [
        "",
        "import collections.abc",
        "from typing import Literal, SupportsFloat, SupportsIndex, TypedDict",
        "",
        "from numpy.typing import ArrayLike",
        "from typing_extensions import Never, Required, TypeAlias, Unpack",
    ]
    fields = option_fields()
    body, reduced = type_kwargs(lines[first:], fields)
    body = mark_deprecated(body)
    if any(line.lstrip().startswith("@deprecated(") for line in body):
        head[-1] += ", deprecated"
    if "import sextant._enums" not in imports:
        head += ["", "import sextant._enums"]
    head += ["", "", "# Generated by tools/gen_stubs.py from the binding's name and field tables.", ""]
    head += [*enum_aliases(), "", "", *typed_dicts(native._option_fields())]
    for name, f in reduced.items():
        head += typed_dict(name, f)
    head += [""]
    return "\n".join(imports + head + body).rstrip("\n") + "\n"


def main():
    text = generate()
    if "--check" in sys.argv[1:]:
        current = STUB.read_text(encoding="utf-8").replace("\r\n", "\n") if STUB.exists() else ""
        if current != text:
            sys.exit(f"{STUB.relative_to(ROOT)} is out of date: run tools/gen_stubs.py")
        return
    STUB.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {STUB.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
