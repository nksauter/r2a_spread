"""Write JSON for human readers: anything that fits in WIDTH columns stays on one
line, and long lists of scalars are packed to fill the WIDTH-column line."""
import json
import textwrap

WIDTH = 160


def fmt(obj, ind=0, col=0):
    """Format obj, whose text starts at column col on a line indented by ind."""
    pad = " " * ind
    inner = pad + "  "
    flat = json.dumps(obj, separators=(", ", ": "))
    if col + len(flat) + 1 <= WIDTH:            # +1 leaves room for a comma
        return flat
    if isinstance(obj, dict) and all(not isinstance(v, (dict, list))
                                     for v in obj.values()):
        # all-scalar object: pack "key": value pairs, wrapping after "{"
        pairs = [f"{json.dumps(k)}: {json.dumps(v)}" for k, v in obj.items()]
        cont = " " * (col + 1)
        lines, cur = [], "{"
        for i, p in enumerate(pairs):
            tail = "," if i < len(pairs) - 1 else "}"
            piece = p + tail
            sep = "" if cur in ("{", cont) else " "
            start = col if not lines else 0
            if cur not in ("{", cont) and start + len(cur) + 1 + len(piece) + 1 > WIDTH:
                lines.append(cur)
                cur, sep = cont, ""
            cur += sep + piece
        lines.append(cur)
        return "\n".join(lines)
    if isinstance(obj, dict):
        items = []
        for k, v in obj.items():
            key = f"{inner}{json.dumps(k)}: "
            items.append(key + fmt(v, ind + 2, len(key)))
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(obj, list):
        if all(not isinstance(x, (dict, list)) for x in obj):
            body = ", ".join(json.dumps(x) for x in obj) + ","
            lines = textwrap.wrap(body, WIDTH, initial_indent=inner,
                                  subsequent_indent=inner, break_long_words=False)
            lines[-1] = lines[-1][:-1]           # drop the trailing comma
            return "[\n" + "\n".join(lines) + f"\n{pad}]"
        items = [inner + fmt(x, ind + 2, len(inner)) for x in obj]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    return flat


def dump(obj, filename):
    text = fmt(obj) + "\n"
    assert json.loads(text) == obj
    assert max(len(l) for l in text.splitlines()) <= WIDTH
    with open(filename, "w") as f:
        f.write(text)
