"""Extract a bounded engine index without retaining other metric labels."""
import re


_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\[\\"n])*)"')


def engine_index(labels):
    """Return a native numeric engine index, or None for ambiguous labels."""
    if not labels or not labels.startswith('{') or not labels.endswith('}'):
        return None
    body = labels[1:-1]
    position, engine, seen = 0, None, set()
    while position < len(body):
        match = _LABEL.match(body, position)
        if match is None or match[1] in seen:
            return None
        seen.add(match[1])
        if match[1] == 'engine':
            value = match[2]
            if not re.fullmatch(r'[0-9]{1,9}', value):
                return None
            engine = int(value)
        position = match.end()
        if position < len(body):
            if body[position] != ',' or position + 1 == len(body):
                return None
            position += 1
    return engine
