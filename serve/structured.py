"""JSON response formats at the HTTP boundary: prompt once, validate before delivery.

The native engine has no grammar decoder. Failed generations are errors, never
silently retried or returned as successful structured output.

`jsonschema` is optional (no new hard dependency of the server): json_object needs only the standard library, and
json_schema is checked against its schema when the package is installed - without it, only that the answer is one
JSON object, and the server says so once.
"""
import json
import threading


class StructuredOutputError(RuntimeError):
    pass


class _ObjectOnly:
    """The validator for json_object, and for json_schema without jsonschema: one JSON object."""

    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _ObjectError()


class _ObjectError:
    absolute_path = ()
    message = "the answer is not a JSON object"


class _ObjectOrArray:
    """Validator for native json_object (format_schema allows object or array)."""

    def iter_errors(self, value):
        if not isinstance(value, (dict, list)):
            yield _ObjectOrArrayError()


class _ObjectOrArrayError:
    absolute_path = ()
    message = "the answer is not a JSON object or array"


_jsonschema = None                     # (validators, SchemaError, Registry, NoSuchResource), False when not installed
_jsonschema_lock = threading.Lock()


def jsonschema_modules():
    """jsonschema, imported on first use; None when it is not installed (said once, in the server window)."""
    global _jsonschema
    with _jsonschema_lock:
        if _jsonschema is None:
            try:
                from jsonschema import validators
                from jsonschema.exceptions import SchemaError
                from referencing import Registry
                from referencing.exceptions import NoSuchResource
                _jsonschema = (validators, SchemaError, Registry, NoSuchResource)
            except ImportError:
                _jsonschema = False
                print('[strata] response_format json_schema: the Python package jsonschema is not installed, so '
                      'answers are only checked to be one JSON object (python -m pip install "jsonschema>=4.23,<5")',
                      flush=True)
        return _jsonschema or None


def _only_objects(node, root, refs=()):
    """True when every value `node` accepts is a JSON object, so "return one JSON object" stays true.

    `type: object`, an anyOf/oneOf whose branches all qualify (e.g. a root union of object shapes, which llama.cpp's
    grammar path accepts and apps send), an allOf with a qualifying member, or a local `$ref` to one of these.
    Anything that can also be an array, string, number, boolean or null (including `type: ["object", "null"]`) is
    not, and a `$ref` cycle never qualifies.
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == "object":
        return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in refs:
        target = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return _only_objects(target, root, refs + (ref,))
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches and all(_only_objects(b, root, refs) for b in branches):
            return True
    branches = node.get("allOf")
    return isinstance(branches, list) and any(_only_objects(b, root, refs) for b in branches)


def prepare_format(response_format, messages, with_tools=False, inject_prompt=True):
    if response_format is None:
        return messages, None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return messages, None
    if kind == "json_object":
        schema = {"type": "object"}
        modules = None                 # the standard library is enough for "one JSON object"
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a schema object")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise ValueError("response_format.json_schema needs a name")
        if "strict" in spec and not isinstance(spec["strict"], bool):
            raise ValueError("response_format.json_schema.strict must be boolean")
        schema = spec["schema"]
        if not _only_objects(schema, schema):
            raise ValueError("response_format schema must accept only JSON objects at its root "
                             "(type object, or anyOf/oneOf of object schemas)")
        modules = jsonschema_modules()
    else:
        raise ValueError("response_format.type must be text, json_object or json_schema")

    def check_refs(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("$ref", "$dynamicRef") and isinstance(value, str) and not value.startswith("#"):
                    raise ValueError("response_format supports only local schema references (#...)")
                check_refs(value)
        elif isinstance(node, list):
            for value in node:
                check_refs(value)
    check_refs(schema)
    if modules is None:
        validator = _ObjectOrArray() if (kind == "json_object" and not inject_prompt) else _ObjectOnly()
    else:
        validators, SchemaError, Registry, NoSuchResource = modules

        def no_remote(uri):
            raise NoSuchResource(ref=uri)

        try:
            cls = validators.validator_for(schema)
            cls.check_schema(schema)
            validator = cls(schema, registry=Registry(retrieve=no_remote))
        except SchemaError as exc:
            raise ValueError(f"invalid response_format schema: {exc.message}") from exc
    if not inject_prompt:
        return messages, validator
    directive = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
                 "No Markdown, headings, code fences, commentary, or text outside the JSON. "
                 "Use every required field, correct types, and only allowed fields. "
                 "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n" +
                 json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    if with_tools:
        # /v1/responses (#782): the schema is for the final answer; a turn that calls a tool is not an answer
        directive += ("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "
                      "what you write once you are done with the tools.")
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content") or ""
        if isinstance(content, list):
            messages[0]["content"] = content + [{"type": "text", "text": directive}]
        else:
            messages[0]["content"] = content + "\n\n" + directive
    else:
        messages.insert(0, {"role": "system", "content": directive})
    return messages, validator


def _scan_balanced_span(s: str, start: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Return (span, end_idx) for the balanced JSON container opened at s[start] using a delimiter stack.
    end_idx > 0: balanced span ends at end_idx; -1: unclosed at EOF; -2: mismatched closing delimiter."""
    stack = [close_ch]
    in_str = False
    esc = False
    for i in range(start + 1, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == "\"":
                in_str = False
        else:
            if ch == "\"":
                in_str = True
            elif ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch == "}" or ch == "]":
                if ch == stack[-1]:
                    stack.pop()
                    if not stack:
                        return s[start:i + 1], i + 1
                elif open_ch == "{" or ch in stack:
                    # Broken outer JSON container with crossed delimiters (e.g. '{"bad": [}], "ok": {"x": 1}}'):
                    # abort scan so we never descend into a nested valid child.
                    return s[start:i + 1], -2
                # Stray "}" inside a "[" span (e.g. '[1}, {"x": 1}]' or 'note [broken} {"answer": 4}'):
                # ignore it and keep scanning for the matching "]". If "]" is found later, the whole
                # broken "[...]" container (including any nested "{...}") is skipped atomically; if "]"
                # is never found before EOF, end_idx == -1 lets prose recovery advance past "[".
    return s[start:], -1


def _scan_balanced(s: str, start: int, open_ch: str, close_ch: str) -> str:
    return _scan_balanced_span(s, start, open_ch, close_ch)[0]


def _looks_like_json_array_start(s: str, start: int) -> bool:
    """True when s[start] == '[' is immediately followed by a JSON value token (not prose)."""
    j = start + 1
    n = len(s)
    while j < n and s[j] in " \t\r\n":
        j += 1
    if j >= n:
        return False
    ch = s[j]
    if ch in '{["-' or ("0" <= ch <= "9"):
        return True
    for kw in ("true", "false", "null"):
        if s.startswith(kw, j):
            k = j + len(kw)
            if k >= n or not (s[k].isalnum() or s[k] == "_"):
                return True
    return False


def _extract_json(text: str, *, allow_array: bool = True) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        first = s.find("\n")
        if first != -1:
            end = s.find("```", first + 1)
            if end != -1:
                s = s[first + 1:end].strip()
    # Scan top-level allowed openers ("{" and, when arrays are permitted, "[") in order of appearance.
    # When a balanced span fails validation (e.g. duplicate key, NaN, invalid syntax), skip past its
    # closing bracket so we never descend into and return a nested child of an invalid outer JSON value.
    # A mismatched closing delimiter (end_idx == -2, e.g. '{"bad": [}], "ok": {"x": 1}}') aborts the
    # scan immediately so a broken outer container cannot be bypassed to a later/nested valid object.
    def _reject(value):
        raise ValueError(f"invalid JSON constant: {value}")

    def _unique_pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    i = 0
    n = len(s)
    last_rbrace = s.rfind("}")
    last_rbracket = s.rfind("]")
    unclosed_tries = 0
    while i < n:
        ch = s[i]
        if ch not in "{[":
            i += 1
            continue
        open_ch, close_ch = ("{", "}") if ch == "{" else ("[", "]")
        if open_ch == "{" and i > last_rbrace:
            break
        if open_ch == "[" and i > last_rbracket:
            # No closing ']' remains in the string: abort if this starts an unclosed JSON array
            # (e.g. '[{"x": 1}' or '[1}, {"x": 1}'), otherwise skip stray prose '[' in O(1).
            if _looks_like_json_array_start(s, i):
                break
            i += 1
            continue
        candidate, end_idx = _scan_balanced_span(s, i, open_ch, close_ch)
        if end_idx == -2:
            break
        if end_idx == -1:
            if open_ch == "[" and _looks_like_json_array_start(s, i):
                break
            unclosed_tries += 1
            if unclosed_tries >= 64:
                break
            i += 1
            continue
        if open_ch == "[" and not allow_array:
            # Skip balanced top-level "[...]" spans (whether prose tags like '[Note]' or
            # invalid/disallowed arrays like '[1}, {"x": 1}]' / '[{"x": 1}]') without descending
            # into objects nested inside them.
            i = end_idx
            continue
        try:
            json.loads(candidate, object_pairs_hook=_unique_pairs, parse_constant=_reject)
        except ValueError:
            i = end_idx
            continue
        return candidate
    # Nothing parsed: fall back to the earliest bracket span (its error surfaces through json.loads / validator).
    obj_i = s.find("{")
    arr_i = s.find("[")
    if obj_i == -1 and arr_i == -1:
        return s
    if arr_i != -1 and (obj_i == -1 or arr_i < obj_i):
        return _scan_balanced(s, arr_i, "[", "]")
    return _scan_balanced(s, obj_i, "{", "}")


def validated_json(text, validator, finish):
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    def constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    if finish != "stop":
        raise StructuredOutputError(f"structured output was incomplete (finish_reason={finish}); increase the output budget")
    allow_array = isinstance(validator, _ObjectOrArray)
    try:
        value = json.loads(_extract_json(text, allow_array=allow_array), object_pairs_hook=pairs, parse_constant=constant)
        canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        raise StructuredOutputError(f"model did not return valid JSON: {exc}") from exc
    try:
        error = next(validator.iter_errors(value), None)
    except Exception as exc:
        raise StructuredOutputError(f"could not validate structured output: {exc}") from exc
    if error is not None:
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        raise StructuredOutputError(f"model output failed the JSON Schema at {path}: {error.message}")
    return canonical


def format_schema(response_format):
    """Schema passed natively to models that accept JSON schema in [MODEL_SETTINGS] (NemoChonk Tekken v15)."""
    if not isinstance(response_format, dict):
        return None
    kind = response_format.get("type")
    if kind == "json_object":
        return {"anyOf": [{"type": "object"}, {"type": "array"}]}
    if kind == "json_schema":
        spec = response_format.get("json_schema")
        schema = spec.get("schema") if isinstance(spec, dict) else None
        return schema if isinstance(schema, dict) else None
    return None
