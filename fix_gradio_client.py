"""
fix_gradio_client.py
────────────────────
One-time script that directly patches the installed gradio_client/utils.py
to fix two bugs that cause crashes with gradio==4.44.0:

BUG 1: get_type() crashes when schema is a bool
BUG 2: additionalProperties bool value passed to _json_schema_to_python_type

Run once: python fix_gradio_client.py
"""

import site
import os

# Find the installed file
for sp in site.getsitepackages():
    candidate = os.path.join(sp, "gradio_client", "utils.py")
    if os.path.isfile(candidate):
        utils_path = candidate
        break
else:
    raise FileNotFoundError("Could not find gradio_client/utils.py")

print(f"Patching: {utils_path}")

with open(utils_path, "r", encoding="utf-8") as f:
    content = f.read()

# ── Backup original ────────────────────────────────────────────────────────
backup_path = utils_path + ".bak"
if not os.path.exists(backup_path):
    with open(backup_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Backup saved: {backup_path}")

# ── PATCH 1: Replace get_type() ────────────────────────────────────────────
old_get_type = '''def get_type(schema: dict):
    if "const" in schema:
        return "const"
    if "enum" in schema:
        return "enum"
    elif "type" in schema:
        return schema["type"]
    elif schema.get("$ref"):
        return "$ref"
    elif schema.get("oneOf"):
        return "oneOf"
    elif schema.get("anyOf"):
        return "anyOf"
    elif schema.get("allOf"):
        return "allOf"
    elif "type" not in schema:
        return {}
    else:
        raise APIInfoParseError(f"Cannot parse type for {schema}")'''

new_get_type = '''def get_type(schema: dict):
    if not isinstance(schema, dict):
        return {}
    if "const" in schema:
        return "const"
    if "enum" in schema:
        return "enum"
    elif "type" in schema:
        return schema["type"]
    elif schema.get("$ref"):
        return "$ref"
    elif schema.get("oneOf"):
        return "oneOf"
    elif schema.get("anyOf"):
        return "anyOf"
    elif schema.get("allOf"):
        return "allOf"
    elif "type" not in schema:
        return {}
    else:
        raise APIInfoParseError(f"Cannot parse type for {schema}")'''

# ── PATCH 2: Replace additionalProperties block ────────────────────────────
old_additional = '''        if "additionalProperties" in schema:
            des += [
                f"str, {_json_schema_to_python_type(schema['additionalProperties'], defs)}"
            ]'''

new_additional = '''        if "additionalProperties" in schema:
            _add = schema["additionalProperties"]
            if isinstance(_add, dict):
                des += [
                    f"str, {_json_schema_to_python_type(_add, defs)}"
                ]
            # if bool (True/False), skip — not a type descriptor'''

# ── PATCH 3: Replace the final else raise with return Any ─────────────────
old_else = '''    else:
        raise APIInfoParseError(f"Cannot parse schema {schema}")'''

new_else = '''    else:
        return "Any"'''

# Apply patches
patched = content

if old_get_type in patched:
    patched = patched.replace(old_get_type, new_get_type)
    print("✅ PATCH 1 applied: get_type() non-dict guard")
else:
    print("⚠️  PATCH 1 not applied — pattern not found (may already be patched)")

if old_additional in patched:
    patched = patched.replace(old_additional, new_additional)
    print("✅ PATCH 2 applied: additionalProperties bool guard")
else:
    print("⚠️  PATCH 2 not applied — pattern not found (may already be patched)")

if old_else in patched:
    patched = patched.replace(old_else, new_else)
    print("✅ PATCH 3 applied: final else returns Any instead of raising")
else:
    print("⚠️  PATCH 3 not applied — pattern not found (may already be patched)")

with open(utils_path, "w", encoding="utf-8") as f:
    f.write(patched)

print(f"\n✅ Patching complete: {utils_path}")
print("You can now run: python app.py")