"""Validate the plugin: SKILL.md frontmatter, plugin.json, and related_skills cross-links.

    python scripts/validate.py     (run from the plugin root)
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
errors = []


def frontmatter(path):
    text = open(path, encoding="utf-8").read()
    m = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if not m:
        return None
    return yaml.safe_load(m.group(1))


def main():
    # plugin.json
    try:
        json.load(open(os.path.join(ROOT, ".claude-plugin", "plugin.json")))
    except Exception as e:
        errors.append(f"plugin.json invalid: {e}")

    # marketplace.json (so `/plugin marketplace add` + `/plugin install` resolve)
    mp_path = os.path.join(ROOT, ".claude-plugin", "marketplace.json")
    if os.path.exists(mp_path):
        try:
            mp = json.load(open(mp_path))
            if not mp.get("name"):
                errors.append("marketplace.json: missing name")
            if not mp.get("plugins"):
                errors.append("marketplace.json: missing plugins[]")
        except Exception as e:
            errors.append(f"marketplace.json invalid: {e}")

    skills = {}
    for skill_md in sorted(glob.glob(os.path.join(ROOT, "skills", "*", "SKILL.md"))):
        fm = frontmatter(skill_md)
        rel = os.path.relpath(skill_md, ROOT)
        if not fm:
            errors.append(f"{rel}: missing/invalid YAML frontmatter")
            continue
        name = fm.get("name", "")
        desc = fm.get("description", "")
        if not re.fullmatch(r"[a-z0-9-]+", name or ""):
            errors.append(f"{rel}: name {name!r} must be lowercase-hyphen")
        if not desc:
            errors.append(f"{rel}: missing description")
        if len(desc) > 1024:
            errors.append(f"{rel}: description {len(desc)} chars > 1024")
        skills[name] = fm

    for name, fm in skills.items():
        for rel in (fm.get("metadata", {}) or {}).get("related_skills", []) or []:
            if rel not in skills:
                errors.append(f"{name}: related_skills -> {rel!r} does not resolve")

    print(f"skills found: {sorted(skills)}")
    if errors:
        print("\nFAIL:"); [print("  -", e) for e in errors]; sys.exit(1)
    print(f"OK - {len(skills)} skills, frontmatter + plugin.json + cross-links valid")


if __name__ == "__main__":
    main()
