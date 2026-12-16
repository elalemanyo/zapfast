#!/usr/bin/env python3
"""Writes src/translate/models.rs: the translation models ZapFast may download.

Every model is Helsinki-NLP's OPUS-MT (Apache-2.0) as converted for
CTranslate2 on Hugging Face: by `gaudi`, or by `manancode` (int8) where gaudi's
conversion is missing or lacks its weights. For each pair of languages in LANGUAGES this
takes the direct model when there is one, otherwise the models through English
(`mul-en` for a language with no model into English). Each model is pinned to
the commit its `main` has now, with every file's SHA-256, so the app downloads
exactly what was reviewed here.

A few languages have no OPUS-MT model of their own and are only written,
never detected: VARIANTS names each one's model (Apache-2.0 too), pinned the
same way from the folder of its repository that holds the CTranslate2 export.

Run it again to add a language or move to newer conversions:

    python3 .github/scripts/translation-models.py
"""

import hashlib
import json
import re
import urllib.request
from pathlib import Path

# ISO 639-1 codes lingua tells apart (see `DETECTED` in src/translate.rs).
LANGUAGES = "ar ca de en es eu fr it nl pl pt ru tr uk zh".split()
# Where a pair's conversion is looked for, in order.
SOURCES = [
    "gaudi/opus-mt-{}-{}-ctranslate2",
    "manancode/opus-mt-{}-{}-ctranslate2-android",
]
# Languages only written, by BCP 47 tag: (source, target, repository, folder).
VARIANTS = [
    # Transducens (Universitat d'Alacant): OPUS-MT es-ca fine-tuned to write
    # Valencian as the AVL standard has it ("este", "seua", "tindre").
    ("es", "ca-valencia", "Transducens/opus-mt-es-va", "ct2"),
]
# The files CTranslate2 and its SentencePiece tokenizer read.
FILES = {"config.json", "model.bin", "shared_vocabulary.json", "source.spm", "target.spm"}
# The token a multilingual model's target side wants first, per language.
TARGET_TOKENS = {
    "ar": ["ara"],
    "ca": ["cat"],
    "de": ["deu"],
    "es": ["spa"],
    "eu": ["eus"],
    "fr": ["fra"],
    "it": ["ita"],
    "nl": ["nld"],
    "pl": ["pol"],
    "pt": ["por"],
    "ru": ["rus"],
    "tr": ["tur"],
    "uk": ["ukr"],
    "zh": ["cmn_Hans", "cmn", "zho_Hans", "zho"],
}
OUT = Path(__file__).resolve().parents[2] / "src" / "translate" / "models.rs"


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "translation-models"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def available():
    """Each pair with a complete conversion, and the repository that has it."""
    found = {}
    for pattern in SOURCES:
        owner = pattern.split("/")[0]
        models = json.loads(get(f"https://huggingface.co/api/models?author={owner}&search=opus-mt&limit=5000"))
        regex = re.escape(pattern).replace(re.escape("{}"), "([a-z]+)")
        for model in models:
            match = re.fullmatch(regex, model["id"])
            if not match or match[1] not in LANGUAGES + ["mul"] or match[2] not in LANGUAGES:
                continue
            pair = (match[1], match[2])
            if pair in found:
                continue
            tree = json.loads(get(f"https://huggingface.co/api/models/{model['id']}/tree/main"))
            if FILES <= {entry["path"] for entry in tree}:
                found[pair] = model["id"]
    return found


def needed(pairs):
    want = set()
    for source in LANGUAGES:
        for target in LANGUAGES:
            if source == target:
                continue
            if (source, target) in pairs:
                want.add((source, target))
                continue
            first = None
            if source != "en":
                first = (source, "en") if (source, "en") in pairs else ("mul", "en")
            second = ("en", target) if target != "en" else None
            if second and second not in pairs:
                continue
            want.update(p for p in (first, second) if p)
    return sorted(want)


def describe(repository, target, folder=""):
    """Pins `repository`'s model in `folder`: each file is named by its path
    in the repository, and the app keeps it under its own name."""
    revision = json.loads(get(f"https://huggingface.co/api/models/{repository}"))["sha"]
    tree_url = f"https://huggingface.co/api/models/{repository}/tree/{revision}"
    tree = json.loads(get(f"{tree_url}/{folder}" if folder else tree_url))
    files, size, vocabulary = [], 0, None
    for entry in tree:
        name = entry["path"]
        if entry["type"] != "file" or name.rsplit("/", 1)[-1] not in FILES:
            continue
        lfs = entry.get("lfs")
        url = f"https://huggingface.co/{repository}/resolve/{revision}/{name}"
        if lfs and "vocab" not in name:
            sha256 = lfs["oid"]
        else:
            data = get(url)
            sha256 = hashlib.sha256(data).hexdigest()
            if "vocab" in name:
                vocabulary = (vocabulary or "") + data.decode("utf-8", "replace")
        files.append((name, sha256))
        size += entry.get("lfs", {}).get("size") or entry.get("size", 0)
    if {name.rsplit("/", 1)[-1] for name, _ in files} != FILES:
        raise SystemExit(f"{repository} lacks some of {sorted(FILES)} in '{folder}'")
    token = None
    tokens = set(re.findall(r">>([A-Za-z_]+)<<", vocabulary or ""))
    if len(tokens) > 1:
        token = next((t for t in TARGET_TOKENS.get(target, []) if t in tokens), None)
        if token is None:
            raise SystemExit(f"{repository} wants a target token, and none for {target}: {sorted(tokens)[:20]}")
    return repository, revision, sorted(files), size, token


def main():
    pairs = available()
    rows = []
    for source, target in needed(pairs):
        print(f"{source}-{target}")
        rows.append((source, target, *describe(pairs[(source, target)], target)))
    for source, target, repository, folder in VARIANTS:
        print(f"{source}-{target}")
        rows.append((source, target, *describe(repository, target, folder)))
    lines = [
        "// Written by .github/scripts/translation-models.py; do not edit.",
        "",
        "use super::Model;",
        "",
        "pub const MODELS: &[Model] = &[",
    ]
    for source, target, repository, revision, files, size, token in rows:
        lines.append("    Model {")
        lines.append(f'        source: "{source}",')
        lines.append(f'        target: "{target}",')
        lines.append(f'        repository: "{repository}",')
        lines.append(f'        revision: "{revision}",')
        lines.append(f"        size: {size},")
        lines.append(f"        target_token: {f'Some(\"{token}\")' if token else 'None'},")
        lines.append("        files: &[")
        for name, sha256 in files:
            lines.append(f'            ("{name}", "{sha256}"),')
        lines.append("        ],")
        lines.append("    },")
    lines.append("];")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} models, {sum(r[5] for r in rows) / 1e9:.1f} GB in all")


if __name__ == "__main__":
    main()
