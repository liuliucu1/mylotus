"""
WikiText helpers for lm-eval TaskManager (include_path = this directory).

WikiText-2-raw-v1 uses column "text"; EleutherAI/wikitext_document_level uses "page".
The stock lm_eval preprocess only reads "page", which breaks raw-v1 offline data.
"""

from __future__ import annotations

import re


def _raw_wiki_field(doc) -> str:
    if not isinstance(doc, dict):
        return str(doc) if doc is not None else ""
    t = doc.get("text")
    if t is not None and str(t).strip() != "":
        return str(t)
    p = doc.get("page")
    if p is not None:
        return str(p)
    return ""


def drop_empty_wiki_docs(dataset):
    """Remove blank lines / empty records so loglikelihood_rolling never sees NLL = -inf."""

    def _non_empty(doc) -> bool:
        return str(_raw_wiki_field(doc)).strip() != ""

    return dataset.filter(_non_empty)


def wikitext_detokenizer(doc):
    string = _raw_wiki_field(doc)
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    string = string.replace(" @-@ ", "-")
    string = string.replace(" @,@ ", ",")
    string = string.replace(" @.@ ", ".")
    string = string.replace(" : ", ": ")
    string = string.replace(" ; ", "; ")
    string = string.replace(" . ", ". ")
    string = string.replace(" ! ", "! ")
    string = string.replace(" ? ", "? ")
    string = string.replace(" , ", ", ")
    string = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", string)
    string = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", string)
    string = re.sub(r"{\s*([^}]*?)\s*}", r"{\1}", string)
    string = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', string)
    string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
    string = string.replace("= = = =", "====")
    string = string.replace("= = =", "===")
    string = string.replace("= =", "==")
    string = string.replace(" " + chr(176) + " ", chr(176))
    string = string.replace(" \n", "\n")
    string = string.replace("\n ", "\n")
    string = string.replace(" N ", " 1 ")
    string = string.replace(" 's", "'s")
    return string


def process_results(doc, results):
    (loglikelihood,) = results
    raw = _raw_wiki_field(doc)
    _words = max(1, len(re.split(r"\s+", raw)))
    _bytes = max(1, len(raw.encode("utf-8")))
    return {
        "word_perplexity": (loglikelihood, _words),
        "byte_perplexity": (loglikelihood, _bytes),
        "bits_per_byte": (loglikelihood, _bytes),
    }
