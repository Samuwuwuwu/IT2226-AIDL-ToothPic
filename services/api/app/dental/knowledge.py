import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from ..settings import ROOT

CATEGORIES = {
    "OralHealthEducation": "education", "Dental Cost Info": "affordability",
    "ProductRecommendation": "products", "ReferralTreatment": "treatment",
    "SampleReportInterpretation": "report_education",
}
STOP_WORDS = {
    "a", "an", "and", "are", "can", "do", "does", "for", "i", "in", "is", "it", "me", "my",
    "of", "on", "or", "should", "that", "the", "to", "was", "what", "when", "where", "which",
    "why", "with", "you", "your",
}


class Chunk(BaseModel):
    id: str
    source: str
    section: str
    category: str
    text: str
    content_hash: str
    authority: str = ""
    reviewed: str = ""
    keywords: str = ""
    example_queries: str = ""


def ingest(folder: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if path.suffix.lower() not in {".md", ".txt"} or path.stem not in CATEGORIES:
            continue
        document = path.read_text(encoding="utf-8-sig")
        marked = re.findall(r"^--- CHUNK \d+ ---\n(.*?)^--- END CHUNK \d+ ---", document,
                            re.MULTILINE | re.DOTALL)
        entries = marked or re.split(r"^-{12,}\s*$", document, flags=re.MULTILINE)
        duplicates: Counter[str] = Counter()
        for entry in entries:
            title = re.search(r"^\[TOPIC\]\s+(.+)$" if marked else r"^# (.+)$", entry, re.MULTILINE)
            if not title:
                continue
            section = title[1].strip()
            existing_id = re.search(r"^\[CHUNK ID\]\s+(\S+)", entry, re.MULTILINE)
            base = slug(path.stem) + ":" + slug(section)
            duplicates[base] += 1
            suffix = f"-{duplicates[base]}" if duplicates[base] > 1 else ""
            queries = re.findall(r'^\s*-\s+"?([^"\n]+\?)"?\s*$', entry, re.MULTILINE)
            body = entry.strip()
            chunks.append(Chunk(
                id=existing_id[1] if existing_id else base + suffix,
                source=path.name, section=section, category=CATEGORIES[path.stem], text=body,
                content_hash=hashlib.sha256(body.encode()).hexdigest(),
                authority=metadata(document, "Source Authority:"),
                reviewed=metadata(document, "Last Reviewed:"),
                keywords=metadata(entry, "[KEYWORDS]"), example_queries="\n".join(queries),
            ))
    ids = {chunk.id for chunk in chunks}
    if len(ids) != len(chunks):
        raise ValueError("Knowledge chunks have duplicate IDs. Import only one copy of each file.")
    return chunks


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def metadata(text: str, name: str) -> str:
    match = re.search(rf"^{re.escape(name)}[ \t]*(.*)$", text, re.MULTILINE)
    return match[1].strip() if match else ""


def terms(text: str) -> list[str]:
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP_WORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int

    def excerpt(self, query: str, limit: int = 2500) -> str:
        if len(self.chunk.text) <= limit:
            return self.chunk.text
        keywords = set(terms(query))
        paragraphs = re.split(r"\n\s*\n", self.chunk.text)
        ranked = sorted(enumerate(paragraphs), key=lambda item: (
            -len(keywords.intersection(terms(item[1]))), item[0]))
        chosen = []
        remaining = limit
        separator = "\n\n[...]\n\n"
        for index, paragraph in ranked:
            if remaining < 120:
                break
            fragment = paragraph[:remaining - 10]
            if len(fragment) < len(paragraph):
                fragment = fragment.rsplit(" ", 1)[0] + " ..."
            chosen.append((index, fragment))
            remaining -= len(fragment) + len(separator)
        return separator.join(part for _, part in sorted(chosen))


class KnowledgeIndex:
    def __init__(self, chunks: list[Chunk], strategy: str = "lexical", model: str = ""):
        self.chunks = chunks
        self.strategy = strategy
        self.words = [Counter(terms(f"{c.section} {c.section} {c.keywords} {c.text}"))
                      for c in chunks]
        self.lengths = [sum(words.values()) for words in self.words]
        frequencies = Counter(term for words in self.words for term in words)
        count = len(self.words)
        self.average = sum(self.lengths) / count if count else 1
        self.idf = {word: math.log1p((count - frequency + .5) / (frequency + .5))
                    for word, frequency in frequencies.items()}
        if strategy in {"dense", "hybrid"}:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError("Install services/api[dense] for dense or hybrid retrieval.") from exc
            self.encoder = TextEmbedding(model_name=model, providers=["CPUExecutionProvider"],
                                         cache_dir=str(ROOT / ".dev" / "embeddings"))
            # Embed titles and existing query metadata before the body so they survive truncation.
            passages = [f"{c.section}\n{c.keywords}\n{c.example_queries}\n{c.text}" for c in chunks]
            self.vectors = list(self.encoder.passage_embed(passages)) if passages else []

    def search(self, query: str, k: int, categories: set[str] | None = None) -> list[Hit]:
        query_words = set(terms(query))
        allowed = [i for i, chunk in enumerate(self.chunks)
                   if categories is None or chunk.category in categories]
        if not query_words or not allowed:
            return []
        if self.strategy in {"lexical", "hybrid"}:
            lexical = self._lexical(query_words, allowed)
        if self.strategy in {"dense", "hybrid"}:
            vector = next(iter(self.encoder.query_embed(query)))
            dense = sorted(((i, float(self.vectors[i] @ vector)) for i in allowed),
                           key=lambda item: (-item[1], item[0]))
        if self.strategy == "hybrid":
            fused: dict[int, float] = {}
            for ranking in (lexical[:20], dense[:20]):
                for rank, (index, _) in enumerate(ranking, 1):
                    fused[index] = fused.get(index, 0) + 1 / (60 + rank)
            ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
        else:
            ranked = lexical if self.strategy == "lexical" else dense
        return [Hit(self.chunks[i], score, rank)
                for rank, (i, score) in enumerate(ranked[:k], 1)]

    def _lexical(self, query: set[str], allowed: list[int]) -> list[tuple[int, float]]:
        scores = []
        for index in allowed:
            words = self.words[index]
            normalizer = 1.5 * (.25 + .75 * self.lengths[index] / self.average)
            score = sum(self.idf[word] * words[word] * 2.5 / (words[word] + normalizer)
                        for word in sorted(query.intersection(words)))
            if score > 0:
                scores.append((index, score))
        return sorted(scores, key=lambda item: (-item[1], item[0]))
