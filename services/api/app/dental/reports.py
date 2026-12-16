import re
from io import BytesIO
from typing import Literal

from pydantic import BaseModel
from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_PAGES = 12
CONDITIONS = (
    r"caries|cavit(?:y|ies)|plaque|gum recession|missing (?:tooth|teeth)|gum inflammation|"
    r"calculus|tartar|gingivitis|periodontitis|discolou?ration|tooth wear|fracture"
)
FINDING = re.compile(
    rf"^(?:[\u25cf\u2022]\s*)?((?:{CONDITIONS})(?:\s*[\u00b7\u2022:\-]\s*(?:left side|right side|upper|lower|"
    r"front|back|medium|higher|low|moderate|high|initial|advanced))?)\s*$", re.IGNORECASE,
)
RISK = re.compile(r"\boverall risk\s*[:\-\u2013\u2014]?\s*(high|moderate|low)\b", re.IGNORECASE)
TIMING = re.compile(
    r"^When to see a dentist:\s*(Routine check-up in \d+(?:\s+to\s+\d+)? months?|"
    r"Schedule a visit within (?:a few|\d+) (?:days|weeks|months))\s*$", re.IGNORECASE,
)


class Finding(BaseModel):
    page: int
    section: str
    text: str


class Report(BaseModel):
    id: str
    pages: int
    findings: list[Finding]
    provenance: Literal["pdf_report"] = "pdf_report"


class ReportError(ValueError):
    pass


def extract_report(data: bytes, report_id: str) -> Report:
    if not data.startswith(b"%PDF-"):
        raise ReportError("Choose a PDF report.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ReportError("Choose an unlocked PDF report.")
        if not 1 <= len(reader.pages) <= MAX_PAGES:
            raise ReportError(f"Choose a PDF with 1 to {MAX_PAGES} pages.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except (PdfReadError, ValueError, TypeError, KeyError, OSError, RecursionError) as exc:
        if isinstance(exc, ReportError):
            raise
        raise ReportError("This PDF could not be read.") from exc
    if not any(page.strip() for page in pages):
        raise ReportError("This PDF has no readable text. Scanned PDFs are unsupported.")

    findings: list[Finding] = []
    finding_section = False
    for page_number, page in enumerate(pages, 1):
        text = [" ".join(line.split()) for line in page.splitlines() if line.strip()]
        page_findings: dict[tuple[str, str], Finding] = {}
        for line in text:
            if line.lower() in {"findings", "what we spotted", "tooth findings"}:
                finding_section = True
            elif line.lower() in {"potential actions", "summary", "treatment options",
                                  "if you see a dentist", "your plan", "home care tips"}:
                finding_section = False
            finding = FINDING.fullmatch(line) if finding_section else None
            timing = TIMING.fullmatch(line)
            risk = RISK.match(line)
            if finding:
                section, quote = "Findings", finding[1]
            elif timing:
                section, quote = "Visit timing", timing[0]
            elif risk:
                section, quote = "Overall risk", risk[0]
            else:
                continue
            page_findings[(section, quote.casefold())] = Finding(
                page=page_number, section=section, text=quote,
            )
        findings.extend(page_findings.values())
    if not findings:
        raise ReportError("No supported dental findings were found in this PDF.")
    return Report(id=report_id, pages=len(pages), findings=findings[:36])
