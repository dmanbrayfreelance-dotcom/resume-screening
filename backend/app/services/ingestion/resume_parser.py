import io
import logging
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from pydantic import BaseModel

logger = logging.getLogger("app.services.ingestion.resume_parser")

MIN_PDF_TEXT_LEN_BEFORE_OCR = 50


class ParsedContactInfo(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    linkedin_url: Optional[str] = None
    github_url: Optional[str] = None
    portfolio_url: Optional[str] = None


class ResumeSections(BaseModel):
    summary: str = ""
    skills: str = ""
    experience_projects: str = ""
    education: str = ""
    certifications: str = ""
    other: str = ""


class ParsedResume(BaseModel):
    contact_info: ParsedContactInfo
    sections: ResumeSections
    raw_text: str
    file_type: str
    extraction_method: str = "unknown"
    ocr_used: bool = False
    anonymized_text: Optional[str] = None


# Common Section Heading Regexes
HEADING_PATTERNS = {
    "summary": re.compile(
        r"^(?:professional\s+)?(?:summary|profile|about\s+me|objective|overview)\b",
        re.IGNORECASE,
    ),
    "skills": re.compile(
        r"^(?:technical\s+|core\s+)?(?:skills|competencies|technologies|tools\s+&\s+technologies|tech\s+stack)\b",
        re.IGNORECASE,
    ),
    "experience_projects": re.compile(
        r"^(?:work\s+|professional\s+)?(?:experience|employment(?:\s+history)?|work\s+history|projects|key\s+projects)\b",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"^(?:education|academic\s+background|qualifications|academic\s+history)\b",
        re.IGNORECASE,
    ),
    "certifications": re.compile(
        r"^(?:certifications|licenses|courses|awards|achievements)\b",
        re.IGNORECASE,
    ),
}

EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_REGEX = re.compile(
    r"(?:(?:\+?\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}|\b\d{10}\b)"
)
LINKEDIN_REGEX = re.compile(
    r"(?:https?:\/\/)?(?:www\.)?linkedin\.com\/(?:in|profile)\/[A-Za-z0-9_-]+",
    re.IGNORECASE,
)
GITHUB_REGEX = re.compile(
    r"(?:https?:\/\/)?(?:www\.)?github\.com\/[A-Za-z0-9_-]+",
    re.IGNORECASE,
)
PORTFOLIO_REGEX = re.compile(
    r"(?:https?:\/\/)?(?:www\.)?[A-Za-z0-9_-]+\.(?:dev|me|io|portfolio|com)\b",
    re.IGNORECASE,
)
LOCATION_REGEX = re.compile(
    r"\b([A-Z][a-zA-Z .\t-]+,[ \t]*(?:[A-Z]{2}|[A-Z][a-zA-Z \t]+))\b"
)


class ResumeParserService:
    """
    Parses PDF (PyPDF2 primary, pdfminer.six fallback, PyMuPDF last fallback, plus
    pdf2image + pytesseract OCR when text < 50 chars), DOCX, and TXT resumes into
    structured sections, extracts contact info, and enables PII anonymization.
    """

    def parse(
        self,
        file_input: Union[str, Path, bytes],
        filename: Optional[str] = None,
    ) -> ParsedResume:
        """Main entry point to parse a resume from a file path or raw bytes."""
        raw_text, detected_type, method, ocr_used = self._extract_raw_text(file_input, filename)
        cleaned_text = self._clean_text(raw_text)

        contact_info = self._extract_contact_info(cleaned_text)
        sections = self._segment_sections(cleaned_text)
        anonymized = self.anonymize_text(cleaned_text, contact_info)

        return ParsedResume(
            contact_info=contact_info,
            sections=sections,
            raw_text=cleaned_text,
            file_type=detected_type,
            extraction_method=method,
            ocr_used=ocr_used,
            anonymized_text=anonymized,
        )

    def _extract_raw_text(
        self,
        file_input: Union[str, Path, bytes],
        filename: Optional[str] = None,
    ) -> Tuple[str, str, str, bool]:
        """Extract text across supported formats: PDF, DOCX, TXT, MD."""
        if isinstance(file_input, (str, Path)):
            path = Path(file_input)
            filename = filename or path.name
            with open(path, "rb") as f:
                content = f.read()
        else:
            content = file_input
            filename = filename or "resume.txt"

        ext = Path(filename).suffix.lower()

        if ext == ".pdf":
            text, method, ocr_used = self._extract_pdf(content)
            return text, "pdf", method, ocr_used
        elif ext in [".docx", ".doc"]:
            text = self._extract_docx(content)
            return text, "docx", "python_docx", False
        else:
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                text = content.decode("latin-1", errors="replace")
            return text, "txt", "plaintext", False

    def _extract_pdf(self, content: bytes) -> Tuple[str, str, bool]:
        """
        Extracts PDF text using:
        1. PyPDF2 (primary, matching abstract)
        2. pdfminer.six (fallback)
        3. PyMuPDF / fitz (last text-layer fallback)
        4. OCR via pdf2image + pytesseract if extracted text < 50 chars.
        """
        best_text = ""
        method = "none"

        # 1. Primary: PyPDF2
        try:
            import PyPDF2

            reader = PyPDF2.PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
            if len(text) > len(best_text):
                best_text = text
                method = "pypdf2"
        except Exception as exc:
            logger.debug(f"PyPDF2 extraction failed ({exc}); trying pdfminer.six.")

        # 2. Fallback: pdfminer.six (if < 50 chars extracted)
        if len(best_text) < MIN_PDF_TEXT_LEN_BEFORE_OCR:
            try:
                from pdfminer.high_level import extract_text as pdfminer_extract_text

                text = (pdfminer_extract_text(io.BytesIO(content)) or "").strip()
                if len(text) > len(best_text):
                    best_text = text
                    method = "pdfminer"
            except Exception as exc:
                logger.debug(f"pdfminer.six extraction failed ({exc}); trying PyMuPDF.")

        # 3. Last text-layer fallback: PyMuPDF (fitz)
        if len(best_text) < MIN_PDF_TEXT_LEN_BEFORE_OCR:
            try:
                import fitz

                doc = fitz.open(stream=content, filetype="pdf")
                text = "\n".join(page.get_text() for page in doc).strip()
                if len(text) > len(best_text):
                    best_text = text
                    method = "pymupdf"
            except Exception as exc:
                logger.debug(f"PyMuPDF extraction failed ({exc}).")

        # 4. OCR fallback if scanned PDF (< 50 chars of selectable text)
        if len(best_text) < MIN_PDF_TEXT_LEN_BEFORE_OCR:
            ocr_text = self._extract_pdf_via_ocr(content)
            if ocr_text and len(ocr_text.strip()) > len(best_text):
                return ocr_text.strip(), "ocr_pytesseract", True

        return best_text, method, False

    def _extract_pdf_via_ocr(self, content: bytes) -> str:
        """Runs pdf2image + pytesseract OCR on scanned PDFs."""
        try:
            import pytesseract
            from pdf2image import convert_from_bytes

            images = convert_from_bytes(content)
            page_texts = [pytesseract.image_to_string(img) for img in images]
            return "\n".join(page_texts).strip()
        except Exception as exc:
            logger.warning(
                f"Scanned PDF detected (<{MIN_PDF_TEXT_LEN_BEFORE_OCR} chars), "
                f"but OCR via pdf2image/pytesseract failed ({exc}). "
                "See docs/OCR_WINDOWS_SETUP.md for Tesseract & Poppler setup."
            )
            return ""

    def _extract_docx(self, content: bytes) -> str:
        """Attempts python-docx, falling back to XML zip extraction."""
        try:
            import docx

            doc = docx.Document(io.BytesIO(content))
            paragraphs = [p.text for p in doc.paragraphs if p.text]
            tables = []
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        tables.append(row_text)
            return "\n".join(paragraphs + tables)
        except Exception:
            pass

        try:
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                xml_content = z.read("word/document.xml")
                root = ET.fromstring(xml_content)
                texts = []
                for node in root.iter():
                    if node.tag.endswith("t") and node.text:
                        texts.append(node.text)
                return " ".join(texts)
        except Exception:
            return content.decode("utf-8", errors="replace")

    def _clean_text(self, text: str) -> str:
        """Removes control chars, normalizes non-breaking spaces, and unifies linefeeds."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\u00a0", " ").replace("\u200b", "")
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
        return "\n".join(lines).strip()

    def _extract_contact_info(self, text: str) -> ParsedContactInfo:
        """Extracts PII fields: name, email, phone, location, LinkedIn, GitHub, portfolio."""
        lines = [line.strip() for line in text.split("\n") if line.strip()]

        emails = EMAIL_REGEX.findall(text)
        email = emails[0] if emails else None

        phones = PHONE_REGEX.findall(text)
        phone = None
        for p in phones:
            cleaned_p = re.sub(r"[^\d+]", "", p)
            if 7 <= len(cleaned_p) <= 15:
                phone = p.strip()
                break

        linkedin_matches = LINKEDIN_REGEX.findall(text)
        linkedin = linkedin_matches[0] if linkedin_matches else None

        github_matches = GITHUB_REGEX.findall(text)
        github = github_matches[0] if github_matches else None

        portfolio = None
        portfolio_candidates = PORTFOLIO_REGEX.findall(text)
        for url in portfolio_candidates:
            if "linkedin.com" not in url and "github.com" not in url and (email and email not in url):
                portfolio = url
                break

        name = None
        for line in lines[:4]:
            if line and not EMAIL_REGEX.search(line) and not PHONE_REGEX.search(line):
                cleaned_line = re.sub(r"[\(\)\|•,]", "", line).strip()
                words = cleaned_line.split()
                if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w.isalpha()):
                    name = " ".join(words)
                    break

        location = None
        loc_match = LOCATION_REGEX.search(text[:600])
        if loc_match:
            location = loc_match.group(1).strip()

        return ParsedContactInfo(
            name=name,
            email=email,
            phone=phone,
            location=location,
            linkedin_url=linkedin,
            github_url=github,
            portfolio_url=portfolio,
        )

    def _segment_sections(self, text: str) -> ResumeSections:
        """Segments resume into summary, skills, experience_projects, education, certifications."""
        lines = text.split("\n")
        sections_data: Dict[str, List[str]] = {
            "summary": [],
            "skills": [],
            "experience_projects": [],
            "education": [],
            "certifications": [],
            "other": [],
        }

        current_section = "other"

        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue

            is_header = False
            if len(line_str.split()) <= 5:
                for sec_key, pattern in HEADING_PATTERNS.items():
                    if pattern.match(line_str):
                        current_section = sec_key
                        is_header = True
                        break

            if not is_header:
                sections_data[current_section].append(line_str)

        return ResumeSections(
            summary="\n".join(sections_data["summary"]).strip(),
            skills="\n".join(sections_data["skills"]).strip(),
            experience_projects="\n".join(sections_data["experience_projects"]).strip(),
            education="\n".join(sections_data["education"]).strip(),
            certifications="\n".join(sections_data["certifications"]).strip(),
            other="\n".join(sections_data["other"]).strip(),
        )

    def anonymize_text(self, text: str, contact_info: ParsedContactInfo) -> str:
        """
        Redacts personally identifiable information (PII) to produce an anonymized view
        for bias-free candidate evaluation.
        """
        sanitized = text

        if contact_info.email:
            sanitized = sanitized.replace(contact_info.email, "[EMAIL_REDACTED]")
        sanitized = EMAIL_REGEX.sub("[EMAIL_REDACTED]", sanitized)

        if contact_info.phone:
            sanitized = sanitized.replace(contact_info.phone, "[PHONE_REDACTED]")
        sanitized = PHONE_REGEX.sub("[PHONE_REDACTED]", sanitized)

        if contact_info.linkedin_url:
            sanitized = sanitized.replace(contact_info.linkedin_url, "[LINKEDIN_REDACTED]")
        sanitized = LINKEDIN_REGEX.sub("[LINKEDIN_REDACTED]", sanitized)

        if contact_info.github_url:
            sanitized = sanitized.replace(contact_info.github_url, "[GITHUB_REDACTED]")
        sanitized = GITHUB_REGEX.sub("[GITHUB_REDACTED]", sanitized)

        if contact_info.location:
            sanitized = sanitized.replace(contact_info.location, "[LOCATION_REDACTED]")

        if contact_info.name:
            sanitized = re.sub(
                re.escape(contact_info.name), "[CANDIDATE_NAME]", sanitized, flags=re.IGNORECASE
            )
            for part in contact_info.name.split():
                if len(part) > 2:
                    sanitized = re.sub(
                        rf"\b{re.escape(part)}\b", "[NAME_PART]", sanitized, flags=re.IGNORECASE
                    )

        return sanitized


resume_parser = ResumeParserService()
