"""
Format and Encoding Detector for DataInsight AI Ingestion Engine.
Sniffs file signatures (magic bytes, headers, JSON tokens) and encodings
to identify the format safely without trusting client-provided MIME headers.
"""

import os
import json
import zipfile
from typing import Tuple, Optional, List, Dict, Any
from pathlib import Path
import charset_normalizer

from src.services.ingestion.schemas import IngestionFormat


class FormatDetector:
    """Safely determines dataset format, encoding, and delimiter from raw bytes."""

    @staticmethod
    def detect_encoding(sample_bytes: bytes) -> Tuple[str, float]:
        """
        Uses charset_normalizer on sample bytes to detect encoding.
        Defaults to 'utf-8' with high confidence for pure ASCII/UTF-8.
        """
        if not sample_bytes:
            return "utf-8", 1.0

        # Fast path for valid utf-8 / ascii
        try:
            sample_bytes.decode("utf-8")
            return "utf-8", 1.0
        except UnicodeDecodeError:
            pass

        try:
            results = charset_normalizer.from_bytes(sample_bytes)
            best_match = results.best()
            if best_match:
                return best_match.encoding, round(float(best_match.coherence), 2)
        except Exception:
            pass

        # Fallback to latin-1
        try:
            sample_bytes.decode("latin1")
            return "latin1", 0.70
        except Exception:
            return "utf-8", 0.50

    @classmethod
    def detect_format(
        cls,
        file_path: str,
        sample_size: int = 65536,
        filename_hint: Optional[str] = None
    ) -> Tuple[IngestionFormat, float, str, Dict[str, Any]]:
        """
        Detects IngestionFormat from magic bytes, structure inspection, and filename hints.
        Returns:
            (format, confidence, encoding, metadata)
        """
        metadata: Dict[str, Any] = {}
        if not os.path.exists(file_path):
            return IngestionFormat.UNKNOWN, 0.0, "utf-8", {"error": "File not found"}

        ext = ""
        if filename_hint:
            ext = Path(filename_hint).suffix.lower()
        elif file_path:
            ext = Path(file_path).suffix.lower()

        file_size = os.path.getsize(file_path)
        if file_size == 0:
            if ext == ".csv":
                return IngestionFormat.CSV, 1.0, "utf-8", {"is_empty": True}
            elif ext == ".tsv":
                return IngestionFormat.TSV, 1.0, "utf-8", {"is_empty": True}
            elif ext == ".xlsx":
                return IngestionFormat.XLSX, 1.0, "binary", {"is_empty": True}
            elif ext == ".parquet":
                return IngestionFormat.PARQUET, 1.0, "binary", {"is_empty": True}
            elif ext == ".json":
                return IngestionFormat.JSON, 1.0, "utf-8", {"is_empty": True}
            elif ext in (".jsonl", ".ndjson"):
                return IngestionFormat.JSONL, 1.0, "utf-8", {"is_empty": True}
            elif ext == ".xls":
                return IngestionFormat.UNKNOWN, 0.0, "binary", {
                    "unsupported_format": "XLS_LEGACY",
                    "reason": "Legacy Excel .xls binary format is not supported. Please convert to .xlsx (OpenXML format) or CSV."
                }
            return IngestionFormat.UNKNOWN, 1.0, "utf-8", {"is_empty": True}

        # Read prefix sample bytes
        with open(file_path, "rb") as f:
            header_bytes = f.read(min(sample_size, file_size))

        # 0. Check legacy Excel .xls OLE Compound File signature (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") or .xls extension
        if header_bytes.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") or ext == ".xls":
            return IngestionFormat.UNKNOWN, 0.0, "binary", {
                "unsupported_format": "XLS_LEGACY",
                "reason": "Legacy Excel .xls binary format is not supported. Please convert to .xlsx (OpenXML format) or CSV."
            }

        # 1. Parquet Magic Bytes Check: starts with b'PAR1' or ends with b'PAR1'
        if header_bytes.startswith(b"PAR1") or (file_size >= 4 and header_bytes[-4:] == b"PAR1"):
            return IngestionFormat.PARQUET, 1.0, "binary", {"magic_bytes": "PAR1"}

        # 2. XLSX Zip Archive Check: starts with PK\x03\x04
        if header_bytes.startswith(b"PK\x03\x04"):
            return IngestionFormat.XLSX, 1.0, "binary", {"magic_bytes": "PK\x03\x04"}

        # 3. Check for arbitrary binary content (e.g. ELF, EXE, null bytes without text)
        if b"\x00" in header_bytes[:512] or header_bytes.startswith(b"\x7fELF") or header_bytes.startswith(b"MZ"):
            return IngestionFormat.UNKNOWN, 0.0, "binary", {"is_binary": True}

        # 4. JSONL extension check
        if ext in (".jsonl", ".ndjson"):
            return IngestionFormat.JSONL, 0.95, "utf-8", {}

        # 5. Detect text encoding
        encoding, enc_confidence = cls.detect_encoding(header_bytes)
        metadata["detected_encoding"] = encoding
        metadata["encoding_confidence"] = enc_confidence

        try:
            text_sample = header_bytes.decode(encoding, errors="replace").strip()
        except Exception:
            text_sample = header_bytes.decode("latin1", errors="replace").strip()

        if not text_sample:
            return IngestionFormat.UNKNOWN, 0.5, encoding, metadata

        # 6. JSON / JSONL Detection
        first_char = text_sample[0] if text_sample else ""
        if ext == ".json" or first_char in ("[", "{"):
            # Check if JSON
            if file_size <= sample_size:
                try:
                    parsed = json.loads(text_sample)
                    if isinstance(parsed, list):
                        return IngestionFormat.JSON, 1.0, encoding, {"json_type": "array"}
                    elif isinstance(parsed, dict):
                        return IngestionFormat.JSON, 1.0, encoding, {"json_type": "object"}
                except Exception:
                    pass
            if ext == ".json":
                return IngestionFormat.JSON, 0.90, encoding, {}

        # Check JSONL explicitly across lines
        lines = [line.strip() for line in text_sample.splitlines() if line.strip()]
        if len(lines) >= 2 and ext not in (".csv", ".tsv"):
            valid_json_lines = 0
            for l in lines[:5]:
                try:
                    obj = json.loads(l)
                    if isinstance(obj, dict):
                        valid_json_lines += 1
                except Exception:
                    break
            if valid_json_lines >= 2:
                return IngestionFormat.JSONL, 0.95, encoding, {"valid_jsonl_lines_sampled": valid_json_lines}

        # 7. Delimited Text (CSV vs TSV)
        delimiters = [",", "\t", ";", "|"]
        delimiter_counts: Dict[str, List[int]] = {d: [] for d in delimiters}
        sample_lines = lines[:10]

        for l in sample_lines:
            for d in delimiters:
                delimiter_counts[d].append(l.count(d))

        best_delim = ","
        best_score = -1.0

        for d, counts in delimiter_counts.items():
            if not counts or max(counts) == 0:
                continue
            if len(set(counts)) == 1 and counts[0] > 0:
                score = counts[0] * 2.0
            else:
                score = sum(counts) / len(counts)
            
            if score > best_score:
                best_score = score
                best_delim = d

        metadata["sniffed_delimiter"] = best_delim

        if ext == ".tsv" or best_delim == "\t":
            return IngestionFormat.TSV, 0.90 if best_delim == "\t" else 0.70, encoding, metadata

        if ext == ".csv" or best_delim == ",":
            return IngestionFormat.CSV, 0.90 if best_delim == "," else 0.70, encoding, metadata

        # Default fallback to CSV if text has commas, semicolons or lines
        if len(sample_lines) > 0:
            return IngestionFormat.CSV, 0.60, encoding, metadata

        return IngestionFormat.UNKNOWN, 0.0, encoding, metadata
