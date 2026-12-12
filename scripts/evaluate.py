"""Evaluate the RAG pipeline on the reference invoice (data/sample_invoice.pdf).

Each answer passes if it contains the expected value (case-insensitive).
The last case asks for something that is NOT on the invoice, to check the
model refuses instead of hallucinating.

    python -m scripts.evaluate

Requires OPENAI_API_KEY (environment variable or .env file). Exits 1 if any case fails.
"""

import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from src.invoice_generator import generate_sample_invoice
from src.invoice_processor import NOT_FOUND_ANSWER, InvoiceProcessor

SAMPLE_PDF = Path("data/sample_invoice.pdf")

TEST_CASES = [
    ("What is the invoice number?", "GTM-243054"),
    ("What is the payment term?", "TT"),
    ("What is the shipper line?", "Hapag"),
    ("What is the shipment term?", "FOB KARACHI PAKISTAN"),
    ("What is the total amount?", "43,684.20"),
    ("What is the tax amount?", "2,080.20"),
    ("Who is the vendor?", "Green Thread Mills"),
    ("When is the invoice due?", "28 April 2024"),
    ("What is the port of discharge?", "Hamburg"),
    ("Who is the CEO of the buyer company?", NOT_FOUND_ANSWER),
]


def main() -> int:
    load_dotenv()
    if not SAMPLE_PDF.exists():
        generate_sample_invoice(SAMPLE_PDF.parent)

    processor = InvoiceProcessor()
    processor.process_invoice(str(SAMPLE_PDF))

    passed = 0
    started = time.perf_counter()
    print(f"\nEvaluating on {SAMPLE_PDF}\n")
    print(f"{'Result':<7}| {'Question':<38}| {'Expected':<24}| Answer")
    print("-" * 110)
    for query, expected in TEST_CASES:
        answer = processor.answer_invoice_query(query)["answer"]
        ok = expected.lower() in answer.lower()
        passed += ok
        print(f"{'PASS' if ok else 'FAIL':<7}| {query:<38}| {expected[:23]:<24}| {answer}")

    elapsed = time.perf_counter() - started
    print("-" * 110)
    print(f"Score: {passed}/{len(TEST_CASES)} ({passed / len(TEST_CASES):.0%}) in {elapsed:.1f}s")
    return 0 if passed == len(TEST_CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
