"""Streamlit UI for the Invoice RAG Assistant.

    streamlit run app.py
"""

import logging
import tempfile
import time
from pathlib import Path

import pandas as pd
import pymupdf
import streamlit as st
from dotenv import load_dotenv

from src.invoice_generator import generate_multiple_invoices
from src.invoice_processor import InvoiceProcessor

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

st.set_page_config(page_title="Invoice RAG Assistant", page_icon="📄", layout="wide")

DATA_DIR = Path("data")
SAMPLE_QUERIES = [
    "What is the invoice number?",
    "What is the payment term?",
    "What is the shipper line?",
    "What is the shipment term?",
    "What is the total amount?",
    "Who is the vendor?",
    "What products are on this invoice?",
    "When is the invoice due?",
    "What is the tax amount?",
]

for key, default in {"processor": None, "current_pdf": None, "history": []}.items():
    st.session_state.setdefault(key, default)


def load_invoice(pdf_path: str) -> None:
    """Index an invoice and make it the active one."""
    try:
        with st.spinner("Reading and indexing the invoice..."):
            processor = InvoiceProcessor()
            processor.process_invoice(pdf_path)
    except Exception as e:
        logger.exception("Failed to process %s", pdf_path)
        st.error(f"Error processing invoice: {e}")
        return

    st.session_state.processor = processor
    st.session_state.current_pdf = pdf_path
    st.session_state.history = []
    st.success(f"✅ **{Path(pdf_path).name}** is ready. Ask questions in the **Query** tab.")


def save_upload(uploaded_file) -> str:
    """Save a Streamlit upload to a temp file and return its path."""
    path = Path(tempfile.mkdtemp()) / Path(uploaded_file.name).name
    path.write_bytes(uploaded_file.getbuffer())
    return str(path)


def first_page_png(pdf_path: str) -> bytes:
    with pymupdf.open(pdf_path) as pdf:
        return pdf[0].get_pixmap(dpi=110).tobytes("png")


def ask_sample(query: str) -> None:
    """Sidebar callback: fill the question box and submit it."""
    st.session_state.query_input = query
    st.session_state.auto_submit = True


def main() -> None:
    st.title("📄 Invoice RAG Assistant")
    st.caption(
        "Ask natural-language questions about a PDF invoice. "
        "The invoice is chunked, embedded into a FAISS index, and answered by a "
        "LangGraph retrieve → answer pipeline grounded only in the invoice text."
    )

    tab_load, tab_query, tab_history = st.tabs(["📤 Load Invoice", "🔎 Query", "📋 History"])

    # ------------------------------------------------------------ load invoice
    with tab_load:
        col_upload, col_existing = st.columns(2)

        with col_upload:
            st.subheader("Upload an invoice")
            uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
            if uploaded_file is not None and st.button("Process uploaded invoice"):
                load_invoice(save_upload(uploaded_file))

        with col_existing:
            st.subheader("Use a sample invoice")
            if st.button("Generate 5 random invoices"):
                with st.spinner("Generating invoices..."):
                    generate_multiple_invoices(count=5, output_dir=DATA_DIR)

            # sample_invoice.pdf first, then the rest alphabetically.
            invoices = sorted(DATA_DIR.glob("*.pdf"), key=lambda p: (p.name != "sample_invoice.pdf", p.name))
            if invoices:
                selected = st.selectbox(
                    "Select an invoice", options=invoices, format_func=lambda p: p.name
                )
                if st.button("Process selected invoice", type="primary"):
                    load_invoice(str(selected))
            else:
                st.info("No invoices in data/ yet. Generate some above.")

    # ------------------------------------------------------------------ query
    with tab_query:
        auto_submit = st.session_state.pop("auto_submit", False)

        if st.session_state.processor is None:
            st.info("Load an invoice in the **Load Invoice** tab first.")
        else:
            with st.expander(f"Preview: {Path(st.session_state.current_pdf).name}"):
                st.image(first_page_png(st.session_state.current_pdf))

            query = st.text_input("Ask a question about the invoice:", key="query_input")
            if st.button("Ask", type="primary") or auto_submit:
                if not query.strip():
                    st.warning("Please type a question.")
                else:
                    try:
                        with st.spinner("Searching the invoice..."):
                            result = st.session_state.processor.answer_invoice_query(query)
                    except Exception as e:
                        logger.exception("Error processing query")
                        st.error(f"Error processing query: {e}")
                    else:
                        st.session_state.history.append(
                            {
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "invoice": Path(st.session_state.current_pdf).name,
                                "query": query,
                                "answer": result["answer"],
                            }
                        )
                        st.success(f"**Answer:** {result['answer']}")

                        with st.expander("View source chunks"):
                            for i, chunk in enumerate(result["source_chunks"], start=1):
                                st.caption(f"Chunk {i} · page {chunk.metadata.get('page', '?')}")
                                st.text(chunk.page_content)

    # ---------------------------------------------------------------- history
    with tab_history:
        if not st.session_state.history:
            st.info("No questions yet. Start asking about the invoice!")
        else:
            st.dataframe(
                pd.DataFrame(st.session_state.history),
                column_config={
                    "timestamp": "Timestamp",
                    "invoice": "Invoice",
                    "query": "Question",
                    "answer": "Answer",
                },
                hide_index=True,
                width="stretch",
            )
            if st.button("Clear history"):
                st.session_state.history = []
                st.rerun()

    # ---------------------------------------------------------------- sidebar
    # Drawn last so it reflects an invoice loaded earlier in this same run.
    with st.sidebar:
        st.subheader("Active invoice")
        if st.session_state.current_pdf:
            st.write(f"📎 {Path(st.session_state.current_pdf).name}")
        else:
            st.write("None loaded yet")

        st.subheader("💡 Sample questions")
        for query in SAMPLE_QUERIES:
            st.button(
                query,
                on_click=ask_sample,
                args=(query,),
                disabled=st.session_state.processor is None,
                width="stretch",
            )


if __name__ == "__main__":
    main()
