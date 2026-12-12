"""Invoice question answering with Retrieval-Augmented Generation.

Pipeline:
    ingest:  PDF --(PyMuPDF)--> page text --(splitter)--> chunks --(embeddings)--> FAISS index
    query:   LangGraph  START -> retrieve -> answer -> END
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

import pymupdf
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = "I couldn't find that information in the invoice."

ANSWER_PROMPT = PromptTemplate.from_template(
    """You are an assistant that answers questions about a single invoice.
Answer the question using only the invoice text below.
Give the exact value as written on the invoice when it is available. Be concise. Do not guess.
If the invoice text does not contain the answer, reply exactly:
"{not_found}"

Invoice text:
{context}

Question: {query}

Answer:"""
).partial(not_found=NOT_FOUND_ANSWER)


class QueryState(TypedDict):
    """State that flows through the LangGraph query pipeline."""

    query: str
    source_chunks: List[Document]
    answer: str


class InvoiceProcessor:
    def __init__(
        self,
        model_name: str = "gpt-4o",
        embedding_model: str = "text-embedding-3-small",
        chunk_size: int = 1200,
        chunk_overlap: int = 200,
        top_k: int = 3,
    ):
        """
        Initialize the Invoice Processor.

        Args:
            model_name: OpenAI chat model used to generate answers.
            embedding_model: OpenAI embedding model used for the vector index.
            chunk_size: Max characters per chunk.
            chunk_overlap: Characters shared by neighbouring chunks.
            top_k: Number of chunks retrieved per question.
        """
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        self.llm = ChatOpenAI(model=model_name, temperature=0)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.top_k = top_k
        self.index: Optional[FAISS] = None
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(QueryState)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("answer", self._answer_node)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "answer")
        graph.add_edge("answer", END)
        return graph.compile()

    # ------------------------------------------------------------------ ingest

    def read_and_chunk_file(self, pdf_path: str) -> List[Document]:
        """
        Read a PDF with PyMuPDF and split it into overlapping chunks.

        Each chunk keeps its source path and page number in metadata.

        Raises:
            FileNotFoundError: If the PDF does not exist.
            ValueError: If the PDF has no selectable text (e.g. a scanned image).
        """
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"Invoice PDF not found: {pdf_path}")

        pages = []
        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                # Expand ligatures (e.g. "ﬁ" -> "fi") so text matches what users type.
                page_text = page.get_text(
                    "text", flags=pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
                ).strip()
                if page_text:
                    pages.append(
                        Document(
                            page_content=page_text,
                            metadata={"source": str(path), "page": page_number},
                        )
                    )

        if not pages:
            raise ValueError(
                "No selectable text found in this PDF. "
                "Scanned invoices need OCR before indexing."
            )

        return self.splitter.split_documents(pages)

    def create_index(self, chunks: List[Document]) -> FAISS:
        """Embed the chunks and store them in an in-memory FAISS index."""
        if not chunks:
            raise ValueError("Cannot create an index from empty chunks.")
        return FAISS.from_documents(chunks, self.embeddings)

    def process_invoice(self, pdf_path: str) -> bool:
        """Read, chunk and index an invoice so it can be queried."""
        chunks = self.read_and_chunk_file(pdf_path)
        # Build the new index first so a failure keeps the previous one usable.
        self.index = self.create_index(chunks)
        logger.info("Indexed %s chunks from %s", len(chunks), pdf_path)
        return True

    # ------------------------------------------------------------------- query

    def retrieve_top_chunks(self, query: str, k: Optional[int] = None) -> List[Document]:
        """
        Return the k chunks most similar to the query.

        Raises:
            ValueError: If no invoice has been indexed or the query is empty.
        """
        if self.index is None:
            raise ValueError("Process an invoice before asking questions.")
        if not query.strip():
            raise ValueError("The question cannot be empty.")
        return self.index.similarity_search(query, k=k or self.top_k)

    def _retrieve_node(self, state: QueryState) -> Dict[str, Any]:
        return {"source_chunks": self.retrieve_top_chunks(state["query"])}

    def _answer_node(self, state: QueryState) -> Dict[str, Any]:
        context = "\n\n".join(
            f"[Page {chunk.metadata.get('page', '?')}]\n{chunk.page_content}"
            for chunk in state["source_chunks"]
        )
        prompt = ANSWER_PROMPT.format(context=context, query=state["query"])
        response = self.llm.invoke(prompt)
        return {"answer": str(response.content).strip()}

    def generate_answer(self, query: str) -> Dict[str, Any]:
        """
        Answer a question with the retrieve -> answer LangGraph pipeline.

        Returns:
            {"answer": str, "source_chunks": List[Document]}

        Raises:
            ValueError: If no invoice has been indexed.
        """
        if self.index is None:
            raise ValueError("Process an invoice before asking questions.")

        result = self.graph.invoke({"query": query, "source_chunks": [], "answer": ""})
        return {"answer": result["answer"], "source_chunks": result["source_chunks"]}

    def answer_invoice_query(self, query: str) -> Dict[str, Any]:
        """Public entry point used by the UI and the evaluation script."""
        return self.generate_answer(query)
