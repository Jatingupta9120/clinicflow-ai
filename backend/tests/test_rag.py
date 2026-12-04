from app import rag
from app.chunking import MAX_CHARS, chunk_document
from app.embeddings import HashEmbedder


def make_pdf(*pages: str) -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    for body in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 8, body)
    return bytes(pdf.output())


def test_chunks_keep_headings_and_size():
    body = "# T\n\n## Hours\n\n" + ("The clinic is open daily. " * 100) + "\n\n## Parking\n\nFree."
    chunks = chunk_document("my-guide.md", body.encode())
    assert chunks[-1].section == "Parking" and chunks[-1].content == "Free."
    assert all(len(c.content) <= MAX_CHARS for c in chunks)
    assert chunks[0].title == "My Guide"


def test_unbroken_text_is_still_split():
    chunks = chunk_document("x.txt", ("a" * 3000).encode())
    assert len(chunks) == 4 and "".join(c.content for c in chunks) == "a" * 3000


def test_pdf_pages_are_numbered():
    chunks = chunk_document("scan.pdf", make_pdf("Page one text.", "Page two text."))
    assert [(c.page, c.content) for c in chunks] == [(1, "Page one text."), (2, "Page two text.")]


def test_search_finds_the_right_document(corpus):
    assert rag.search("How much is a lipid profile?", corpus)[0].source == "lab-services.md"
    assert rag.search("which insurance claims are cashless", corpus)[0].source == "policies.md"
    assert rag.search("Where can I park?", corpus)[0].section == "Location and parking"


def test_reingest_is_idempotent_replaces_and_deletes(database):
    embedder = HashEmbedder()
    assert rag.ingest_document("tmp.md", b"## A\n\nZebra clinic on Mondays.", embedder) == 1
    assert rag.ingest_document("tmp.md", b"## A\n\nZebra clinic on Mondays.", embedder) == 0
    assert rag.ingest_document("tmp.md", b"## A\n\nZebra clinic on Fridays.", embedder) == 1
    found = [p for p in rag.search("zebra clinic", embedder, k=10) if p.source == "tmp.md"]
    assert [p.content for p in found] == ["Zebra clinic on Fridays."]
    assert rag.delete_document("tmp.md") == 1


def test_punctuation_in_queries_is_safe(corpus):
    assert rag.search("hours'); DROP TABLE chunks; -- & | ! :*", corpus)
    assert rag.search("?!", corpus) is not None
