from .. import rag

SPEC = {
    "name": "search_clinic_docs",
    "description": "Search the clinic's own documents. Returns numbered passages to cite.",
    "schema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What to look up"}},
        "required": ["query"],
    },
}


def search_clinic_docs(query: str, embedder) -> list[rag.Passage]:
    return rag.search(query, embedder)
