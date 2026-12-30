"""
run_docling.py: run Docling on every PDF and save its full output.

This is the slow part of structured parsing (about 1 second per page), so it is
separate: parse_structured.py reads the saved files, and its rules can change
without running Docling again. One JSON per filing; a rerun skips finished ones.

  make parse
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

from grounded.config import settings
from grounded.ingest.index import load_filings

_converter = None              # one per process, because loading the models is slow


def options() -> dict:
    """Everything that can change Docling's output. Saved in every file."""
    return {"docling": version("docling"), "table_mode": settings.docling_table_mode,
            "ocr": False, "cell_matching": True, "device": settings.docling_device,
            "layout_model": f"{settings.docling_layout_repo}@{settings.docling_layout_revision}",
            "table_model": f"{settings.docling_table_repo}@{settings.docling_table_revision}"}


def download_models() -> Path:
    """Both models at a fixed commit, in the folder layout Docling expects."""
    from huggingface_hub import snapshot_download
    folder = settings.cache_dir / "docling_models"
    for repo, revision, files in (
            (settings.docling_layout_repo, settings.docling_layout_revision, None),
            (settings.docling_table_repo, settings.docling_table_revision, ["model_artifacts/tableformer/*"])):
        snapshot_download(repo, revision=revision, allow_patterns=files,
                          local_dir=folder / repo.replace("/", "--"))
    return folder


def load_converter(models: Path) -> None:
    global _converter
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode, TableStructureOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    pipeline = PdfPipelineOptions(
        artifacts_path=models,
        do_ocr=False,                                  # the PDFs have a text layer
        do_table_structure=True,
        table_structure_options=TableStructureOptions(
            mode=TableFormerMode(settings.docling_table_mode),
            do_cell_matching=True),                    # digits come from the PDF, not the model
        accelerator_options=AcceleratorOptions(device=settings.docling_device,
                                               num_threads=settings.docling_threads))
    _converter = DocumentConverter(allowed_formats=[InputFormat.PDF], format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline)})


def run_one(filing: dict) -> tuple[str, int, float, str]:
    """Returns (doc_id, pages, seconds, error). Writes to a temporary name first, so no file is ever half done."""
    start = time.perf_counter()
    doc_id = filing["doc_id"]
    try:
        result = _converter.convert(filing["local_path"])
        if result.status.value != "success":
            return doc_id, 0, 0.0, f"{result.status.value}: {result.errors[:3]}"
        out = settings.docling_dir / f"{doc_id}.json"
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps({
            "doc_id": doc_id, "sha256": filing["sha256"], "options": options(),
            "document": result.document.export_to_dict()}))
        os.replace(temporary, out)
        return doc_id, len(result.pages), time.perf_counter() - start, ""
    except Exception as error:                         # one bad PDF must not stop the other 63
        return doc_id, 0, 0.0, repr(error)


def main() -> int:
    only = set(sys.argv[1:])                           # optional doc_ids
    settings.docling_dir.mkdir(parents=True, exist_ok=True)
    pdfs = [f for f in load_filings() if f["local_path"].lower().endswith(".pdf")
            and (not only or f["doc_id"] in only)]
    todo = [f for f in pdfs if not (settings.docling_dir / f"{f['doc_id']}.json").exists()]
    print(f"{len(todo)} of {len(pdfs)} PDFs to parse -> {settings.docling_dir}", flush=True)
    if not todo:
        return 0
    todo.sort(key=lambda f: -f["bytes"])               # long ones first, so the processes finish together
    models, start, failed = download_models(), time.perf_counter(), []
    # "spawn", because forking after torch has started its threads can hang.
    with multiprocessing.get_context("spawn").Pool(
            min(settings.docling_workers, len(todo)), load_converter, (models,)) as pool:
        for n, (doc_id, pages, seconds, error) in enumerate(pool.imap_unordered(run_one, todo), 1):
            failed += [doc_id] if error else []
            print(f"{n}/{len(todo)} {doc_id}: " + (error or f"{pages} pages, {seconds:.0f} s")
                  + f" ({(time.perf_counter() - start) / 60:.0f} min so far)", flush=True)
    print(f"Failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
