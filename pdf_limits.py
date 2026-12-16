"""
Limits on uploaded PDFs, which are treated as hostile: a small file can hold thousands of pages, or pages
metres wide, and rendering them all would take the whole memory of the service.
"""
import asyncio
import math
from concurrent.futures import ThreadPoolExecutor

import pymupdf
from fastapi import HTTPException
from PIL import Image

import config

RENDER_SCALE = 200 / 72  # 200 DPI

# PyMuPDF is not safe to use from several threads, so all of its work goes through this one. It also keeps
# rendering off the event loop, so the health check still answers meanwhile.
_pdf_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf")
_slots = asyncio.Semaphore(config.MAX_PARALLEL_EXTRACTIONS)


async def extraction_slot():
    """A request holds its page images until it is answered, so only a few may run at once."""
    async with _slots:
        yield


async def off_loop(function, *args):
    return await asyncio.get_running_loop().run_in_executor(_pdf_thread, function, *args)


def check_pdf(data: bytes, label: str) -> None:
    """Refuse (400 unreadable or locked, 413 too long) before anything is rendered or sent to the model."""
    unreadable = HTTPException(status_code=400, detail=f"The {label} could not be opened as a PDF.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass or doc.page_count == 0:
                raise unreadable
            pages = doc.page_count
    except HTTPException:
        raise
    except Exception:
        raise unreadable
    if pages > config.MAX_PDF_PAGES:
        raise HTTPException(
            status_code=413,
            detail=f"The {label} has {pages} pages. The limit is {config.MAX_PDF_PAGES}: split it into parts.",
        )


def render_pages(data: bytes):
    """
    Page images, text and vector drawings. Pages are rendered at 200 DPI unless that would pass the pixel
    budget, so each page's text entry carries the scale actually used (crops depend on it).
    """
    images, text, drawings = [], [], []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        budget = min(config.MAX_PAGE_PIXELS, config.MAX_DOCUMENT_PIXELS / max(1, doc.page_count))
        for page in doc:
            area = max(1.0, page.rect.width * page.rect.height)
            scale = min(RENDER_SCALE, math.sqrt(budget / area))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
            images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
            text.append({
                "blocks": page.get_text("blocks"),  # (x0,y0,x1,y1,text,block_no,block_type) in PDF points
                "words": page.get_text("words"),
                "page_width": page.rect.width,
                "scale": scale,
            })
            drawings.append(page.get_drawings())
    return images, text, drawings
