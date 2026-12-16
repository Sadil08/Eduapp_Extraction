"""APP-1: a PDF with thousands of pages (or huge pages) must not exhaust the service's memory."""
import asyncio
import importlib
import sys
import types

import httpx
import pytest

pymupdf = pytest.importorskip("pymupdf")


def pdf(pages, width=595, height=842):
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=width, height=height)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def client(monkeypatch):
    """The real app with the model and the usage log replaced; records whether the model was called."""
    calls = []

    class Model:
        def predict_with_parts(self, parts, prompt):
            calls.append(1)
            return '{"questions": []}', {"prompt_token_count": 1, "candidates_token_count": 1}

    loader = types.ModuleType("model_loader")
    loader.ModelLoader = types.SimpleNamespace(get_instance=lambda: Model())
    loader.make_part = lambda data, mime: (mime, len(data))
    usage = types.ModuleType("token_logger")
    usage.token_logger = types.SimpleNamespace(log_usage=lambda **kw: None)
    monkeypatch.setitem(sys.modules, "model_loader", loader)
    monkeypatch.setitem(sys.modules, "token_logger", usage)
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.delenv("SERVICE_API_KEY", raising=False)
    import config
    importlib.reload(config)
    import auth
    importlib.reload(auth)
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    yield main.app, calls
    sys.modules.pop("main", None)


def extract(app, question, answer=None):
    files = {"questionPaper": ("q.pdf", question, "application/pdf")}
    if answer is not None:
        files["answerPaper"] = ("a.pdf", answer, "application/pdf")

    async def send():  # not TestClient: its httpx coupling differs between installed versions
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ai") as http:
            return await http.post("/extract-paper", files=files)

    return asyncio.run(send())


def test_a_paper_at_the_page_limit_is_read(client):
    app, calls = client
    assert extract(app, pdf(40)).status_code == 200
    assert calls


@pytest.mark.parametrize("question, answer", [(pdf(41), None), (pdf(1), pdf(41)), (pdf(1000), None)],
                         ids=["41-page paper", "41-page answers", "1000-page paper"])
def test_too_many_pages_are_refused_before_any_work(client, question, answer):
    app, calls = client
    response = extract(app, question, answer)
    assert response.status_code == 413
    assert "40" in response.json()["detail"]
    assert not calls


def test_an_unreadable_pdf_is_refused(client):
    app, calls = client
    assert extract(app, b"%PDF-1.4 not really").status_code == 400
    assert not calls


def test_page_images_stay_within_the_memory_budget():
    import config
    import pdf_limits

    # one enormous page: 200 x 200 inches would be 1.6 billion pixels at 200 DPI
    images, text, drawings = pdf_limits.render_pages(pdf(1, width=14400, height=14400))
    assert images[0].width * images[0].height <= config.MAX_PAGE_PIXELS * 1.01
    assert images[0].width == pytest.approx(14400 * text[0]["scale"], abs=2)  # crops use this scale
    assert len(drawings) == 1

    images, _, _ = pdf_limits.render_pages(pdf(40, width=1190, height=1684))  # 40 pages of A2
    assert sum(i.width * i.height for i in images) <= config.MAX_DOCUMENT_PIXELS * 1.01

    images, text, _ = pdf_limits.render_pages(pdf(2))  # ordinary A4 keeps 200 DPI
    assert text[0]["scale"] == pytest.approx(200 / 72)


def test_question_pictures_are_cut_off_the_event_loop(client, monkeypatch):
    """SCL-8: cutting and compressing pictures must not stop the service answering anything else."""
    app, calls = client
    import main
    from PIL import Image

    monkeypatch.setattr(
        main.model_loader, "predict_with_parts",
        lambda parts, prompt: ('{"questions": [{"questionNumber": 1, "text": "Q", "startPage": 1, "endPage": 1}]}',
                               {"prompt_token_count": 1, "candidates_token_count": 1}))
    on_loop = []
    save = Image.Image.save

    def watched(image, *args, **kwargs):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return save(image, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", watched)
    response = extract(app, pdf(1))
    assert response.status_code == 200
    assert response.json()["questionImages"]
    assert on_loop and not any(on_loop)
