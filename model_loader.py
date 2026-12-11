"""
Gemini model access for the AI service.

Two backends, chosen from config:

* ``vertex`` — Vertex AI (``GCP_PROJECT_ID`` + service-account credentials). Production.
* ``genai``  — Gemini Developer API via an AI Studio key (``GOOGLE_API_KEY`` /
  ``GEMINI_API_KEY``). Free tier, no billing — intended for testing.

Callers use ``make_part()`` to build file parts so they never import a backend SDK
directly, and ``ModelLoader.predict`` / ``predict_with_parts`` to generate.
"""
import io
import logging
import threading

from PIL import Image
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

import config

logger = logging.getLogger("ai_service.model_loader")

BACKEND = config.AI_BACKEND

if BACKEND == "vertex":
    import vertexai
    from vertexai.generative_models import GenerativeModel, Part as _VertexPart
else:
    from google import genai
    from google.genai import types as _genai_types
    from google.genai import errors as _genai_errors


def make_part(data: bytes, mime_type: str):
    """Build a file/image part for the active backend."""
    if BACKEND == "vertex":
        return _VertexPart.from_data(data=data, mime_type=mime_type)
    return _genai_types.Part.from_bytes(data=data, mime_type=mime_type)


# ── Retry policy: only transient upstream errors (429/5xx/timeouts) ──────────
_RETRYABLE_TYPES: tuple = ()
try:
    from google.api_core import exceptions as _gexc
    _RETRYABLE_TYPES = (
        _gexc.ResourceExhausted,
        _gexc.ServiceUnavailable,
        _gexc.DeadlineExceeded,
        _gexc.InternalServerError,
        _gexc.TooManyRequests,
    )
except Exception:  # pragma: no cover
    pass


def _is_transient(exc: BaseException) -> bool:
    if _RETRYABLE_TYPES and isinstance(exc, _RETRYABLE_TYPES):
        return True
    if BACKEND != "vertex":
        if isinstance(exc, _genai_errors.ServerError):  # 5xx (e.g. 503 high demand)
            return True
        if isinstance(exc, _genai_errors.ClientError) and getattr(exc, "code", None) == 429:
            return True
    return False


@retry(
    reraise=True,
    stop=stop_after_attempt(config.MODEL_MAX_RETRIES),
    wait=wait_random_exponential(multiplier=1, max=20),
    retry=retry_if_exception(_is_transient),
)
def _vertex_generate(model, inputs):
    return model.generate_content(inputs)


@retry(
    reraise=True,
    stop=stop_after_attempt(config.MODEL_MAX_RETRIES),
    wait=wait_random_exponential(multiplier=1, max=20),
    retry=retry_if_exception(_is_transient),
)
def _genai_generate(client, model_name, inputs):
    return client.models.generate_content(model=model_name, contents=inputs)


def _response_text(response) -> str:
    """response.text can raise/return None on multi-part responses; concatenate parts instead."""
    try:
        text = response.text
        if text is not None:
            return text
    except Exception:
        pass
    text = ""
    for part in response.candidates[0].content.parts:
        if getattr(part, "text", None):
            text += part.text
    return text


def _usage(response, image_included: bool) -> dict:
    um = getattr(response, "usage_metadata", None)
    return {
        "prompt_token_count": getattr(um, "prompt_token_count", 0) or 0,
        "candidates_token_count": getattr(um, "candidates_token_count", 0) or 0,
        "total_token_count": getattr(um, "total_token_count", 0) or 0,
        "image_included": image_included,
    }


class ModelLoader:
    _instance = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._model = None    # vertex: GenerativeModel
        self._client = None   # genai: genai.Client
        self._model_lock = threading.Lock()

    @classmethod
    def get_instance(cls):
        # Double-checked locking so concurrent first-requests don't each
        # construct an instance / re-initialise the SDK.
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = ModelLoader()
        return cls._instance

    # ── initialisation ────────────────────────────────────────────────────────
    def load_model(self):
        if self._model is not None or self._client is not None:
            return
        with self._model_lock:
            if self._model is not None or self._client is not None:
                return
            if BACKEND == "vertex":
                self._load_vertex()
            else:
                if not config.GOOGLE_API_KEY:
                    raise ValueError("GOOGLE_API_KEY (or GEMINI_API_KEY) is not set")
                self._client = genai.Client(api_key=config.GOOGLE_API_KEY)
                logger.info(
                    "Gemini API (AI Studio key) configured: primary=%s fallback=%s",
                    config.PRIMARY_MODEL, config.FALLBACK_MODEL,
                )

    def _load_vertex(self):
        logger.info("Configuring Vertex AI...")
        try:
            if not config.GCP_PROJECT_ID:
                raise ValueError("GCP_PROJECT_ID environment variable is not set")
            vertexai.init(project=config.GCP_PROJECT_ID, location=config.GCP_LOCATION)
            self._model = GenerativeModel(config.PRIMARY_MODEL)
            logger.info(
                "Vertex AI model '%s' configured (project=%s location=%s)",
                config.PRIMARY_MODEL, config.GCP_PROJECT_ID, config.GCP_LOCATION,
            )
        except Exception as e:
            logger.error("Error configuring Vertex AI: %s", e)
            logger.info("Attempting fallback to '%s'...", config.FALLBACK_MODEL)
            try:
                self._model = GenerativeModel(config.FALLBACK_MODEL)
                logger.info("Fallback to %s successful.", config.FALLBACK_MODEL)
            except Exception as ex:
                logger.error("Fallback failed: %s", ex)
                raise

    def get_model(self):
        self.load_model()
        return self._model if BACKEND == "vertex" else self._client

    # ── generation ────────────────────────────────────────────────────────────
    def _generate(self, inputs):
        """Generate with retries; on the genai backend, fall back to FALLBACK_MODEL
        if the primary is still failing (e.g. sustained 503 'high demand')."""
        self.load_model()
        if BACKEND == "vertex":
            return _vertex_generate(self._model, inputs)
        try:
            return _genai_generate(self._client, config.PRIMARY_MODEL, inputs)
        except Exception as e:
            if not config.FALLBACK_MODEL or config.FALLBACK_MODEL == config.PRIMARY_MODEL:
                raise
            logger.warning("Primary model %s failed (%s); trying fallback %s",
                           config.PRIMARY_MODEL, e, config.FALLBACK_MODEL)
            return _genai_generate(self._client, config.FALLBACK_MODEL, inputs)

    def predict(self, image_input, prompt_text="Extract all text from this image."):
        inputs = [prompt_text]
        image_included = False

        if isinstance(image_input, Image.Image):
            # Simple heuristic: the 10x10 dummy image means text-only marking — skip it.
            if image_input.size != (10, 10):
                buf = io.BytesIO()
                image_input.save(buf, format="PNG")
                inputs.append(make_part(buf.getvalue(), "image/png"))
                image_included = True

        try:
            response = self._generate(inputs)
            return _response_text(response), _usage(response, image_included)
        except Exception as e:
            logger.error("generate_content failed after retries: %s", e)
            # Raise instead of returning the error as "extracted text": callers (and the Spring
            # backend) would otherwise store the error string as a student's answer or a question.
            raise RuntimeError("AI generation failed") from e

    def predict_with_parts(self, parts: list, prompt_text: str):
        """
        Send arbitrary parts (built with ``make_part``, e.g. PDFs/images) + prompt.

        Returns:
            Tuple of (response_text, usage_metadata)
        """
        inputs = [prompt_text] + list(parts)
        try:
            response = self._generate(inputs)
            return _response_text(response), _usage(response, True)
        except Exception as e:
            logger.error("generate_content (parts) failed after retries: %s", e)
            raise RuntimeError("AI generation failed") from e
