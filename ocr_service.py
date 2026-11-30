"""OCR Service: sends page images to llama-server's OpenAI-compatible API."""
import json
import base64
import io
from typing import Callable, Iterator, Optional

from PIL import Image  # type: ignore
import openai  # type: ignore
from openai import AsyncOpenAI, APIConnectionError, APITimeoutError, InternalServerError, RateLimitError  # type: ignore
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionChunk  # type: ignore
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type  # type: ignore

from config import config

# olmOCR 2 was trained (and is served by the official pipeline) with page images
# whose longest side is 1288 px. This is an olmOCR training choice, not a hard
# limit of Qwen2.5-VL (which accepts dynamic resolutions): other sizes work, but
# drift away from the training distribution and change the visual-token count.
OLMOCR_TARGET_LONGEST_SIDE = 1288


class OCRService:
    """Service responsible for handling local LLM inference against an OpenAI-compatible API.
    
    This class manages connection state, image preprocessing (resizing and encoding),
    and API calls with built-in retry logic for fault tolerance.

    Attributes:
        base_url (str): The local API endpoint (e.g., http://localhost:1234/v1).
        api_key (str): llama-server API key ("not-needed" when the server has none).
        client (openai.AsyncOpenAI): The instantiated OpenAI asynchronous client.
    """
    
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None):
        """Initializes the OCR service with connection parameters.

        Args:
            base_url (Optional[str]): Custom API URL. Defaults to the config value.
            api_key (Optional[str]): Custom API key. Defaults to the config value.
        """
        self.base_url = base_url or config.api_url
        self.api_key = api_key or config.api_key or "not-needed"
        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=config.api_timeout
        )

    @staticmethod
    def resize_for_olmocr(image: Image.Image, target: int = OLMOCR_TARGET_LONGEST_SIDE) -> Image.Image:
        """Resizes the image so its longest side equals the target pixel count (1288).
        
        The olmOCR-2 model (based on Qwen2-VL) is explicitly trained on images scaled
        to exactly 1288px on the longest side. Providing images of other dimensions
        causes severe context limit blowouts or outright API rejections.

        Args:
            image (Image.Image): The source Pillow image to resize.
            target (int): The target length for the longest edge. defaults to 1288.

        Returns:
            Image.Image: The proportionally resized image.
        """
        w, h = image.size
        longest = max(w, h)
        if longest == target:
            return image
        scale = target / longest
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        return image.resize((new_w, new_h), Image.LANCZOS)

    @staticmethod
    def encode_image(image: Image.Image, fmt: Optional[str] = None) -> tuple[str, int, str]:
        """Encodes a Pillow image into base64 for network transmission.

        PNG (default, lossless) matches the official olmOCR pipeline. JPEG is
        available via ``config.image_format = "jpeg"`` to reduce payload size.

        Args:
            image (Image.Image): The Pillow image to encode.
            fmt (Optional[str]): "png" or "jpeg". Defaults to ``config.image_format``.

        Returns:
            tuple[str, int, str]: base64 string, encoded byte size, and MIME type.
        """
        fmt = (fmt or config.image_format or "png").lower()
        buffered = io.BytesIO()
        if image.mode != "RGB":
            image = image.convert("RGB")
        if fmt in ("jpg", "jpeg"):
            image.save(buffered, format="JPEG", quality=config.image_quality)
            mime = "image/jpeg"
        else:
            image.save(buffered, format="PNG")
            mime = "image/png"
        size = buffered.tell()
        return base64.b64encode(buffered.getvalue()).decode("utf-8"), size, mime
    
    # OpenAI-standard request fields; anything else is a llama.cpp extension sent via extra_body
    _OPENAI_FIELDS = {"temperature", "top_p", "max_tokens", "presence_penalty", "frequency_penalty", "seed"}

    async def process_image(self, image: Image.Image, prompt: Optional[str] = None,
                            temperature: Optional[float] = None,
                            resize: Optional[Callable[[Image.Image], Image.Image]] = None,
                            overrides: Optional[dict] = None,
                            max_tokens: Optional[int] = None,
                            text_first: Optional[bool] = None) -> tuple[Iterator[ChatCompletionChunk], dict]:
        """Submits an image to the local OCR API and returns the streaming response.

        This function orchestrates the prompt assembly, encodes the image payload and maps
        user-configured sampling parameters (tokens, temperature, extensions) directly into
        the request payload.

        Order of the message parts follows the active engine (``Engine.text_first``):
        olmOCR 2 is trained and served with the prompt text BEFORE the image (official
        pipeline.py; the olmOCR 2 report found a train/inference order mismatch and
        standardized on "text first"). Other engines send the image first.

        Args:
            image (Image.Image): The source image to process.
            prompt (Optional[str]): The fully constructed text prompt.
            temperature (Optional[float]): The overriding generation temperature.
            text_first (Optional[bool]): Put the text before the image. None = engine default.

        Returns:
            tuple[Iterator, dict]: A tuple containing the asynchronous OpenAI stream generator
                and a metadata dictionary recording payload statistics.
        """
        # Resize for the active OCR engine (olmOCR: 1288 px longest side); `resize=False`-like
        # identity can be passed by callers that already prepared the image.
        if resize is None or text_first is None:
            import engines
            engine = engines.resolve(config.engine, config.model_path)
            resize = resize or engine.resize
            if text_first is None:
                text_first = engine.text_first
        image = resize(image)
        image_base64, encoded_bytes, mime = self.encode_image(image)
        image_meta = {
            "image_kb": round(encoded_bytes / 1024, 1),
            "image_format": mime.split("/")[1],
            "image_size": f"{image.size[0]}×{image.size[1]}",
        }
        ocr_prompt = prompt or config.ocr_prompt

        # Build sampling kwargs — only include params the user has set (non-None)
        lms = config
        sampling: dict = {}
        if lms.max_tokens is not None:
            sampling["max_tokens"] = lms.max_tokens
            
        # Prioritize local retry temperature over config temperature
        if temperature is not None:
            sampling["temperature"] = temperature
        elif lms.temperature is not None:
            sampling["temperature"] = lms.temperature
            
        if lms.top_p is not None:
            sampling["top_p"] = lms.top_p
        # top_k, repeat_penalty, min_p are llama.cpp extensions (sent as extra JSON fields)
        extra: dict = {}
        if lms.top_k is not None:
            extra["top_k"] = lms.top_k
        if lms.repeat_penalty is not None:
            extra["repeat_penalty"] = lms.repeat_penalty
        if lms.min_p is not None:
            extra["min_p"] = lms.min_p
        if getattr(lms, "seed", None) is not None and lms.seed >= 0:
            sampling["seed"] = lms.seed
        if max_tokens is not None:
            sampling["max_tokens"] = max_tokens
        for k, v in (overrides or {}).items():          # engine-specific sampling (wins over settings)
            if k in self._OPENAI_FIELDS:
                sampling[k] = v
            else:
                extra[k] = v
        if temperature is not None:                     # retry temperature always wins
            sampling["temperature"] = temperature
        if extra:
            sampling["extra_body"] = extra

        image_part = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_base64}"}}
        text_part = {"type": "text", "text": ocr_prompt}
        kwargs = {
            "model": config.model_name,
            "messages": [{
                "role": "user",
                "content": [text_part, image_part] if text_first else [image_part, text_part],
            }],
            "stream": True,
            "stream_options": {"include_usage": True},
            **sampling
        }

        try:
            stream = await self._execute_completion(kwargs)
            return stream, image_meta
        except Exception as e:
            raise RuntimeError(
                f"llama-server API error: {e}. "
                f"Image sent at {image.size[0]}×{image.size[1]}px."
            ) from e

    @retry(
        wait=wait_exponential(multiplier=1.5, min=2, max=15),
        stop=stop_after_attempt(4),
        retry=retry_if_exception_type((APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)),
        reraise=True
    )
    async def _execute_completion(self, kwargs: dict):
        """Executes the API call with exponential backoff for fault tolerance.
        
        Local inference servers like llama-server can drop concurrent requests or
        timeout under heavy memory loads. `tenacity` guards this critical path
        by intercepting known transient network/server errors and transparently
        retrying the call with an expanding delay (2s to 15s).

        Args:
            kwargs (dict): The complete set of arguments to pass to the OpenAI client.
            
        Returns:
            Stream: The live OpenAI chat completion stream.
            
        Raises:
            Exception: The underlying OpenAI error if retries are exhausted.
        """
        return await self.client.chat.completions.create(**kwargs)

