"""Per-tool settings. Every value the page can send is checked here."""
import re
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, field_validator, model_validator

Tool = Literal['proteus', 'motion']
Size = Literal['1080p', '1440p', '4K', '6K', '8K']
TopazSize = Literal['source', '1080p', '1440p', '4K', '6K', '8K']
Style = Literal['allround', 'anime', 'anime6b', 'faces', 'natural', 'detail', 'proteus']
Scale = Literal[1, 2, 4]
# fp16 ('fast') or fp32 ('best') for the tools that run a net. Best is the default: the full-size models are the point.
Quality = Literal['fast', 'best']

SHORT_SIDE = {'1080p': 1080, '1440p': 1440, '4K': 2160, '6K': 3240, '8K': 4320}
MAX_FPS = 480  # frame-generation ceiling: 8K60/4K120 screens and slow-motion exports stay within it

_FPS_NUMBER = re.compile(r'^[1-9]\d{0,2}(?:\.\d+)?$')
_FPS_MULT = re.compile(r'^x(?:[2-9]|1[0-2])$')


def _clean_fps(value) -> str:
    """'keep', a frame rate ('60', '120', '240', '360', '480' — any number up to MAX_FPS) or a multiplier of the
    source ('x2' … 'x12'). The page sends the strings; API callers may also send plain numbers."""
    if value is None:
        return 'keep'
    if isinstance(value, bool):
        raise ValueError('Frame rate must be keep, a number up to 480, or a multiplier like x2.')
    text = f'{value:g}' if isinstance(value, (int, float)) else str(value).strip().lower()
    if text == 'keep':
        return 'keep'
    if _FPS_MULT.match(text):
        return text
    if _FPS_NUMBER.match(text):
        n = float(text)
        if 1 <= n <= MAX_FPS:
            return str(int(n)) if n == int(n) else text
    raise ValueError(f'Frame rate must be keep, a number up to {MAX_FPS}, or a multiplier like x2.')


Fps = Annotated[str, BeforeValidator(_clean_fps)]


def resolve_fps(choice, source_fps: float) -> float | None:
    """The frame rate to write, or None when the clip should keep its own.

    'keep' changes nothing. A multiplier ('x2' … 'x12') multiplies the source rate. A number is an absolute target;
    if it is not above the source (picking 60 on a 60 fps clip, say) the next real step is used — max(60, source x2) —
    so frame generation never hands back the same or a lower rate. Capped at MAX_FPS."""
    if choice is None:
        return None
    text = f'{choice:g}' if isinstance(choice, (int, float)) and not isinstance(choice, bool) else str(choice).strip().lower()
    if not text or text == 'keep':
        return None
    src = float(source_fps or 0)
    if src <= 0:
        return None
    if text.startswith('x'):
        target = src * float(text[1:])
    else:
        target = float(text)
        if target <= src + 0.5:
            target = max(60.0, src * 2.0)
    target = min(float(MAX_FPS), target)
    if target <= src + 0.5:
        return None
    return round(target, 3)


def out_frame_count(frames: int, source_fps: float, out_fps: float, slowmo: int = 1) -> int:
    """Real frames an interpolated pass writes: N + (N-1)(k-1) where k = out_fps x slowmo / source_fps.

    The interpolator adds frames *between* existing ones — there is no frame after the last one — so a 982-frame clip
    at 2x gives 1,963 frames, not 1,964, and 6x gives 5,887, not 5,892. k <= 1 leaves the clip untouched."""
    n = max(1, int(frames or 1))
    if source_fps <= 0:
        return n
    k = (float(out_fps or source_fps) * max(1, int(slowmo or 1))) / float(source_fps)
    if k <= 1 + 1e-9:
        return n
    return max(n, int(round(n + (n - 1) * (k - 1.0))))
# Clip limit for Boost Best (SeedVR2-3B). Set from the T4 timing spike.
BEST_MAX_SECONDS = 15
# Photos ignore the output size: factor x bigger, up to this many pixels on the long side.
MAX_IMAGE_SIDE = 8192
# Slow motion makes a clip longer; TikTok's longest upload is 10 minutes.
SLOWMO_MAX_SECONDS = 600
# Upscaling models by style and factor. All-round, Faces and Anime use Real-ESRGAN's compact models (about 10x
# faster on a T4, measured 2026-11-30), whose x4 output is resized for 2x (Real-ESRGAN's own --outscale behaviour).
# Max detail is the full-size RRDB model (x4plus, and the real x2 model for 2x): the most detail, about 10x slower.
# A clip that needs at most 2x (the target is at most twice the source) uses a native x2 model where one exists, so the
# net never makes 4x pixels that are shrunk again. Anime has Real-ESRGAN's own x2 compact model; real footage has no
# permissively licensed native x2 model, so All-round and Faces keep the x4 compact model (see README).
_STYLE_MODELS = {'allround': {2: 'general', 4: 'general'}, 'faces': {2: 'general', 4: 'general'},
                 'anime': {2: 'anime-x2', 4: 'anime'},
                 'anime6b': {2: 'anime-x2', 4: 'anime6b'},
                 'natural': {2: 'nmdk', 4: 'nmdk'},
                 'detail': {2: 'x2plus', 4: 'ultrasharp'},
                 'proteus': {2: 'x2plus', 4: 'x4plus'}}
MODEL_SCALE = {'x2plus': 2, 'anime-x2': 2}  # every other upscaler is x4
# Model parity with the third-party "Void AEP" Colab (voidaep.dev): its
# MODEL="Proteus" = the full-detail real-footage net here (`proteus` -> x4plus /
# x2plus), and INTERPOLATION_MODEL="Apollo" = RIFE (`apollo` alias below). We ship
# the open equivalents (Real-ESRGAN + Practical-RIFE) instead of their compiled blob.


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


Slider = Field(0, ge=0, le=100)


class Cleanup(_Strict):
    """The clean-up sliders, 0-100 each. Detail is the v1 'Recover detail' blend."""
    compression: int = Slider
    noise: int = Slider
    sharpen: int = Slider
    detail: int = Field(45, ge=0, le=100)
    deblur: int = Slider
    dehalo: int = Slider

    @property
    def cleaning(self) -> bool:
        """A model pass at the source size is needed."""
        return bool(self.compression or self.noise or self.deblur)

    @property
    def finishing(self) -> bool:
        return bool(self.sharpen or self.dehalo)


class Export(_Strict):
    encoder: Literal['auto', 'h264', 'h265', 'h265_10', 'prores'] = 'auto'
    prores: Literal['proxy', 'lt', 'standard', 'hq'] = 'hq'
    quality: Literal['draft', 'balanced', 'high', 'master'] = 'high'
    container: Literal['auto', 'mp4', 'mov', 'mkv'] = 'auto'
    keep_audio: bool = True

    @model_validator(mode='after')
    def _prores_container(self):
        if self.encoder == 'prores' and self.container == 'mp4':
            raise ValueError('ProRes saves as MOV or MKV.')
        return self


class BoostSettings(_Strict):
    quality: Quality = 'best'
    speed: Literal['fast', 'best'] = 'fast'
    size: Size = '4K'
    fps: Fps = '60'
    style: Style = 'allround'
    scale: Scale = 4
    faces: bool = True
    cleanup: Cleanup = Field(default_factory=lambda: Cleanup(noise=50))
    export: Export = Field(default_factory=Export)


class CrispSettings(_Strict):
    quality: Quality = 'best'
    size: Size = '4K'
    style: Style = 'allround'
    scale: Scale = 4
    cleanup: Cleanup = Field(default_factory=Cleanup)
    export: Export = Field(default_factory=Export)


class GlideSettings(_Strict):
    quality: Quality = 'best'
    fps: Fps = '60'
    model: Literal['rife', 'film', 'apollo', 'chronos'] = 'rife'
    slowmo: Literal[1, 2, 4, 8] = 1
    dedupe: bool = False
    export: Export = Field(default_factory=Export)

    @model_validator(mode='after')
    def _something_to_do(self):
        if self.fps == 'keep' and self.slowmo == 1 and not self.dedupe:
            raise ValueError('Nothing to change: pick 60 or 120, slow motion or Replace duplicate frames.')
        return self


class TopazSettings(_Strict):
    """Topaz Video AI engine (Linux beta, the member's own licensed copy): model id from its models folder."""
    model: str = 'prob-4'
    scale: Literal[1, 2, 4] = 1
    size: TopazSize = 'source'
    fps: Fps = 'keep'
    slowmo: Literal[1, 2, 4, 8] = 1
    export: Export = Field(default_factory=Export)

    @field_validator('model')
    @classmethod
    def _model(cls, v):
        v = str(v or '').strip().lower()
        if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', v):
            raise ValueError('Pick a Topaz model from the list.')
        return v

    @model_validator(mode='after')
    def _one_timing(self):
        if self.fps != 'keep' and self.slowmo > 1:
            raise ValueError('Pick either a higher frame rate or slow motion, not both.')
        return self


class ProteusSettings(_Strict):
    """Decrypted upscalers (2x) — Proteus 4 or Iris 3 on ONNX Runtime. Sliders 0-100 (Anti-Alias/Deblur -100..100)."""
    model: Literal['proteus', 'iris'] = 'proteus'
    speed: Literal['fast', 'balanced', 'quality'] = 'fast'
    preblur: int = Field(0, ge=-100, le=100)
    noise: int = Field(50, ge=0, le=100)
    details: int = Field(50, ge=0, le=100)
    halo: int = Field(50, ge=0, le=100)
    sharpen: int = Field(50, ge=0, le=100)
    compression: int = Field(50, ge=0, le=100)
    export: Export = Field(default_factory=Export)


class MotionSettings(_Strict):
    """Decrypted frame interpolation — Apollo 8 or Chronos 2 on ONNX Runtime (higher fps or slow motion)."""
    model: Literal['apollo', 'chronos'] = 'apollo'
    fps: Fps = 'keep'
    slowmo: Literal[1, 2, 4, 8] = 1
    export: Export = Field(default_factory=Export)

    @model_validator(mode='after')
    def _something_to_do(self):
        if self.fps == 'keep' and self.slowmo == 1:
            raise ValueError('Nothing to change: pick a higher frame rate or slow motion.')
        return self


# The upscaling net works at a fixed 256x352 tile. Preparing the source smaller cuts tile count quadratically;
# the result is still enlarged to the requested 2x size by the writer.
PROTEUS_CAPS = {'fast': 540, 'balanced': 720, 'quality': None}


def proteus_input_cap(speed: str) -> int | None:
    return PROTEUS_CAPS.get(str(speed or '').strip().lower(), PROTEUS_CAPS['fast'])


TOOL_NAMES = ('proteus', 'motion')
_MODELS = {'proteus': ProteusSettings, 'motion': MotionSettings}


def parse_settings(tool: str, raw: dict) -> BaseModel:
    cls = _MODELS.get(tool)
    if cls is None:
        raise ValueError(f'Unknown tool: {tool}')
    try:
        return cls.model_validate(raw or {})
    except ValidationError as e:
        first = e.errors()[0]
        own = (first.get('ctx') or {}).get('error')
        if first['type'] == 'value_error' and isinstance(own, ValueError):
            raise ValueError(str(own)) from None  # our own validators' plain sentences
        field = '.'.join(str(p) for p in first['loc']) or 'settings'
        raise ValueError(f'That {field} setting is not allowed.') from None


def target_size(src_w: int, src_h: int, size: str) -> tuple[int, int]:
    short = SHORT_SIDE[size]
    if src_w <= src_h:
        w, h = short, round(src_h * short / src_w)
    else:
        w, h = round(src_w * short / src_h), short
    return w - w % 2, h - h % 2


def _even(n: float) -> int:
    return max(2, int(round(n)) // 2 * 2)


def output_size(src_w: int, src_h: int, size: str, scale: int, image: bool = False) -> tuple[int, int]:
    """The final frame. Videos: short side = min(size, source short side x factor). Photos: factor x, long side <= 8192."""
    if image:  # PNG has no even-size rule, so a photo keeps every pixel
        if scale == 1:
            return src_w, src_h
        f = min(scale, MAX_IMAGE_SIDE / max(src_w, src_h))
        return max(1, round(src_w * f)), max(1, round(src_h * f))
    short = min(src_w, src_h)
    new_short = min(SHORT_SIDE[size], short * scale)
    if new_short == short:
        return _even(src_w), _even(src_h)
    f = new_short / short
    return _even(src_w * f), _even(src_h * f)


def needed_factor(src_w: int, src_h: int, out: tuple[int, int]) -> float:
    """How many times bigger the final frame is than the source (the larger of the two sides)."""
    return max(out[0] / src_w, out[1] / src_h)


def upscale_model(style: str, scale: int, needed: float | None = None) -> str:
    """The upscaler for a look. `needed` is the factor the clip really needs (needed_factor): up to 2x takes the native x2
    model, more takes the x4 one. Max detail keeps following the scale asked for. Without `needed` the asked scale decides."""
    factor = scale if needed is None or style == 'detail' else needed
    return _STYLE_MODELS[style][2 if factor <= 2 + 1e-9 else 4]
