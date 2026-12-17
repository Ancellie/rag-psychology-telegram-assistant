"""
TelegramBot: thin Telegram transport layer over RAGPipeline.

Responsibility: Telegram wiring only — receive an update, extract and
validate the text, hand it to RAGPipeline.answer(), send back
Answer.text. No retrieval, no prompt construction, no LLM-specific code
lives here; this module never imports Retriever, PromptBuilder, BaseLLM,
FAISS, or an embedder. Its only dependency into the RAG system is the
RAGPipeline contract (query in, Answer out), injected via the
constructor rather than built internally — same DI discipline as
RAGPipeline (Retriever/PromptBuilder/BaseLLM injected) and Retriever
(Embedder injected).

pipeline.answer() is synchronous and can take several seconds on a local
8B model. Every call to it runs through asyncio.to_thread() so the bot's
event loop stays free to keep handling other Telegram updates —
including sending typing actions — while one user's generation runs.

All logging goes through src/debug.py (debug_bot_*), never plain
print(): startup, shutdown, and per-message logs never include the full
message text, only chat_id, message length, and a short preview.
"""

import asyncio
import html
import re
import time

from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .. import debug
from ..rag.pipeline import RAGPipeline

START_MESSAGE = (
    "Hi! I'm an assistant for this psychology course. Ask me anything "
    "covered in the lessons and I'll answer based only on the course "
    "material — I'll tell you plainly if something isn't covered."
)

HELP_MESSAGE = (
    "Just send me a question about the course material, in any language "
    "you like, and I'll look it up in the lessons and answer.\n\n"
    "Commands:\n"
    "/start - short introduction\n"
    "/help - this message"
)

GENERIC_ERROR_MESSAGE = (
    "Sorry, something went wrong while processing your question. "
    "Please try again in a moment."
)

_TYPING_REFRESH_SECONDS = 4  # Telegram's typing indicator expires after ~5s
_MESSAGE_PREVIEW_CHARS = 80
_DEFAULT_MAX_MESSAGE_LENGTH = 4096

_FENCED_CODE_RE = re.compile(r"(?m)^\s*```.*$")
_HORIZONTAL_RULE_RE = re.compile(r"(?m)^\s*([-*_])(?:\s*\1){2,}\s*$")
_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+(.+?)\s*#*\s*$")
_TABLE_LINE_RE = re.compile(r"^\s*\|.+\|\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
_BULLET_RE = re.compile(r"(?m)^(\s*)[-*]\s+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_INLINE_CODE_RE = re.compile(r"`([^`\n<>]+)`")
_BOLD_ITALIC_RE = re.compile(r"(?<!\*)\*\*\*(?=\S)([^*\n<>]+?)(?<=\S)\*\*\*(?!\*)")
_BOLD_RE = re.compile(r"(?<!\*)\*\*(?=\S)([^\n<>]+?)(?<=\S)\*\*(?!\*)")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?=\S)([^*\n<>]+?)(?<=\S)\*(?!\*)")


def _heading_to_bold(match: re.Match[str]) -> str:
    title = match.group(1).strip()
    if title.startswith("**") and title.endswith("**") and len(title) > 4:
        title = title[2:-2].strip()
    return f"**{title}**"


def _convert_table_lines(text: str) -> str:
    lines: list[str] = []
    for line in text.split("\n"):
        if _TABLE_LINE_RE.match(line):
            if _TABLE_SEPARATOR_RE.match(line) and "-" in line:
                continue
            cells = [cell.strip() for cell in line.strip()[1:-1].split("|")]
            non_empty = [cell for cell in cells if cell]
            if non_empty:
                lines.append("• " + " — ".join(non_empty))
            continue
        lines.append(line)
    return "\n".join(lines)


def normalize_for_telegram(text: str) -> str:
    """
    Normalize LLM output into clean, Telegram-friendly Markdown/text:
    removes fenced code blocks, horizontal rules, headings, and Markdown
    tables, normalizes list bullets, and collapses excess blank lines.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _FENCED_CODE_RE.sub("", normalized)
    normalized = _HORIZONTAL_RULE_RE.sub("", normalized)
    normalized = _HEADING_RE.sub(_heading_to_bold, normalized)
    normalized = _convert_table_lines(normalized)
    normalized = _BULLET_RE.sub(r"\1• ", normalized)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def _split_by_separators(
    text: str, separators: tuple[str | None, ...], max_length: int
) -> list[str]:
    if not text:
        return []
    if len(text) <= max_length:
        return [text]
    if not separators:
        return [text[i : i + max_length] for i in range(0, len(text), max_length)]

    sep, rest = separators[0], separators[1:]
    parts = text.split() if sep is None else [p for p in text.split(sep) if p]
    joiner = " " if sep is None else sep

    chunks: list[str] = []
    current = ""

    for part in parts:
        if len(part) > max_length:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_by_separators(part, rest, max_length))
            continue

        if not current:
            current = part
        elif len(current) + len(joiner) + len(part) <= max_length:
            current = f"{current}{joiner}{part}"
        else:
            chunks.append(current)
            current = part

    if current:
        chunks.append(current)

    return chunks


def split_message(
    text: str, max_length: int = _DEFAULT_MAX_MESSAGE_LENGTH
) -> list[str]:
    """
    Split text into non-empty chunks of at most `max_length` characters,
    preferring paragraph, then line, then word boundaries, and hard-slicing
    only unbroken tokens that exceed `max_length`.
    """
    if max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_length:
        return [cleaned]

    return _split_by_separators(cleaned, ("\n\n", "\n", None), max_length)


def render_telegram_html(chunk: str) -> str:
    """
    Escape HTML special characters and convert supported inline Markdown
    (`code`, ***bold-italic***, **bold**, *italic*) into valid Telegram HTML.
    """
    escaped = html.escape(chunk, quote=False)
    rendered = _INLINE_CODE_RE.sub(r"<code>\1</code>", escaped)
    rendered = _BOLD_ITALIC_RE.sub(r"<b><i>\1</i></b>", rendered)
    rendered = _BOLD_RE.sub(r"<b>\1</b>", rendered)
    rendered = _ITALIC_RE.sub(r"<i>\1</i>", rendered)
    return rendered


def render_telegram_plain(chunk: str) -> str:
    """
    Strip paired inline Markdown markers for plain-text fallback when
    Telegram rejects HTML formatting.
    """
    plain = _INLINE_CODE_RE.sub(r"\1", chunk)
    plain = _BOLD_ITALIC_RE.sub(r"\1", plain)
    plain = _BOLD_RE.sub(r"\1", plain)
    plain = _ITALIC_RE.sub(r"\1", plain)
    return plain


class TelegramBot:
    """
    Usage:
        pipeline = build_default_pipeline()
        bot = TelegramBot(pipeline=pipeline, token=config.TELEGRAM_BOT_TOKEN)
        bot.run()
    """

    def __init__(
        self,
        pipeline: RAGPipeline,
        token: str,
        max_message_length: int = _DEFAULT_MAX_MESSAGE_LENGTH,
    ):
        if not token or not token.strip():
            raise ValueError(
                "TELEGRAM_BOT_TOKEN is missing or empty. Set it in config.py "
                "(or whatever environment/secret store config.py reads it "
                "from) before starting the bot."
            )
        if max_message_length <= 0:
            raise ValueError(
                f"max_message_length must be positive, got {max_message_length}"
            )

        self.pipeline = pipeline
        self.token = token
        self.max_message_length = max_message_length
        self.app: Application = (
            ApplicationBuilder()
            .token(self.token)
            .connect_timeout(15.0)
            .read_timeout(30.0)
            .post_init(self._on_startup)
            .post_shutdown(self._on_shutdown)
            .build()
        )
        self._register_handlers()

    def _register_handlers(self) -> None:
        self.app.add_handler(CommandHandler("start", self._handle_start))
        self.app.add_handler(CommandHandler("help", self._handle_help))
        self.app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_message)
        )
        # No handler is registered for photos, voice, stickers, documents,
        # etc. — python-telegram-bot simply drops updates with no matching
        # handler, which is exactly the desired "ignore non-text updates"
        # behavior without extra code.

    async def _on_startup(self, application: Application) -> None:
        debug.debug_bot_startup(application.bot.username)

    async def _on_shutdown(self, application: Application) -> None:
        debug.debug_bot_shutdown()

    async def _handle_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(START_MESSAGE)

    async def _handle_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(HELP_MESSAGE)

    async def _handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """
        The only handler that ever touches self.pipeline. Everything else
        in this class is Telegram plumbing (commands, startup/shutdown).

        Flat control flow: start typing, run the pipeline call, always
        clean up the typing task in `finally`. No nested try/except —
        the single try/except/finally below preserves the exact same
        behavior (reply with the generic error message and log on
        failure; reply with the answer on success) with one fewer level
        of nesting.
        """
        message = update.message
        if message is None or not message.text:
            return  # non-text update slipped through, or no message body

        text = message.text.strip()
        if not text:
            return

        chat_id = update.effective_chat.id
        preview = text[:_MESSAGE_PREVIEW_CHARS]
        debug.debug_bot_message(chat_id, len(text), preview)

        typing_task = asyncio.create_task(self._keep_typing(context, chat_id))
        start = time.perf_counter()
        try:
            answer = await asyncio.to_thread(self.pipeline.answer, text)
        except Exception as exc:
            debug.debug_bot_error(chat_id, exc)
            await message.reply_text(GENERIC_ERROR_MESSAGE)
            return
        finally:
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass

        latency = time.perf_counter() - start
        debug.debug_bot_response(chat_id, len(answer.text), latency)
        await self._send_answer(update, context, answer.text)

    async def _send_answer(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, text: str
    ) -> None:
        message = update.message
        chat_id = update.effective_chat.id
        normalized = normalize_for_telegram(text)
        chunks = split_message(normalized, max_length=self.max_message_length)
        if not chunks:
            await message.reply_text(GENERIC_ERROR_MESSAGE)
            return

        for index, chunk in enumerate(chunks):
            await self._send_chunk(
                message=message,
                context=context,
                chat_id=chat_id,
                html_text=render_telegram_html(chunk),
                plain_text=render_telegram_plain(chunk),
                is_reply=(index == 0),
            )

    async def _send_chunk(
        self,
        message,
        context: ContextTypes.DEFAULT_TYPE,
        chat_id: int,
        html_text: str,
        plain_text: str,
        is_reply: bool,
    ) -> None:
        send_fn = (
            (lambda body, **kw: message.reply_text(body, **kw))
            if is_reply
            else (
                lambda body, **kw: context.bot.send_message(
                    chat_id=chat_id, text=body, **kw
                )
            )
        )
        try:
            await send_fn(html_text, parse_mode=ParseMode.HTML)
        except BadRequest as exc:
            debug.debug_bot_error(chat_id, exc)
            await send_fn(plain_text)

    async def _keep_typing(self, context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> None:
        """
        Resend the typing action every _TYPING_REFRESH_SECONDS while
        generation runs. Telegram's own typing indicator expires after
        ~5s; a local 8B model routinely takes longer than that, so without
        this refresh the indicator would vanish partway through — which
        defeats the "immediate feedback while generating" goal for
        anything but the shortest answers.
        """
        try:
            while True:
                await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
                await asyncio.sleep(_TYPING_REFRESH_SECONDS)
        except asyncio.CancelledError:
            pass

    def run(self) -> None:
        """Start polling. Blocks until interrupted (e.g. Ctrl+C)."""
        self.app.run_polling(bootstrap_retries=5)