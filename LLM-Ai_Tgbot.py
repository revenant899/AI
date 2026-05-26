import os
import logging
import importlib.util
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

# Імпортуємо функцію з файлу з дефісом у назві
spec = importlib.util.spec_from_file_location(
    "llm_ai_module",
    os.path.join(os.path.dirname(__file__), "LLm-Ai.py"),
)
llm_ai = importlib.util.module_from_spec(spec)
spec.loader.exec_module(llm_ai)
get_ai_response = llm_ai.get_ai_response

# Заміни на свій токен Telegram бота
TELEGRAM_TOKEN = os.getenv("tgtoken", "TELEGRAM_TOKEN = ........")

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Привіт! Я простий Telegram-інтерфейс до AI. Напиши будь-що, і я відповім.")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Напиши будь-який запит, і я передам його AI. Для виходу просто припини писати боту.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_text = update.message.text.strip()
    if not user_text:
        return

    await update.message.reply_text("Думаю...")

    ai_reply = get_ai_response(user_text)
    await update.message.reply_text(ai_reply)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error(msg="Exception while handling an update:", exc_info=context.error)
    if isinstance(update, Update) and update.message:
        await update.message.reply_text("Сталася помилка. Спробуйте ще раз пізніше.")


def main() -> None:
    if TELEGRAM_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN" or not TELEGRAM_TOKEN:
        raise RuntimeError(
            "Будь ласка, встановіть TELEGRAM_TOKEN або впишіть свій токен у файл LLM-Ai_Tgbot.py."
        )

    application = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_error_handler(error_handler)

    logger.info("Telegram bot started")
    application.run_polling()


if __name__ == "__main__":
    main()
