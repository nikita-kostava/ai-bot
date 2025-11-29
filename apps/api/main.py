"""
Telegram бот голосового ассистента с фидбеком и fine-tuning
"""
import os
import sys
import asyncio
import tempfile
import uuid
from datetime import datetime
from typing import Optional, List, Dict

from loguru import logger
from pydantic_settings import BaseSettings
import yaml

# Telegram
from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message, Voice, Document, CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.filters import Command
from aiogram.enums import ParseMode

# Импорты сервисов
from apps.asr.whisper_service import WhisperService
from apps.llm.service import LLMService
from apps.rag.retriever import RAGRetriever
from apps.feedback.storage import FeedbackStorage
from apps.numerology.calculator import (
    NumerologyCalculator,
    extract_date_from_text,
    extract_two_dates_from_text
)


# ============ Читаем конфиг напрямую из .env ============
def read_env_value(key: str, default: str = "") -> str:
    """Читает значение из .env файла"""
    try:
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(f"{key}="):
                    return line.split("=", 1)[1].strip()
    except:
        pass
    return default

TELEGRAM_TOKEN = read_env_value("TELEGRAM_TOKEN")

# Список админов
ADMIN_IDS: List[int] = []
admin_ids_str = read_env_value("TELEGRAM_ADMIN_IDS", "")
if admin_ids_str:
    ADMIN_IDS = [int(x.strip()) for x in admin_ids_str.split(",") if x.strip().isdigit()]

print(f"🔑 TELEGRAM_TOKEN: {TELEGRAM_TOKEN[:20] if TELEGRAM_TOKEN else 'НЕ НАЙДЕН'}...")
print(f"👑 Админы: {ADMIN_IDS if ADMIN_IDS else 'не заданы'}")
# ========================================================


class Settings(BaseSettings):
    """Настройки приложения"""
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "voice_assistant"
    postgres_user: str = "postgres"
    postgres_password: str = "admin"
    qdrant_url: str = "http://localhost:6333"
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        extra = "ignore"


# Глобальные переменные
settings = Settings()
services = {}
router = Router()

# Хранилище ожидающих коррекций {user_id: {dialog_id, question, bad_answer}}
pending_corrections: Dict[int, Dict] = {}

# Флаг работающего fine-tuning
finetune_running = False


def is_admin(user_id: int) -> bool:
    return user_id in ADMIN_IDS


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def setup_logging():
    os.makedirs("logs", exist_ok=True)
    logger.remove()
    logger.add(
        "logs/bot.log",
        rotation="500 MB",
        retention="30 days",
        level=settings.log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>"
    )
    logger.add(
        sys.stdout,
        level=settings.log_level,
        colorize=True,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>"
    )


async def init_services():
    """Инициализация всех сервисов"""
    global services
    
    logger.info("🚀 Инициализация сервисов...")
    
    try:
        models_config = load_config("configs/models.yaml")
        retriever_config = load_config("configs/retriever.yaml")
        
        logger.info("🎤 Загрузка ASR (Whisper)...")
        services['asr'] = WhisperService(models_config['asr'])
        
        logger.info("🧠 Загрузка LLM...")
        services['llm'] = LLMService(models_config['llm'])
        
        logger.info("📚 Загрузка RAG...")
        services['rag'] = RAGRetriever(
            qdrant_url=settings.qdrant_url,
            embed_config=models_config['embeddings'],
            retriever_config=retriever_config
        )
        
        logger.info("💾 Подключение к PostgreSQL...")
        services['feedback'] = FeedbackStorage(
            host=settings.postgres_host,
            port=settings.postgres_port,
            database=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password
        )
        
        # Подключаем загрузчик истории (ЛИМИТ 2!)
        def history_loader(session_id: str):
            return services['feedback'].get_dialog_history(session_id, limit=2)
        
        services['llm'].set_history_loader(history_loader)
        logger.info("🧠 История диалогов подключена к LLM (лимит: 2)")
        
        logger.success("✅ Все сервисы инициализированы!")
        
    except Exception as e:
        logger.error(f"❌ Ошибка инициализации: {e}")
        raise


async def shutdown_services():
    logger.info("Остановка сервисов...")
    if 'feedback' in services:
        services['feedback'].close()
    logger.info("👋 Сервисы остановлены")


# ============ Кнопки фидбека ============

def get_feedback_keyboard(dialog_id: int) -> InlineKeyboardMarkup:
    """Клавиатура для фидбека (только для админов)"""
    return InlineKeyboardMarkup(inline_keyboard=[
        [
            InlineKeyboardButton(text="👍 Хорошо", callback_data=f"fb_good_{dialog_id}"),
            InlineKeyboardButton(text="👎 Плохо", callback_data=f"fb_bad_{dialog_id}")
        ]
    ])


# ============ Обработка запросов ============

def detect_numerology_request(text: str) -> dict:
    """
    Определяет тип нумерологического запроса
    
    Returns:
        {'type': 'single'/'compare'/'none', 'date1': ..., 'date2': ...}
    """
    text_lower = text.lower()
    
    # Ключевые слова для расчётов
    calc_keywords = [
        'расчёт', 'рассчитай', 'расчет', 'посчитай', 'вычисли',
        'моя дата', 'родился', 'родилась', 'день рождения',
        'точка роста', 'талант', 'интерес души', 'профессия',
        'число судьбы', 'нумерологический', 'нумерология'
    ]
    
    # Ключевые слова для сравнения
    compare_keywords = [
        'совместимость', 'сравни', 'сравнение', 'подходим',
        'совпадение', 'совпадают', 'вместе', 'пара', 'партнёр',
        'отношения между', 'наши даты'
    ]
    
    # Проверяем на сравнение
    is_compare = any(kw in text_lower for kw in compare_keywords)
    
    # Извлекаем даты
    date1, date2 = extract_two_dates_from_text(text)
    
    if is_compare and date1 and date2:
        return {'type': 'compare', 'date1': date1, 'date2': date2}
    
    if date1:
        # Проверяем нужен ли расчёт
        has_calc_keyword = any(kw in text_lower for kw in calc_keywords)
        
        # Если есть дата и ключевое слово ИЛИ просто дата без контекста
        if has_calc_keyword or len(text.split()) < 10:
            return {'type': 'single', 'date1': date1, 'date2': None}
    
    return {'type': 'none', 'date1': None, 'date2': None}


def format_numerology_result(result: dict, calc_type: str) -> str:
    """Форматирует результат расчёта для отправки пользователю"""
    calc = NumerologyCalculator()
    
    if calc_type == 'single':
        return (
            f"🔮 Твой нумерологический расчёт:\n\n"
            f"📅 Дата: {result['date']}\n\n"
            f"🌱 Точка роста: {result['growth_point']}\n"
            f"Твой путь к успеху и развитию\n\n"
            f"✨ Скрытый талант: {result['hidden_talent']}\n"
            f"Уникальная способность с рождения\n\n"
            f"💫 Интерес души: {result['soul_interest']}\n"
            f"Глубинные стремления и увлечения\n\n"
            f"💼 Число профессии: {result['profession']}\n"
            f"Направление для карьеры\n\n"
            f"Хочешь узнать подробнее о каком-то числе? Просто спроси!"
        )
    
    return calc.format_compatibility_result(result)


async def process_text_query(
    text: str,
    user_id: str,
    session_id: str,
    use_rag: bool = True
) -> tuple[str, int]:
    """
    Обработка текстового запроса
    
    Returns:
        (ответ, dialog_id)
    """
    try:
        # 🔢 ПРОВЕРЯЕМ НУМЕРОЛОГИЧЕСКИЙ ЗАПРОС
        num_request = detect_numerology_request(text)
        calc = NumerologyCalculator()
        numerology_context = None
        
        if num_request['type'] == 'single':
            # Расчёт для одного человека
            result = calc.full_calculation(num_request['date1'])
            if result:
                formatted = format_numerology_result(result, 'single')
                logger.info(f"🔢 Нумерология: расчёт для {num_request['date1']}")
                
                # Сохраняем в БД
                dialog_id = -1
                try:
                    dialog_id = services['feedback'].save_dialog(
                        session_id=session_id,
                        user_text=text,
                        llm_response=formatted
                    )
                except:
                    pass
                
                return formatted, dialog_id
        
        elif num_request['type'] == 'compare':
            # Сравнение двух людей
            result = calc.compare_compatibility(num_request['date1'], num_request['date2'])
            if result:
                formatted = f"🔮 Анализ совместимости:\n\n{calc.format_compatibility_result(result)}"
                logger.info(f"🔢 Нумерология: сравнение {num_request['date1']} и {num_request['date2']}")
                
                dialog_id = -1
                try:
                    dialog_id = services['feedback'].save_dialog(
                        session_id=session_id,
                        user_text=text,
                        llm_response=formatted
                    )
                except:
                    pass
                
                return formatted, dialog_id
        
        # Если есть дата но нужен контекст — добавляем результат расчёта в контекст для LLM
        if num_request['date1']:
            result = calc.full_calculation(num_request['date1'])
            if result:
                numerology_context = (
                    f"РЕЗУЛЬТАТЫ РАСЧЁТА для даты {result['date']}:\n"
                    f"- Точка роста: {result['growth_point']}\n"
                    f"- Скрытый талант: {result['hidden_talent']}\n"
                    f"- Интерес души: {result['soul_interest']}\n"
                    f"- Число профессии: {result['profession']}\n"
                )
        
        # RAG
        context_text = None
        if use_rag and services.get('rag'):
            results = await services['rag'].retrieve(text, top_k=2)
            if results:
                context_text = services['rag'].format_context(results)
                logger.info(f"📚 RAG: найдено {len(results)} чанков")
        
        # Объединяем контексты
        if numerology_context:
            if context_text:
                context_text = numerology_context + "\n\n" + context_text
            else:
                context_text = numerology_context
        
        # LLM
        llm_response = await services['llm'].generate(
            user_message=text,
            context=context_text,
            session_id=session_id,
            max_history=2
        )
        
        response_text = llm_response['text']
        
        # Сохранение в БД
        dialog_id = -1
        try:
            dialog_id = services['feedback'].save_dialog(
                session_id=session_id,
                user_text=text,
                llm_response=response_text,
                llm_latency_ms=llm_response.get('latency_ms'),
                llm_tokens_input=llm_response.get('tokens_input'),
                llm_tokens_output=llm_response.get('tokens_output')
            )
        except Exception as e:
            logger.warning(f"Не удалось сохранить диалог: {e}")
        
        logger.info(f"✅ Ответ: {response_text[:50]}...")
        return response_text, dialog_id
        
    except Exception as e:
        logger.error(f"Ошибка обработки: {e}", exc_info=True)
        return f"❌ Ошибка: {str(e)}", -1


async def transcribe_voice(audio_path: str) -> Optional[str]:
    try:
        asr_result = await services['asr'].transcribe(audio_path)
        return asr_result['text']
    except Exception as e:
        logger.error(f"Ошибка ASR: {e}")
        return None


async def index_document_file(file_path: str, filename: str) -> tuple[bool, str]:
    try:
        file_size = os.path.getsize(file_path)
        doc_id = services['feedback'].save_document(
            title=filename,
            source_path=file_path,
            file_size=file_size,
            content_type="text/plain"
        )
        
        await services['rag'].index_document(file_path, doc_id)
        stats = services['rag'].get_collection_stats()
        
        # Убираем спецсимволы из имени файла для сообщения
        safe_filename = filename.replace('_', ' ').replace('*', '')
        return True, f"✅ Документ '{safe_filename}' проиндексирован!\n📊 Всего в базе: {stats.get('points_count', '?')} чанков"
    except Exception as e:
        logger.error(f"Ошибка индексации: {e}")
        return False, f"❌ Ошибка: {str(e)}"


# ============ Fine-tuning ============

async def run_finetune(bot: Bot, chat_id: int):
    """Запуск fine-tuning на накопленных коррекциях"""
    global finetune_running
    
    if finetune_running:
        await bot.send_message(chat_id, "⚠️ Fine-tuning уже запущен!")
        return
    
    finetune_running = True
    
    try:
        await bot.send_message(chat_id, "🔄 Начинаю fine-tuning...\n\nЭто может занять долгое время на CPU.")
        
        # Получаем коррекции из БД
        corrections = services['feedback'].get_corrections_for_training()
        
        if not corrections or len(corrections) < 5:
            await bot.send_message(
                chat_id, 
                f"⚠️ Недостаточно данных для обучения!\n"
                f"Сейчас коррекций: {len(corrections) if corrections else 0}\n"
                f"Минимум нужно: 5"
            )
            finetune_running = False
            return
        
        await bot.send_message(chat_id, f"📊 Найдено {len(corrections)} коррекций для обучения")
        
        # Подготовка данных
        await bot.send_message(chat_id, "📝 Подготовка данных...")
        
        training_data = []
        for corr in corrections:
            training_data.append({
                "instruction": corr['question'],
                "input": "",
                "output": corr['correct_answer']
            })
        
        # Сохраняем в файл
        import json
        os.makedirs("data/training", exist_ok=True)
        data_path = f"data/training/corrections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(data_path, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)
        
        await bot.send_message(chat_id, f"💾 Данные сохранены: {data_path}")
        
        # Запуск обучения
        await bot.send_message(
            chat_id, 
            "🚀 Запускаю LoRA fine-tuning...\n\n"
            "⏱ На CPU это займёт 1-4 часа в зависимости от количества данных.\n"
            "Я напишу когда закончу!"
        )
        
        # Запускаем в отдельном потоке чтобы не блокировать бота
        import threading
        
        def train_thread():
            try:
                from apps.training.finetune import run_lora_finetune
                
                result = run_lora_finetune(
                    data_path=data_path,
                    output_dir="models/adapters/latest",
                    num_epochs=3,
                    batch_size=1,
                    learning_rate=2e-4
                )
                
                asyncio.run(bot.send_message(
                    chat_id,
                    f"✅ Fine-tuning завершён!\n\n"
                    f"📁 Адаптер сохранён: models/adapters/latest\n"
                    f"📊 Обучено на {len(training_data)} примерах\n\n"
                    f"Перезапусти бота чтобы применить изменения."
                ))
                
            except Exception as e:
                logger.error(f"Ошибка fine-tuning: {e}", exc_info=True)
                asyncio.run(bot.send_message(chat_id, f"❌ Ошибка fine-tuning:\n{str(e)}"))
            
            finally:
                global finetune_running
                finetune_running = False
        
        thread = threading.Thread(target=train_thread, daemon=True)
        thread.start()
        
    except Exception as e:
        logger.error(f"Ошибка запуска fine-tuning: {e}", exc_info=True)
        await bot.send_message(chat_id, f"❌ Ошибка: {str(e)}")
        finetune_running = False


# ============ Telegram хендлеры ============

@router.message(Command("start"))
async def cmd_start(message: Message):
    user_name = message.from_user.first_name or "друг"
    user_id = message.from_user.id
    
    admin_note = ""
    if is_admin(user_id):
        admin_note = "\n\n👑 Ты админ!\nПосле каждого ответа увидишь кнопки 👍/👎 для обучения бота."
    
    await message.answer(
        f"👋 Привет, {user_name}!\n\n"
        f"Я консультант по мультинумерологии. Задай свой вопрос!\n\n"
        f"🎤 Можешь отправить голосовое сообщение.\n"
        f"/help — помощь"
        f"{admin_note}"
    )


@router.message(Command("help"))
async def cmd_help(message: Message):
    user_id = message.from_user.id
    
    admin_help = ""
    if is_admin(user_id):
        admin_help = (
            "\n\n👑 Команды админа:\n"
            "/admin — загрузка документов\n"
            "/docs — список документов\n"
            "/stats — статистика\n"
            "/corrections — список коррекций\n"
            "/finetune — запустить дообучение\n"
        )
    
    await message.answer(
        "🔮 Мультинумерология бот\n\n"
        "Как пользоваться:\n"
        "• Напиши свою дату рождения — получишь расчёт\n"
        "• Напиши две даты — сравню совместимость\n"
        "• Задай вопрос про нумерологию — отвечу!\n\n"
        "Команды:\n"
        "/calc 15.03.1990 — быстрый расчёт\n"
        "/clear — очистить историю\n"
        "/status — статус сервисов"
        f"{admin_help}"
    )


@router.message(Command("clear"))
async def cmd_clear(message: Message):
    user_id = str(message.from_user.id)
    session_id = f"tg_{user_id}"
    
    if 'llm' in services:
        services['llm'].clear_session(session_id)
    
    await message.answer("🧹 История очищена!")


@router.message(Command("calc"))
async def cmd_calc(message: Message):
    """Команда для расчёта нумерологии"""
    text = message.text.replace("/calc", "").strip()
    
    if not text:
        await message.answer(
            "🔮 Нумерологический калькулятор\n\n"
            "Отправь дату рождения для расчёта:\n"
            "/calc 15.03.1990\n\n"
            "Или для сравнения двух дат:\n"
            "/calc 15.03.1990 и 20.05.1985"
        )
        return
    
    calc = NumerologyCalculator()
    
    # Проверяем на сравнение
    date1, date2 = extract_two_dates_from_text(text)
    
    if date1 and date2:
        # Сравнение
        result = calc.compare_compatibility(date1, date2)
        if result:
            response = f"🔮 Анализ совместимости:\n\n{calc.format_compatibility_result(result)}"
            await message.answer(response)
        else:
            await message.answer("❌ Не удалось распознать даты")
    elif date1:
        # Один человек
        result = calc.full_calculation(date1)
        if result:
            response = format_numerology_result(result, 'single')
            await message.answer(response)
        else:
            await message.answer("❌ Не удалось распознать дату")
    else:
        await message.answer(
            "❌ Не нашёл дату в сообщении.\n\n"
            "Формат: /calc 15.03.1990"
        )


@router.message(Command("status"))
async def cmd_status(message: Message):
    status_lines = []
    for key, name in [('asr', '🎤 ASR'), ('llm', '🧠 LLM'), ('rag', '📚 RAG'), ('feedback', '💾 БД')]:
        status_lines.append(f"{'✅' if services.get(key) else '❌'} {name}")
    
    # Статистика коррекций
    try:
        corr_count = services['feedback'].get_corrections_count()
        status_lines.append(f"\n📝 Коррекций для обучения: {corr_count}")
    except:
        pass
    
    await message.answer("📊 Статус:\n\n" + "\n".join(status_lines))


@router.message(Command("admin"))
async def cmd_admin(message: Message):
    if not is_admin(message.from_user.id):
        await message.answer("⛔ Нет доступа")
        return
    
    await message.answer(
        "👑 Панель админа\n\n"
        "📄 Отправь TXT/PDF файл для добавления в базу знаний\n\n"
        "Команды:\n"
        "/docs — документы\n"
        "/stats — статистика RAG\n"
        "/corrections — список коррекций\n"
        "/finetune — запустить дообучение"
    )


@router.message(Command("docs"))
async def cmd_docs(message: Message):
    if not is_admin(message.from_user.id):
        await message.answer("⛔ Нет доступа")
        return
    
    try:
        documents = services['feedback'].get_documents(limit=20)
        
        if not documents:
            await message.answer("📭 База пуста. Отправь файл для добавления.")
            return
        
        doc_list = []
        for doc in documents:
            title = doc.get('title', 'Без названия')[:30]
            # Убираем спецсимволы Markdown
            title = title.replace('*', '').replace('_', ' ').replace('`', '')
            chunks = doc.get('chunk_count', 0)
            doc_list.append(f"• {title} ({chunks} чанков)")
        
        await message.answer(f"📚 Документы ({len(documents)}):\n\n" + "\n".join(doc_list))
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")


@router.message(Command("stats"))
async def cmd_stats(message: Message):
    if not is_admin(message.from_user.id):
        await message.answer("⛔ Нет доступа")
        return
    
    try:
        rag_stats = services['rag'].get_collection_stats()
        corr_count = services['feedback'].get_corrections_count()
        
        await message.answer(
            "📊 Статистика:\n\n"
            f"📦 Чанков в RAG: {rag_stats.get('points_count', '?')}\n"
            f"📝 Коррекций: {corr_count}\n"
            f"🔄 Статус RAG: {rag_stats.get('status', '?')}"
        )
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")


@router.message(Command("corrections"))
async def cmd_corrections(message: Message):
    """Показать список коррекций"""
    if not is_admin(message.from_user.id):
        await message.answer("⛔ Нет доступа")
        return
    
    try:
        corrections = services['feedback'].get_corrections_for_training(limit=10)
        
        if not corrections:
            await message.answer("📭 Коррекций пока нет.\n\nНажимай 👎 на плохие ответы и пиши как правильно!")
            return
        
        text = f"📝 Последние коррекции ({len(corrections)}):\n\n"
        
        for i, corr in enumerate(corrections[:5], 1):
            q = corr['question'][:50] + "..." if len(corr['question']) > 50 else corr['question']
            a = corr['correct_answer'][:50] + "..." if len(corr['correct_answer']) > 50 else corr['correct_answer']
            # Убираем спецсимволы
            q = q.replace('*', '').replace('_', ' ')
            a = a.replace('*', '').replace('_', ' ')
            text += f"{i}. В: {q}\n   О: {a}\n\n"
        
        total = services['feedback'].get_corrections_count()
        text += f"Всего коррекций: {total}"
        
        await message.answer(text)
        
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")


@router.message(Command("finetune"))
async def cmd_finetune(message: Message, bot: Bot):
    """Запустить fine-tuning"""
    if not is_admin(message.from_user.id):
        await message.answer("⛔ Нет доступа")
        return
    
    await run_finetune(bot, message.chat.id)


# ============ Callback обработчики (кнопки) ============

@router.callback_query(F.data.startswith("fb_good_"))
async def callback_feedback_good(callback: CallbackQuery):
    """Обработка 👍"""
    dialog_id = int(callback.data.split("_")[2])
    
    try:
        services['feedback'].save_feedback(
            dialog_id=dialog_id,
            rating=1,
            feedback_type="positive"
        )
        await callback.answer("👍 Спасибо за отзыв!")
        await callback.message.edit_reply_markup(reply_markup=None)
    except Exception as e:
        await callback.answer(f"Ошибка: {e}")


@router.callback_query(F.data.startswith("fb_bad_"))
async def callback_feedback_bad(callback: CallbackQuery):
    """Обработка 👎 — запрашиваем правильный ответ"""
    user_id = callback.from_user.id
    dialog_id = int(callback.data.split("_")[2])
    
    try:
        # Получаем оригинальный вопрос из БД
        dialog = services['feedback'].get_dialog_by_id(dialog_id)
        
        if dialog:
            # Сохраняем в pending для ожидания коррекции
            pending_corrections[user_id] = {
                'dialog_id': dialog_id,
                'question': dialog['user_text'],
                'bad_answer': dialog['llm_response']
            }
            
            await callback.answer("👎 Понял, напиши как правильно!")
            await callback.message.edit_reply_markup(reply_markup=None)
            
            # Безопасный текст без Markdown
            question_preview = dialog['user_text'][:100].replace('*', '').replace('_', ' ')
            await callback.message.answer(f"✏️ Напиши правильный ответ:\n\nВопрос был: {question_preview}")
        else:
            await callback.answer("Диалог не найден")
            
    except Exception as e:
        logger.error(f"Ошибка обработки фидбека: {e}")
        await callback.answer(f"Ошибка: {e}")


# ============ Обработка файлов ============

@router.message(F.document)
async def handle_document(message: Message, bot: Bot):
    user_id = message.from_user.id
    
    if not is_admin(user_id):
        await message.answer("📄 Загрузка документов только для админов.")
        return
    
    document: Document = message.document
    filename = document.file_name or "unknown.txt"
    file_ext = os.path.splitext(filename)[1].lower()
    
    if file_ext not in ['.txt', '.pdf', '.md']:
        await message.answer(f"⚠️ Формат {file_ext} не поддерживается. Используй TXT, PDF или MD.")
        return
    
    safe_filename = filename.replace('_', ' ')
    await message.answer(f"📥 Загружаю: {safe_filename}...")
    
    try:
        file = await bot.get_file(document.file_id)
        os.makedirs("data/raw", exist_ok=True)
        
        file_path = os.path.join("data/raw", f"{uuid.uuid4()}_{filename}")
        await bot.download_file(file.file_path, file_path)
        
        # PDF конвертация
        if file_ext == '.pdf':
            await message.answer("📄 Конвертирую PDF...")
            try:
                import PyPDF2
                text_content = []
                with open(file_path, 'rb') as pdf_file:
                    for page in PyPDF2.PdfReader(pdf_file).pages:
                        text_content.append(page.extract_text())
                
                txt_path = file_path.replace('.pdf', '.txt')
                with open(txt_path, 'w', encoding='utf-8') as f:
                    f.write('\n\n'.join(text_content))
                file_path = txt_path
            except Exception as e:
                await message.answer(f"❌ Ошибка PDF: {e}")
                return
        
        await message.answer("🔄 Индексирую...")
        success, result = await index_document_file(file_path, filename)
        await message.answer(result)
        
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")


# ============ Обработка голосовых ============

@router.message(F.voice)
async def handle_voice(message: Message, bot: Bot):
    user_id = str(message.from_user.id)
    session_id = f"tg_{user_id}"
    
    await bot.send_chat_action(message.chat.id, "typing")
    
    try:
        voice: Voice = message.voice
        file = await bot.get_file(voice.file_id)
        
        temp_dir = tempfile.gettempdir()
        ogg_path = os.path.join(temp_dir, f"voice_{uuid.uuid4()}.ogg")
        wav_path = os.path.join(temp_dir, f"voice_{uuid.uuid4()}.wav")
        
        await bot.download_file(file.file_path, ogg_path)
        
        # Конвертация
        converted = False
        try:
            import subprocess
            result = subprocess.run(
                ['ffmpeg', '-i', ogg_path, '-ar', '16000', '-ac', '1', '-y', wav_path],
                capture_output=True, timeout=30
            )
            converted = result.returncode == 0
        except:
            pass
        
        audio_path = wav_path if converted else ogg_path
        transcription = await transcribe_voice(audio_path)
        
        # Удаление временных файлов
        for p in [ogg_path, wav_path]:
            if os.path.exists(p):
                try: os.remove(p)
                except: pass
        
        if not transcription:
            await message.answer("❌ Не удалось распознать. Попробуй ещё раз.")
            return
        
        await message.answer(f"🎤 {transcription}")
        
        await bot.send_chat_action(message.chat.id, "typing")
        response, dialog_id = await process_text_query(transcription, user_id, session_id)
        
        # Для админов показываем кнопки фидбека
        if is_admin(int(user_id)) and dialog_id > 0:
            await message.answer(response, reply_markup=get_feedback_keyboard(dialog_id))
        else:
            await message.answer(response)
        
    except Exception as e:
        await message.answer(f"❌ Ошибка: {e}")


# ============ Обработка текста ============

@router.message(F.text)
async def handle_text(message: Message, bot: Bot):
    user_id = message.from_user.id
    user_id_str = str(user_id)
    session_id = f"tg_{user_id_str}"
    text = message.text
    
    if not text or text.startswith('/'):
        return
    
    # Проверяем, ожидаем ли коррекцию от этого пользователя
    if user_id in pending_corrections:
        pending = pending_corrections.pop(user_id)
        
        try:
            # Сохраняем коррекцию
            services['feedback'].save_correction(
                dialog_id=pending['dialog_id'],
                question=pending['question'],
                bad_answer=pending['bad_answer'],
                correct_answer=text
            )
            
            # Безопасный текст
            q_safe = pending['question'][:50].replace('*', '').replace('_', ' ')
            t_safe = text[:50].replace('*', '').replace('_', ' ')
            
            await message.answer(
                "✅ Коррекция сохранена!\n\n"
                f"Вопрос: {q_safe}...\n"
                f"Твой ответ: {t_safe}...\n\n"
                "Когда накопится достаточно коррекций — запусти /finetune для дообучения."
            )
            return
            
        except Exception as e:
            logger.error(f"Ошибка сохранения коррекции: {e}")
            await message.answer(f"❌ Ошибка сохранения: {e}")
            return
    
    logger.info(f"📨 [{user_id}] {text[:50]}...")
    
    await bot.send_chat_action(message.chat.id, "typing")
    
    response, dialog_id = await process_text_query(text, user_id_str, session_id)
    
    # Для админов показываем кнопки фидбека
    if is_admin(user_id) and dialog_id > 0:
        await message.answer(response, reply_markup=get_feedback_keyboard(dialog_id))
    else:
        await message.answer(response)


# ============ Главная функция ============

async def main():
    setup_logging()
    
    logger.info("=" * 50)
    logger.info("🔮 МУЛЬТИНУМЕРОЛОГИЯ БОТ")
    logger.info("=" * 50)
    
    if not TELEGRAM_TOKEN:
        logger.error("❌ TELEGRAM_TOKEN не указан!")
        return
    
    await init_services()
    
    bot = Bot(token=TELEGRAM_TOKEN)
    dp = Dispatcher()
    dp.include_router(router)
    
    try:
        bot_info = await bot.get_me()
        logger.success(f"✅ Бот запущен: @{bot_info.username}")
    except Exception as e:
        logger.error(f"❌ Ошибка Telegram: {e}")
        return
    
    logger.info("🔄 Получаю сообщения...")
    
    try:
        await dp.start_polling(bot, allowed_updates=["message", "callback_query"])
    finally:
        await shutdown_services()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("👋 Остановка")
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)