"""
Pydantic схемы для API
"""
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
from enum import Enum


class Platform(str, Enum):
    WEB = "web"
    TELEGRAM = "telegram"
    API = "api"


class FeedbackRating(int, Enum):
    NEGATIVE = -1
    NEUTRAL = 0
    POSITIVE = 1


class FeedbackType(str, Enum):
    ACCURACY = "accuracy"
    RELEVANCE = "relevance"
    TONE = "tone"
    OTHER = "other"


# ============ Запросы ============

class TextQueryRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Текстовый запрос пользователя")
    session_id: Optional[str] = Field(None, description="ID сессии для сохранения контекста")
    user_id: Optional[str] = Field(None, description="ID пользователя")
    use_rag: bool = Field(True, description="Использовать RAG для поиска в базе знаний")
    max_history: int = Field(10, ge=0, le=50, description="Сколько сообщений истории включить")


class AudioQueryRequest(BaseModel):
    session_id: Optional[str] = Field(None, description="ID сессии")
    user_id: Optional[str] = Field(None, description="ID пользователя")
    use_rag: bool = Field(True, description="Использовать RAG")
    return_audio: bool = Field(True, description="Вернуть аудио ответ (TTS)")
    language: str = Field("ru", description="Язык для ASR и TTS")


class FeedbackRequest(BaseModel):
    dialog_id: int = Field(..., description="ID диалога")
    rating: FeedbackRating = Field(..., description="Оценка: -1, 0, 1")
    feedback_type: Optional[FeedbackType] = Field(None, description="Тип фидбека")
    correction_text: Optional[str] = Field(None, max_length=5000, description="Предложенное исправление")
    comment: Optional[str] = Field(None, max_length=1000, description="Комментарий")


class DocumentUploadRequest(BaseModel):
    title: Optional[str] = Field(None, max_length=500, description="Название документа")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Дополнительные метаданные")
    auto_index: bool = Field(True, description="Автоматически проиндексировать после загрузки")


# ============ Ответы ============

class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    source: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DialogMetrics(BaseModel):
    asr_latency_ms: Optional[int] = None
    retrieval_latency_ms: Optional[int] = None
    llm_latency_ms: Optional[int] = None
    tts_latency_ms: Optional[int] = None
    total_latency_ms: Optional[int] = None
    
    asr_confidence: Optional[float] = None
    tokens_input: Optional[int] = None
    tokens_output: Optional[int] = None


class TextQueryResponse(BaseModel):
    dialog_id: int
    session_id: str
    response: str
    transcription: Optional[str] = None
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    metrics: DialogMetrics
    timestamp: datetime


class AudioQueryResponse(BaseModel):
    dialog_id: int
    session_id: str
    transcription: str
    response: str
    audio_url: Optional[str] = None
    audio_duration_sec: Optional[float] = None
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    metrics: DialogMetrics
    timestamp: datetime


class FeedbackResponse(BaseModel):
    feedback_id: int
    dialog_id: int
    rating: int
    message: str = "Спасибо за отзыв!"


class DocumentInfo(BaseModel):
    id: int
    title: Optional[str]
    source_path: str
    content_type: Optional[str]
    file_size_bytes: Optional[int]
    chunk_count: int
    created_at: datetime
    indexed_at: Optional[datetime]
    is_active: bool
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentUploadResponse(BaseModel):
    document_id: int
    title: Optional[str]
    file_path: str
    file_size_bytes: int
    message: str
    indexed: bool = False


class SessionInfo(BaseModel):
    session_id: str
    user_id: int
    started_at: datetime
    last_activity_at: datetime
    message_count: int
    is_active: bool


class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    services: Dict[str, bool] = Field(default_factory=dict)
    version: str = "0.1.0"


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)


# ============ Внутренние схемы ============

class DialogContext(BaseModel):
    """Внутренний контекст диалога"""
    user_message: str
    retrieved_context: Optional[str] = None
    history: List[Dict[str, str]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ProcessedAudio(BaseModel):
    """Результат обработки аудио"""
    transcription: str
    confidence: float
    duration_sec: float
    language: str
    latency_ms: int


class LLMResponse(BaseModel):
    """Ответ от LLM"""
    text: str
    tokens_input: int
    tokens_output: int
    latency_ms: int
    model: str


class TTSResponse(BaseModel):
    """Результат синтеза речи"""
    audio_path: str
    duration_sec: float
    latency_ms: int
    sample_rate: int = 24000
