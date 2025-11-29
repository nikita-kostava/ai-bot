"""
Хранилище фидбека, диалогов и коррекций в PostgreSQL
С поддержкой fine-tuning
"""
from typing import List, Dict, Optional
from datetime import datetime

import psycopg2
from psycopg2.extras import RealDictCursor
from loguru import logger


class FeedbackStorage:
    """Работа с базой данных"""
    
    def __init__(
        self,
        host: str,
        port: int,
        database: str,
        user: str,
        password: str
    ):
        self.conn_params = {
            'host': host,
            'port': port,
            'database': database,
            'user': user,
            'password': password
        }
        
        logger.info(f"Подключение к PostgreSQL: {host}:{port}/{database}")
        
        try:
            self.conn = psycopg2.connect(**self.conn_params)
            self.conn.autocommit = False
            logger.success("✓ Подключение к БД установлено")
            
            self._ensure_tables()
            
        except Exception as e:
            logger.error(f"Ошибка подключения к БД: {e}")
            raise
    
    def _ensure_tables(self):
        """Создать таблицы"""
        cursor = self._get_cursor()
        
        # Сессии
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id SERIAL PRIMARY KEY,
                session_id VARCHAR(255) UNIQUE NOT NULL,
                user_id VARCHAR(255),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Диалоги
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS dialogs (
                id SERIAL PRIMARY KEY,
                session_id VARCHAR(255) NOT NULL,
                user_text TEXT NOT NULL,
                llm_response TEXT NOT NULL,
                audio_duration_sec FLOAT,
                asr_confidence FLOAT,
                asr_latency_ms INTEGER,
                retrieval_latency_ms INTEGER,
                llm_latency_ms INTEGER,
                llm_tokens_input INTEGER,
                llm_tokens_output INTEGER,
                tts_latency_ms INTEGER,
                total_latency_ms INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_dialogs_session_id ON dialogs(session_id)
        """)
        
        # Фидбек
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id SERIAL PRIMARY KEY,
                dialog_id INTEGER REFERENCES dialogs(id),
                rating SMALLINT,
                feedback_type VARCHAR(50),
                correction_text TEXT,
                comment TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # НОВОЕ: Таблица коррекций для fine-tuning
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS corrections (
                id SERIAL PRIMARY KEY,
                dialog_id INTEGER REFERENCES dialogs(id),
                question TEXT NOT NULL,
                bad_answer TEXT NOT NULL,
                correct_answer TEXT NOT NULL,
                is_used_in_training BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                trained_at TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_corrections_not_used 
            ON corrections(is_used_in_training) WHERE is_used_in_training = FALSE
        """)
        
        # Документы
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                title VARCHAR(500),
                source_path TEXT NOT NULL,
                content_type VARCHAR(100),
                file_size BIGINT,
                chunk_count INTEGER DEFAULT 0,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        self.conn.commit()
        logger.debug("✓ Таблицы проверены/созданы")
    
    def _get_cursor(self):
        """Получить курсор с автопереподключением"""
        try:
            self.conn.isolation_level
        except:
            logger.warning("Переподключение к БД...")
            self.conn = psycopg2.connect(**self.conn_params)
        
        return self.conn.cursor(cursor_factory=RealDictCursor)
    
    # ============ Диалоги ============
    
    def save_dialog(
        self,
        session_id: str,
        user_text: str,
        llm_response: str,
        audio_duration_sec: Optional[float] = None,
        asr_confidence: Optional[float] = None,
        asr_latency_ms: Optional[int] = None,
        retrieved_chunk_ids: Optional[List[str]] = None,
        retrieval_scores: Optional[List[float]] = None,
        retrieval_latency_ms: Optional[int] = None,
        llm_latency_ms: Optional[int] = None,
        llm_tokens_input: Optional[int] = None,
        llm_tokens_output: Optional[int] = None,
        tts_latency_ms: Optional[int] = None,
        tts_audio_duration_sec: Optional[float] = None,
        total_latency_ms: Optional[int] = None,
        error_message: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> int:
        """Сохранить диалог"""
        try:
            cursor = self._get_cursor()
            
            # Сессия
            cursor.execute("SELECT id FROM sessions WHERE session_id = %s", (session_id,))
            if not cursor.fetchone():
                cursor.execute("""
                    INSERT INTO sessions (session_id, user_id)
                    VALUES (%s, %s) ON CONFLICT (session_id) DO NOTHING
                """, (session_id, user_id))
            
            cursor.execute("""
                UPDATE sessions SET updated_at = CURRENT_TIMESTAMP WHERE session_id = %s
            """, (session_id,))
            
            # Диалог
            cursor.execute("""
                INSERT INTO dialogs (
                    session_id, user_text, llm_response,
                    audio_duration_sec, asr_confidence, asr_latency_ms,
                    retrieval_latency_ms, llm_latency_ms,
                    llm_tokens_input, llm_tokens_output,
                    tts_latency_ms, total_latency_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """, (
                session_id, user_text, llm_response,
                audio_duration_sec, asr_confidence, asr_latency_ms,
                retrieval_latency_ms, llm_latency_ms,
                llm_tokens_input, llm_tokens_output,
                tts_latency_ms, total_latency_ms
            ))
            
            dialog_id = cursor.fetchone()['id']
            self.conn.commit()
            
            logger.debug(f"💾 Диалог {dialog_id} сохранён")
            return dialog_id
            
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Ошибка сохранения диалога: {e}")
            return -1
    
    def get_dialog_by_id(self, dialog_id: int) -> Optional[Dict]:
        """Получить диалог по ID"""
        try:
            cursor = self._get_cursor()
            cursor.execute("""
                SELECT id, session_id, user_text, llm_response, created_at
                FROM dialogs WHERE id = %s
            """, (dialog_id,))
            
            result = cursor.fetchone()
            return dict(result) if result else None
            
        except Exception as e:
            logger.error(f"Ошибка получения диалога: {e}")
            return None
    
    def get_dialog_history(self, session_id: str, limit: int = 20) -> List[Dict]:
        """Получить историю диалогов сессии"""
        try:
            cursor = self._get_cursor()
            
            cursor.execute("""
                SELECT id, user_text, llm_response, created_at
                FROM dialogs
                WHERE session_id = %s
                ORDER BY created_at DESC
                LIMIT %s
            """, (session_id, limit))
            
            results = list(reversed(cursor.fetchall()))
            return [dict(r) for r in results]
            
        except Exception as e:
            logger.error(f"Ошибка получения истории: {e}")
            return []
    
    # ============ Фидбек ============
    
    def save_feedback(
        self,
        dialog_id: int,
        rating: int,
        feedback_type: Optional[str] = None,
        correction_text: Optional[str] = None,
        comment: Optional[str] = None,
        user_id: Optional[int] = None
    ) -> int:
        """Сохранить фидбек"""
        try:
            cursor = self._get_cursor()
            
            cursor.execute("""
                INSERT INTO feedback (dialog_id, rating, feedback_type, correction_text, comment)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
            """, (dialog_id, rating, feedback_type, correction_text, comment))
            
            feedback_id = cursor.fetchone()['id']
            self.conn.commit()
            
            logger.info(f"Фидбек {feedback_id}: dialog={dialog_id}, rating={rating}")
            return feedback_id
            
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Ошибка сохранения фидбека: {e}")
            raise
    
    # ============ Коррекции для fine-tuning ============
    
    def save_correction(
        self,
        dialog_id: int,
        question: str,
        bad_answer: str,
        correct_answer: str
    ) -> int:
        """Сохранить коррекцию для обучения"""
        try:
            cursor = self._get_cursor()
            
            cursor.execute("""
                INSERT INTO corrections (dialog_id, question, bad_answer, correct_answer)
                VALUES (%s, %s, %s, %s)
                RETURNING id
            """, (dialog_id, question, bad_answer, correct_answer))
            
            corr_id = cursor.fetchone()['id']
            
            # Также сохраняем негативный фидбек
            cursor.execute("""
                INSERT INTO feedback (dialog_id, rating, feedback_type, correction_text)
                VALUES (%s, %s, %s, %s)
            """, (dialog_id, -1, "correction", correct_answer))
            
            self.conn.commit()
            
            logger.info(f"✅ Коррекция {corr_id} сохранена для диалога {dialog_id}")
            return corr_id
            
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Ошибка сохранения коррекции: {e}")
            raise
    
    def get_corrections_for_training(self, limit: int = 1000) -> List[Dict]:
        """Получить коррекции для обучения"""
        try:
            cursor = self._get_cursor()
            
            cursor.execute("""
                SELECT id, dialog_id, question, bad_answer, correct_answer, created_at
                FROM corrections
                WHERE is_used_in_training = FALSE
                ORDER BY created_at DESC
                LIMIT %s
            """, (limit,))
            
            return [dict(r) for r in cursor.fetchall()]
            
        except Exception as e:
            logger.error(f"Ошибка получения коррекций: {e}")
            return []
    
    def get_corrections_count(self) -> int:
        """Количество коррекций для обучения"""
        try:
            cursor = self._get_cursor()
            cursor.execute("SELECT COUNT(*) as cnt FROM corrections WHERE is_used_in_training = FALSE")
            return cursor.fetchone()['cnt']
        except:
            return 0
    
    def mark_corrections_as_trained(self, correction_ids: List[int]):
        """Отметить коррекции как использованные в обучении"""
        try:
            cursor = self._get_cursor()
            
            cursor.execute("""
                UPDATE corrections
                SET is_used_in_training = TRUE, trained_at = CURRENT_TIMESTAMP
                WHERE id = ANY(%s)
            """, (correction_ids,))
            
            self.conn.commit()
            logger.info(f"Отмечено {len(correction_ids)} коррекций как обученные")
            
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Ошибка обновления коррекций: {e}")
    
    # ============ Документы ============
    
    def save_document(
        self,
        title: str,
        source_path: str,
        file_size: int,
        content_type: Optional[str] = None,
        chunk_count: int = 0,
        metadata: Optional[Dict] = None
    ) -> int:
        """Сохранить документ"""
        try:
            cursor = self._get_cursor()
            
            cursor.execute("""
                INSERT INTO documents (title, source_path, content_type, file_size, chunk_count)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
            """, (title, source_path, content_type, file_size, chunk_count))
            
            doc_id = cursor.fetchone()['id']
            self.conn.commit()
            
            logger.info(f"Документ {doc_id}: {title}")
            return doc_id
            
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Ошибка сохранения документа: {e}")
            raise
    
    def get_documents(self, limit: int = 100, offset: int = 0) -> List[Dict]:
        """Получить документы"""
        try:
            cursor = self._get_cursor()
            
            cursor.execute("""
                SELECT id, title, source_path, content_type, file_size, chunk_count, uploaded_at
                FROM documents
                ORDER BY uploaded_at DESC
                LIMIT %s OFFSET %s
            """, (limit, offset))
            
            return [dict(r) for r in cursor.fetchall()]
            
        except Exception as e:
            logger.error(f"Ошибка получения документов: {e}")
            return []
    
    def get_session(self, session_id: str) -> Optional[Dict]:
        """Получить сессию"""
        try:
            cursor = self._get_cursor()
            cursor.execute("""
                SELECT session_id, user_id, created_at, updated_at
                FROM sessions WHERE session_id = %s
            """, (session_id,))
            
            result = cursor.fetchone()
            return dict(result) if result else None
        except Exception as e:
            logger.error(f"Ошибка получения сессии: {e}")
            return None
    
    def close(self):
        """Закрыть соединение"""
        if self.conn:
            self.conn.close()
            logger.info("Соединение с БД закрыто")