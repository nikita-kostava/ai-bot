"""
Сервис для работы с LLM (диалоговая модель)
С поддержкой персистентной истории из БД
"""
import time
from typing import Dict, List, Optional, Callable
from pathlib import Path

from llama_cpp import Llama
from loguru import logger


class LLMService:
    """Сервис для генерации ответов через LLM"""
    
    def __init__(self, config: Dict, history_loader: Callable = None):
        """
        Инициализация LLM
        
        Args:
            config: Конфигурация LLM из models.yaml
            history_loader: Функция для загрузки истории из БД (опционально)
        """
        self.config = config
        self.backend = config.get('backend', 'llama_cpp')
        
        # Хранилище контекста сессий (в памяти)
        self.sessions = {}  # session_id -> history
        
        # Функция загрузки истории из БД
        self.history_loader = history_loader
        
        # Системный промпт
        self.system_prompt = config.get('system_prompt', 'Ты полезный ассистент.')
        
        # Параметры генерации
        self.gen_config = config.get('generation', {})
        self.max_tokens = self.gen_config.get('max_tokens', 512)
        self.temperature = self.gen_config.get('temperature', 0.7)
        self.top_p = self.gen_config.get('top_p', 0.9)
        self.top_k = self.gen_config.get('top_k', 40)
        self.repeat_penalty = self.gen_config.get('repeat_penalty', 1.1)
        self.stop_sequences = self.gen_config.get('stop_sequences', [])

        # Кэш промптов
        self.prompt_cache = {}
        self.prompt_cache_max_size = 50
        
        # Инициализация бэкенда
        if self.backend == 'llama_cpp':
            self._init_llama_cpp()
        elif self.backend == 'ollama':
            self._init_ollama()
        else:
            raise ValueError(f"Неподдерживаемый бэкенд: {self.backend}")
    
    def set_history_loader(self, loader: Callable):
        """Установить функцию загрузки истории из БД"""
        self.history_loader = loader
        logger.info("✅ History loader установлен")
    
    def _load_history_from_db(self, session_id: str) -> List[Dict]:
        """Загрузить историю из БД если есть loader"""
        if not self.history_loader:
            return []
        
        try:
            db_history = self.history_loader(session_id)
            
            if not db_history:
                return []
            
            # Конвертируем формат БД в формат чата
            history = []
            for item in db_history:
                # user_text и llm_response из БД
                if item.get('user_text'):
                    history.append({
                        'role': 'user',
                        'content': item['user_text']
                    })
                if item.get('llm_response'):
                    history.append({
                        'role': 'assistant',
                        'content': item['llm_response']
                    })
            
            logger.info(f"📜 Загружена история из БД: {len(history)} сообщений для {session_id}")
            return history
            
        except Exception as e:
            logger.warning(f"Не удалось загрузить историю из БД: {e}")
            return []
    
    def _get_session_history(self, session_id: str, max_history: int = 10) -> List[Dict]:
        """
        Получить историю сессии (из RAM или БД)
        
        Args:
            session_id: ID сессии
            max_history: Максимум сообщений
            
        Returns:
            Список сообщений истории
        """
        # Если есть в памяти — берём оттуда
        if session_id in self.sessions:
            return self.sessions[session_id][-(max_history * 2):]
        
        # Иначе пробуем загрузить из БД
        db_history = self._load_history_from_db(session_id)
        
        if db_history:
            # Сохраняем в RAM для быстрого доступа
            self.sessions[session_id] = db_history
            return db_history[-(max_history * 2):]
        
        # Нет истории — пустой список
        return []
    
    def _init_llama_cpp(self):
        """Инициализация llama-cpp"""
        llama_config = self.config.get('llama_cpp', {})
        model_path = llama_config.get('model_path')
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Модель не найдена: {model_path}")
        
        logger.info(f"Загрузка LLM: {model_path}")
        
        self.model = Llama(
            model_path=model_path,
            n_ctx=llama_config.get('n_ctx', 4096),
            n_batch=llama_config.get('n_batch', 512),
            n_gpu_layers=llama_config.get('n_gpu_layers', 0),
            n_threads=llama_config.get('n_threads', 8),
            use_mmap=llama_config.get('use_mmap', True),
            use_mlock=llama_config.get('use_mlock', False),
            verbose=llama_config.get('verbose', False),
        )
        
        # Прогрев модели
        logger.info("🔥 Прогрев модели...")
        _ = self.model("test", max_tokens=1, echo=False)
        
        self.model_name = Path(model_path).stem
        logger.success(f"✓ LLM загружена: {self.model_name}")
    
    def _init_ollama(self):
        """Инициализация Ollama"""
        ollama_config = self.config.get('ollama', {})
        self.base_url = ollama_config.get('base_url', 'http://localhost:11434')
        self.model_name = ollama_config.get('model', 'qwen2.5:7b-instruct')
        logger.info(f"Используется Ollama: {self.base_url}/{self.model_name}")
    
    def _build_prompt(
        self,
        user_message: str,
        context: Optional[str] = None,
        history: Optional[List[Dict]] = None
    ) -> str:
        """Построить промпт"""
        
        # Системный промпт с контекстом
        if context:
            system_content = f"""{self.system_prompt}

ИНФОРМАЦИЯ ИЗ БАЗЫ ЗНАНИЙ:
{context}

Используй эту информацию для ответа."""
        else:
            system_content = self.system_prompt
        
        messages = []
        messages.append({
            'role': 'system',
            'content': system_content
        })
        
        # История
        if history:
            for msg in history:
                messages.append(msg)
        
        # Текущий запрос
        messages.append({
            'role': 'user',
            'content': user_message
        })
        
        prompt = self._format_messages(messages)
        return prompt
    
    def _format_messages(self, messages: List[Dict]) -> str:
        """Форматирование сообщений в ChatML формат"""
        prompt_parts = []
        
        for msg in messages:
            role = msg['role']
            content = msg['content']
            prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        
        prompt_parts.append("<|im_start|>assistant\n")
        
        return "\n".join(prompt_parts)
    
    async def generate(
        self,
        user_message: str,
        context: Optional[str] = None,
        session_id: Optional[str] = None,
        max_history: int = 10
    ) -> Dict:
        """
        Сгенерировать ответ на запрос пользователя
        
        Args:
            user_message: Текст пользователя
            context: RAG контекст
            session_id: ID сессии для сохранения истории
            max_history: Сколько сообщений истории использовать
            
        Returns:
            Dict с полями: text, tokens_input, tokens_output, latency_ms, model
        """
        start_time = time.time()
        
        try:
            # Получение истории сессии (из RAM или БД)
            history = []
            if session_id:
                history = self._get_session_history(session_id, max_history)
            
            if context:
                logger.debug(f"🔍 RAG контекст: {len(context)} символов")
            
            if history:
                logger.debug(f"📜 История: {len(history)} сообщений")
            
            # Построение промпта
            prompt = self._build_prompt(user_message, context, history)
            
            # Подсчёт токенов
            tokens_input = len(self.model.tokenize(prompt.encode('utf-8')))
            
            logger.debug(f"📏 Промпт: {tokens_input} токенов")
            
            # Генерация
            response = self.model(
                prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repeat_penalty=self.repeat_penalty,
                stop=self.stop_sequences
            )
            
            # Извлечение текста
            response_text = response['choices'][0]['text'].strip()
            
            # Очистка от артефактов
            for stop_seq in self.stop_sequences:
                if stop_seq in response_text:
                    response_text = response_text.split(stop_seq)[0].strip()
            
            tokens_output = response['usage']['completion_tokens']
            latency_ms = int((time.time() - start_time) * 1000)
            
            # Сохранение в историю сессии (в RAM)
            if session_id:
                if session_id not in self.sessions:
                    self.sessions[session_id] = []
                
                self.sessions[session_id].append({
                    'role': 'user',
                    'content': user_message
                })
                self.sessions[session_id].append({
                    'role': 'assistant',
                    'content': response_text
                })
                
                # Ограничение размера истории в RAM
                max_ram_history = 50  # 25 пар
                if len(self.sessions[session_id]) > max_ram_history:
                    self.sessions[session_id] = self.sessions[session_id][-max_ram_history:]
            
            logger.info(
                f"LLM: '{response_text[:50]}...' "
                f"[{tokens_input}→{tokens_output} tokens, {latency_ms}ms]"
            )
            
            return {
                'text': response_text,
                'tokens_input': tokens_input,
                'tokens_output': tokens_output,
                'latency_ms': latency_ms,
                'model': self.model_name
            }
            
        except Exception as e:
            logger.error(f"Ошибка генерации LLM: {e}", exc_info=True)
            raise

    async def generate_stream(
        self,
        user_message: str,
        context: Optional[str] = None,
        session_id: Optional[str] = None,
        max_history: int = 10
    ):
        """Стриминговая генерация ответа"""
        start_time = time.time()
        
        try:
            # Получение истории
            history = []
            if session_id:
                history = self._get_session_history(session_id, max_history)
            
            # Построение промпта
            prompt = self._build_prompt(user_message, context, history)
            tokens_input = len(self.model.tokenize(prompt.encode('utf-8')))
            
            # Стриминг
            full_response = ""
            tokens_output = 0
            
            for token_data in self.model(
                prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repeat_penalty=self.repeat_penalty,
                stop=self.stop_sequences,
                stream=True
            ):
                token_text = token_data['choices'][0]['text']
                full_response += token_text
                tokens_output += 1
                
                yield {
                    'token': token_text,
                    'full_text': full_response,
                    'done': False
                }
            
            # Очистка
            for stop_seq in self.stop_sequences:
                if stop_seq in full_response:
                    full_response = full_response.split(stop_seq)[0].strip()
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            # Сохранение в историю
            if session_id:
                if session_id not in self.sessions:
                    self.sessions[session_id] = []
                
                self.sessions[session_id].append({'role': 'user', 'content': user_message})
                self.sessions[session_id].append({'role': 'assistant', 'content': full_response})
                
                if len(self.sessions[session_id]) > 50:
                    self.sessions[session_id] = self.sessions[session_id][-50:]
            
            yield {
                'token': '',
                'full_text': full_response,
                'done': True,
                'metadata': {
                    'tokens_input': tokens_input,
                    'tokens_output': tokens_output,
                    'latency_ms': latency_ms,
                    'model': self.model_name
                }
            }
            
        except Exception as e:
            logger.error(f"Ошибка стриминга: {e}", exc_info=True)
            yield {'token': '', 'full_text': '', 'done': True, 'error': str(e)}
    
    def clear_session(self, session_id: str):
        """Очистить историю сессии"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"История сессии {session_id} очищена")
    
    def get_session_history(self, session_id: str) -> List[Dict]:
        """Получить историю сессии"""
        return self.sessions.get(session_id, [])
    
    def preload_session(self, session_id: str):
        """Предзагрузить историю сессии из БД в RAM"""
        if session_id not in self.sessions:
            history = self._load_history_from_db(session_id)
            if history:
                self.sessions[session_id] = history
                logger.debug(f"📜 Предзагружена история: {session_id}")