"""
Сервис для создания эмбеддингов текста
"""
import time
from typing import List, Union

from FlagEmbedding import FlagModel
from loguru import logger
import torch


class Embedder:
    """Сервис для генерации эмбеддингов"""
    
    def __init__(self, config: dict):
        """
        Инициализация модели эмбеддингов
        
        Args:
            config: Конфигурация из models.yaml
        """
        self.config = config
        self.model_name = config.get('model_name', 'BAAI/bge-m3')
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = config.get('batch_size', 32)
        self.max_length = config.get('max_length', 1024)
        self.normalize = config.get('normalize_embeddings', True)
        
        logger.info(f"Загрузка модели эмбеддингов: {self.model_name}")
        
        # Загрузка модели
        self.model = FlagModel(
            self.model_name,
            query_instruction_for_retrieval="Представь данный запрос для поиска релевантных документов: ",
            use_fp16=(self.device == 'cuda')
        )
        
        logger.success(f"✓ Embedder {self.model_name} загружен на {self.device}")
    
    async def embed_text(self, text: str) -> List[float]:
        """
        Получить эмбеддинг одного текста
        
        Args:
            text: Входной текст
            
        Returns:
            Вектор эмбеддинга
        """
        try:
            # Для запросов используем query_instruction
            embedding = self.model.encode_queries([text])
            return embedding[0].tolist()
            
        except Exception as e:
            logger.error(f"Ошибка создания эмбеддинга: {e}")
            raise
    
    async def embed_batch(
        self,
        texts: List[str],
        is_query: bool = False
    ) -> List[List[float]]:
        """
        Получить эмбеддинги для батча текстов
        
        Args:
            texts: Список текстов
            is_query: Если True, тексты это запросы (добавляется инструкция)
            
        Returns:
            Список векторов эмбеддингов
        """
        if not texts:
            return []
        
        try:
            start_time = time.time()
            
            # Выбор метода в зависимости от типа текста
            if is_query:
                embeddings = self.model.encode_queries(texts, batch_size=self.batch_size)
            else:
                embeddings = self.model.encode(texts, batch_size=self.batch_size)
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            logger.info(
                f"Создано {len(embeddings)} эмбеддингов "
                f"[{latency_ms}ms, ~{latency_ms/len(texts):.1f}ms/текст]"
            )
            
            return [emb.tolist() for emb in embeddings]
            
        except Exception as e:
            logger.error(f"Ошибка батч-эмбеддинга: {e}")
            raise
    
    def get_embedding_dim(self) -> int:
        """Получить размерность эмбеддингов"""
        # bge-m3 выдаёт 1024-мерные векторы
        return 1024
