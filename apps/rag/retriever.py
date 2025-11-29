"""
RAG Retriever - поиск релевантного контекста в векторной базе
"""
import time
import uuid
from typing import Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from loguru import logger

from apps.rag.embedder import Embedder
from apps.rag.chunker import TextChunker


class RAGRetriever:
    """Сервис для RAG: эмбеддинги, индексация, поиск"""
    
    def __init__(
        self,
        qdrant_url: str,
        embed_config: Dict,
        retriever_config: Dict
    ):
        """
        Инициализация RAG
        
        Args:
            qdrant_url: URL Qdrant
            embed_config: Конфигурация эмбеддингов
            retriever_config: Конфигурация retriever
        """
        self.qdrant_url = qdrant_url
        self.embed_config = embed_config
        self.config = retriever_config
        
        # Qdrant клиент
        logger.info(f"Подключение к Qdrant: {qdrant_url}")
        self.client = QdrantClient(url=qdrant_url)
        
        self.collection_name = retriever_config['qdrant']['collection_name']
        self.vector_size = retriever_config['qdrant']['collection']['vector_size']
        
        # Embedder
        self.embedder = Embedder(embed_config)
        
        # Chunker
        self.chunker = TextChunker(retriever_config['chunking'])
        
        # Параметры поиска
        self.top_k = retriever_config['retrieval']['top_k']
        self.similarity_threshold = retriever_config['retrieval']['similarity_threshold']
        self.use_mmr = retriever_config['retrieval']['mmr']['enabled']
        self.mmr_lambda = retriever_config['retrieval']['mmr']['lambda_mult']
        
        # ИСПРАВЛЕНО: Параметры контекста (с дефолтами если нет в конфиге)
        context_config = retriever_config.get('context', {})
        self.max_context_length = context_config.get('max_length', 2000)
        self.context_template = context_config.get('template', 'Релевантная информация:\n\n{chunks}')
        self.chunk_separator = context_config.get('chunk_separator', '\n\n---\n\n')
        self.include_sources = context_config.get('include_sources', True)
        
        # Создание коллекции если не существует
        self._ensure_collection()
        
        # ДОБАВЛЕНО: In-memory кэш для RAG
        self.cache = {}
        self.cache_max_size = 100
        
        # ДОБАВЛЕНО: Redis кэш (опционально)
        self.use_redis = False
        try:
            import redis
            self.redis = redis.Redis(
                host='localhost', 
                port=6379, 
                db=0, 
                decode_responses=True,
                socket_connect_timeout=1
            )
            self.redis.ping()
            self.use_redis = True
            logger.success("✅ Redis кэш подключен")
        except ImportError:
            logger.info("ℹ️ Redis не установлен, используется in-memory кэш")
        except Exception as e:
            logger.info(f"ℹ️ Redis недоступен ({e}), используется in-memory кэш")
        
        logger.success(f"✓ RAG Retriever инициализирован (top_k={self.top_k}, threshold={self.similarity_threshold})")
    
    def _ensure_collection(self):
        """Создать коллекцию если не существует"""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if self.collection_name not in collection_names:
            logger.info(f"Создание коллекции: {self.collection_name}")
            
            # Читаем hnsw_config если есть
            hnsw_config = self.config['qdrant']['collection'].get('hnsw_config', {})
            
            from qdrant_client.models import HnswConfigDiff
            
            # ИСПРАВЛЕНО: ef нельзя задать при создании, только m и ef_construct
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                ),
                hnsw_config=HnswConfigDiff(
                    m=hnsw_config.get('m', 16),
                    ef_construct=hnsw_config.get('ef_construct', 100)
                    # ef убран - задаётся при поиске, не при создании!
                )
            )
            
            logger.success(f"✓ Коллекция {self.collection_name} создана")
        else:
            logger.info(f"Коллекция {self.collection_name} уже существует")
    
    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """Найти релевантные документы с кэшированием"""
        
        import hashlib
        
        # Создаём ключ кэша
        cache_key = hashlib.md5(query.lower().strip().encode()).hexdigest()
        
        # Проверяем in-memory кэш
        if cache_key in self.cache:
            logger.info(f"💾 RAG из кэша: '{query[:50]}...'")
            return self.cache[cache_key]
        
        # Проверяем Redis если доступен
        if self.use_redis:
            redis_key = f"rag:{cache_key}"
            cached_redis = self.redis.get(redis_key)
            if cached_redis:
                import json
                logger.info(f"💾 RAG из Redis: '{query[:50]}...'")
                results = json.loads(cached_redis)
                # Сохраняем и в in-memory для быстрого доступа
                self.cache[cache_key] = results
                return results
        
        start_time = time.time()
        
        try:
            # Получение эмбеддинга запроса
            query_embedding = await self.embedder.embed_text(query)
            
            k = top_k or self.top_k
            search_k = k * 3 if self.use_mmr else k  # Для MMR берём больше
            
            # Поиск в Qdrant
            search_params = {
                'collection_name': self.collection_name,
                'query_vector': query_embedding,
                'limit': search_k,
                'score_threshold': self.similarity_threshold
            }
            
            if filters:
                search_params['query_filter'] = self._build_filter(filters)
            
            search_results = self.client.search(**search_params)
            
            if not search_results:
                query_preview = query[:50] if len(query) > 50 else query
                logger.warning(f"Нет результатов для запроса: '{query_preview}...'")
                return []
            
            # Преобразование результатов
            results = []
            for hit in search_results:
                results.append({
                    'id': str(hit.id),
                    'text': hit.payload.get('text', ''),
                    'score': hit.score,
                    'metadata': hit.payload.get('metadata', {})
                })
            
            # MMR для диверсификации
            if self.use_mmr and len(results) > k:
                results = self._apply_mmr(results, query_embedding, k)
            else:
                results = results[:k]
            
            latency_ms = int((time.time() - start_time) * 1000)
            top_score = results[0]['score'] if results else 0.0
            logger.info(f"RAG: найдено {len(results)} чанков [top score={top_score:.3f}, {latency_ms}ms]")
            
            # Сохраняем в in-memory кэш
            self.cache[cache_key] = results
            
            # Ограничиваем размер кэша
            if len(self.cache) > self.cache_max_size:
                self.cache.pop(next(iter(self.cache)))
            
            # Сохраняем в Redis если доступен
            if self.use_redis:
                import json
                self.redis.setex(f"rag:{cache_key}", 3600, json.dumps(results))
            
            return results
            
        except Exception as e:
            logger.error(f"Ошибка поиска: {str(e)}", exc_info=True)
            return []
    
    def _apply_mmr(
        self,
        results: List[Dict],
        query_embedding: List[float],
        k: int
    ) -> List[Dict]:
        """
        Maximum Marginal Relevance для диверсификации результатов
        """
        if len(results) <= k:
            return results
        
        import numpy as np
        
        # Берём первый результат (самый релевантный)
        selected = [results[0]]
        candidates = results[1:]
        
        # Эмбеддинги уже выбранных (нужно получить из Qdrant или кэша)
        # Упрощённая версия: просто берём топ-k без полного MMR
        # TODO: Полная реализация требует доступа к векторам
        
        return results[:k]
    
    def _build_filter(self, filters: Dict) -> Filter:
        """Построить Qdrant фильтр из словаря"""
        conditions = []
        
        for field, value in filters.items():
            conditions.append(
                FieldCondition(
                    key=f"metadata.{field}",
                    match=MatchValue(value=value)
                )
            )
        
        return Filter(must=conditions) if conditions else None
    
    def format_context(self, results: List[Dict]) -> str:
        """
        ОПТИМИЗИРОВАННЫЙ контекст - МАЛЕНЬКИЕ ЧАНКИ
        
        Стратегия: берём несколько маленьких чанков до лимита
        """
        if not results:
            return ""
        
        # Параметры из конфига
        max_length = self.config.get('context', {}).get('max_length', 800)
        max_chunks = self.config.get('context', {}).get('max_chunks', 5)
        
        selected_chunks = []
        total_length = 0
        
        for i, result in enumerate(results):
            if i >= max_chunks:
                break
            
            text = result['text'].strip()
            
            # Проверяем лимит
            if total_length + len(text) > max_length:
                # Если чанк слишком большой - обрезаем
                remaining = max_length - total_length
                if remaining > 50:  # Минимум 50 символов
                    text = text[:remaining] + "..."
                    selected_chunks.append(text)
                break
            
            selected_chunks.append(text)
            total_length += len(text)
        
        if not selected_chunks:
            return ""
        
        # ПРОСТЕЙШИЙ формат (без украшений)
        context = "\n".join(selected_chunks)
        
        # Статистика
        words = len(context.split())
        logger.debug(f"Контекст: {len(selected_chunks)} чанков, {len(context)} символов, ~{words} слов, ~{int(words*1.3)} токенов")
        
        return context
    
    async def index_document(
        self,
        file_path: str,
        document_id: int,
        metadata: Optional[Dict] = None
    ):
        """Индексировать документ: чанкинг + эмбеддинги + загрузка в Qdrant"""
        logger.info(f"Индексация документа: {file_path}")
        
        try:
            # Чтение файла
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Чанкинг
            chunks = self.chunker.split_text(text)
            logger.info(f"Создано {len(chunks)} чанков")
            
            if not chunks:
                logger.warning("Нет чанков после разбиения текста")
                return
            
            # Создание эмбеддингов
            embeddings = await self.embedder.embed_batch(chunks)
            
            # Подготовка точек для Qdrant
            points = []
            
            base_metadata = metadata or {}
            base_metadata['source'] = file_path
            base_metadata['document_id'] = document_id
            
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                point_id = str(uuid.uuid4())
                
                chunk_metadata = base_metadata.copy()
                chunk_metadata['chunk_index'] = i
                
                points.append(
                    PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload={
                            'text': chunk,
                            'metadata': chunk_metadata
                        }
                    )
                )
            
            # Загрузка в Qdrant
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.success(f"✓ Документ проиндексирован: {len(points)} чанков")
            
        except Exception as e:
            logger.error(f"Ошибка индексации: {e}", exc_info=True)
            raise
    
    def delete_document(self, document_id: int):
        """Удалить все чанки документа из индекса"""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="metadata.document_id",
                            match=MatchValue(value=document_id)
                        )
                    ]
                )
            )
            
            logger.info(f"Документ {document_id} удалён из индекса")
            
        except Exception as e:
            logger.error(f"Ошибка удаления документа: {e}")
            raise
    
    def get_collection_stats(self) -> Dict:
        """Получить статистику коллекции"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                'vectors_count': info.vectors_count,
                'points_count': info.points_count,
                'status': info.status
            }
        except Exception as e:
            logger.error(f"Ошибка получения статистики: {e}")
            return {}