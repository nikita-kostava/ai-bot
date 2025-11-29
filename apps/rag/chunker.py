"""
Чанкер для разбиения текста на фрагменты
"""
from typing import List, Dict
from loguru import logger


class TextChunker:
    """Разбивает текст на чанки"""
    
    def __init__(self, config: Dict):
        """
        Инициализация чанкера
        
        Args:
            config: Конфигурация чанкинга из rag.yaml
        """
        self.config = config
        self.method = config.get('method', 'semantic')
        
        # Параметры чанкинга
        self.chunk_size = config.get('chunk_size', 500)
        self.chunk_overlap = config.get('chunk_overlap', 80)
        self.min_chunk_size = config.get('min_chunk_size', 100)
        
        # Сепараторы для рекурсивного разбиения
        self.separators = config.get('separators', [
            "\n\n\n",
            "\n\n",
            "\n",
            ". ",
            "! ",
            "? ",
            "; ",
            ", ",
            " "
        ])
        
        logger.info(f"TextChunker инициализирован: method={self.method}, chunk_size={self.chunk_size}")
    
    def split_text(self, text: str) -> List[str]:
        """
        Разбить текст на чанки
        
        Args:
            text: Исходный текст
            
        Returns:
            Список чанков
        """
        if not text or not text.strip():
            logger.warning("Пустой текст для чанкинга")
            return []
        
        # Выбор метода
        if self.method == "semantic":
            chunks = self._semantic_split(text)
        elif self.method == "recursive":
            chunks = self._recursive_split(text)
        elif self.method == "fixed":
            chunks = self._fixed_split(text)
        else:
            logger.warning(f"Неизвестный метод '{self.method}', используем semantic")
            chunks = self._semantic_split(text)
        
        # Фильтрация маленьких чанков
        chunks = [c for c in chunks if len(c.strip()) >= self.min_chunk_size]
        
        logger.info(f"Текст разбит на {len(chunks)} чанков (метод: {self.method})")
        
        return chunks
    
    def _semantic_split(self, text: str) -> List[str]:
        """
        Семантическое разбиение (по абзацам и предложениям)
        """
        # Сначала по абзацам
        paragraphs = text.split('\n\n')
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # Если абзац влезает в текущий чанк
            if len(current_chunk) + len(para) <= self.chunk_size:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
            else:
                # Сохраняем текущий чанк
                if current_chunk:
                    chunks.append(current_chunk)
                
                # Если абзац слишком большой - разбиваем по предложениям
                if len(para) > self.chunk_size:
                    sentences = self._split_into_sentences(para)
                    temp_chunk = ""
                    
                    for sent in sentences:
                        if len(temp_chunk) + len(sent) <= self.chunk_size:
                            temp_chunk += " " + sent if temp_chunk else sent
                        else:
                            if temp_chunk:
                                chunks.append(temp_chunk.strip())
                            temp_chunk = sent
                    
                    current_chunk = temp_chunk
                else:
                    current_chunk = para
        
        # Добавляем последний чанк
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _recursive_split(self, text: str) -> List[str]:
        """
        Рекурсивное разбиение по сепараторам
        """
        return self._recursive_split_helper(text, self.separators)
    
    def _recursive_split_helper(self, text: str, separators: List[str]) -> List[str]:
        """Вспомогательная рекурсивная функция"""
        if not separators:
            # Нет сепараторов - делим по размеру
            return self._fixed_split(text)
        
        separator = separators[0]
        remaining_separators = separators[1:]
        
        splits = text.split(separator)
        chunks = []
        current_chunk = ""
        
        for split in splits:
            if len(current_chunk) + len(split) + len(separator) <= self.chunk_size:
                if current_chunk:
                    current_chunk += separator + split
                else:
                    current_chunk = split
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                
                # Если split всё ещё большой - рекурсия
                if len(split) > self.chunk_size:
                    sub_chunks = self._recursive_split_helper(split, remaining_separators)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = split
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _fixed_split(self, text: str) -> List[str]:
        """
        Фиксированное разбиение с перекрытием
        """
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            
            # Берём чанк
            chunk = text[start:end].strip()
            
            if chunk:
                chunks.append(chunk)
            
            # Сдвигаемся с учётом перекрытия
            start = end - self.chunk_overlap
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Разбить текст на предложения
        """
        import re
        
        # Простое разбиение по . ! ?
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        return [s.strip() for s in sentences if s.strip()]