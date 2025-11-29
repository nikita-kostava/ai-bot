"""
Сервис распознавания речи с помощью Faster Whisper
"""
import time
from typing import Dict, Optional
from pathlib import Path

from faster_whisper import WhisperModel
from loguru import logger
import soundfile as sf


class WhisperService:
    """Сервис для распознавания речи"""
    
    def __init__(self, config: Dict):
        """
        Инициализация Whisper модели
        
        Args:
            config: Конфигурация ASR из models.yaml
        """
        self.config = config
        self.model_name = config.get('model_name', 'large-v3')
        self.device = config.get('device', 'cuda')
        self.compute_type = config.get('compute_type', 'float16')
        self.language = config.get('language', 'ru')
        
        logger.info(f"Загрузка Whisper модели: {self.model_name}")
        
        self.model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            download_root="./models"
        )
        
        # VAD параметры
        self.vad_filter = config.get('vad_filter', True)
        self.vad_params = config.get('vad_parameters', {})
        
        logger.success(f"✓ Whisper {self.model_name} загружена на {self.device}")
    
    async def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        task: str = "transcribe"
    ) -> Dict:
        """
        Распознать речь из аудиофайла
        
        Args:
            audio_path: Путь к аудиофайлу
            language: Язык (по умолчанию из конфига)
            task: transcribe или translate
            
        Returns:
            Dict с полями: text, confidence, duration, language, segments
        """
        start_time = time.time()
        
        try:
            # Получение длительности аудио
            audio_info = sf.info(audio_path)
            duration_sec = audio_info.duration
            
            # Параметры транскрипции
            transcribe_params = {
                'language': language or self.language,
                'task': task,
                'beam_size': self.config.get('beam_size', 5),
                'vad_filter': self.vad_filter,
            }
            
            if self.vad_filter and self.vad_params:
                transcribe_params['vad_parameters'] = self.vad_params
            
            # Транскрипция
            segments, info = self.model.transcribe(
                audio_path,
                **transcribe_params
            )
            
            # Сборка результата
            segments_list = []
            full_text = []
            total_confidence = 0.0
            segment_count = 0
            
            for segment in segments:
                segments_list.append({
                    'start': segment.start,
                    'end': segment.end,
                    'text': segment.text,
                    'confidence': segment.avg_logprob
                })
                full_text.append(segment.text)
                total_confidence += segment.avg_logprob
                segment_count += 1
            
            text = " ".join(full_text).strip()
            avg_confidence = total_confidence / segment_count if segment_count > 0 else 0.0
            
            # Нормализация confidence (logprob -> [0, 1])
            # avg_logprob обычно в диапазоне [-inf, 0]
            normalized_confidence = min(1.0, max(0.0, (avg_confidence + 1.0)))
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            result = {
                'text': text,
                'confidence': normalized_confidence,
                'duration': duration_sec,
                'language': info.language,
                'language_probability': info.language_probability,
                'segments': segments_list,
                'latency_ms': latency_ms
            }
            
            logger.info(
                f"ASR: '{text[:50]}...' "
                f"[conf={normalized_confidence:.2f}, {latency_ms}ms]"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Ошибка транскрипции: {e}", exc_info=True)
            raise
    
    async def transcribe_batch(
        self,
        audio_paths: list[str],
        language: Optional[str] = None
    ) -> list[Dict]:
        """
        Пакетная транскрипция
        
        Args:
            audio_paths: Список путей к аудиофайлам
            language: Язык
            
        Returns:
            Список результатов транскрипции
        """
        results = []
        for audio_path in audio_paths:
            try:
                result = await self.transcribe(audio_path, language)
                results.append(result)
            except Exception as e:
                logger.error(f"Ошибка в пакетной транскрипции {audio_path}: {e}")
                results.append({
                    'text': '',
                    'error': str(e),
                    'confidence': 0.0
                })
        
        return results
    
    def get_supported_languages(self) -> list[str]:
        """Получить список поддерживаемых языков"""
        # Whisper поддерживает 99 языков
        return [
            'ru', 'en', 'de', 'es', 'fr', 'it', 'ja', 'ko', 'pt', 'zh',
            'ar', 'tr', 'pl', 'nl', 'sv', 'uk', 'cs', 'ro', 'da', 'fi'
            # ... и многие другие
        ]
    
    def validate_audio(self, audio_path: str) -> bool:
        """
        Проверить корректность аудиофайла
        
        Args:
            audio_path: Путь к файлу
            
        Returns:
            True если файл валидный
        """
        try:
            info = sf.info(audio_path)
            
            # Проверки
            if info.duration <= 0:
                logger.warning(f"Пустой аудиофайл: {audio_path}")
                return False
            
            if info.duration > 300:  # 5 минут макс
                logger.warning(f"Слишком длинный файл ({info.duration}s): {audio_path}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Невалидный аудиофайл {audio_path}: {e}")
            return False
