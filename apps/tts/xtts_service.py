"""
Сервис синтеза речи с помощью Coqui XTTS v2
"""
import time
import os
from typing import Dict, Optional
from pathlib import Path

from TTS.api import TTS
from loguru import logger
import torch


class XTTSService:
    """Сервис для синтеза речи"""
    
    def __init__(self, config: Dict):
        """
        Инициализация TTS
        
        Args:
            config: Конфигурация TTS из models.yaml
        """
        self.config = config
        self.model_name = config.get('model_name', 'tts_models/multilingual/multi-dataset/xtts_v2')
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.language = config.get('language', 'ru')
        self.speaker_wav = config.get('speaker_wav', './data/voices/default.wav')
        
        # Параметры синтеза
        self.synthesis_config = config.get('synthesis', {})
        self.audio_config = config.get('audio', {})
        
        logger.info(f"Загрузка TTS модели: {self.model_name}")
        
        # ИСПРАВЛЕНИЕ: Разрешаем загрузку ВСЕХ конфигов TTS в PyTorch 2.6+
        try:
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
            from TTS.config.shared_configs import BaseDatasetConfig
            
            torch.serialization.add_safe_globals([
                XttsConfig,
                XttsAudioConfig,
                BaseDatasetConfig,
                XttsArgs
            ])
            logger.info("TTS конфиги добавлены в PyTorch safe_globals")
        except ImportError as e:
            logger.warning(f"Не удалось импортировать TTS конфиги: {e}")
        except Exception as e:
            logger.warning(f"Ошибка добавления safe_globals: {e}")
        
        # Загрузка модели
        self.tts = TTS(
            model_name=self.model_name,
            progress_bar=False
        ).to(self.device)
        
        # Проверка наличия референсного голоса
        if not os.path.exists(self.speaker_wav):
            logger.warning(f"Референсный голос не найден: {self.speaker_wav}")
            logger.info("Будет использован стандартный голос модели")
            self.speaker_wav = None
        else:
            logger.success(f"✓ Референсный голос загружен: {self.speaker_wav}")
        
        logger.success(f"✓ TTS {self.model_name} загружена на {self.device}")
    
    async def synthesize(
        self,
        text: str,
        output_path: Optional[str] = None,
        speaker_wav: Optional[str] = None,
        language: Optional[str] = None
    ) -> Dict:
        """
        Синтезировать речь из текста
        
        Args:
            text: Текст для озвучки
            output_path: Путь для сохранения аудио
            speaker_wav: Альтернативный референсный голос
            language: Язык синтеза
            
        Returns:
            Dict с полями: audio_path, duration_sec, latency_ms, sample_rate
        """
        start_time = time.time()
        
        try:
            # Генерация уникального имени файла если не указан путь
            if not output_path:
                import uuid
                import tempfile
                output_path = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4()}.wav")
            
            # Параметры
            lang = language or self.language
            ref_speaker = speaker_wav or self.speaker_wav
            
            # КЛОНИРОВАНИЕ ГОЛОСА через speaker_wav
            if ref_speaker and os.path.exists(ref_speaker):
                logger.info(f"Используется клонирование голоса: {ref_speaker}")
                
                # Конвертируем speaker_wav в правильный формат если нужно
                import soundfile as sf
                try:
                    # Проверяем формат
                    data, sr = sf.read(ref_speaker)
                    if sr != 22050:
                        # Пересохраняем в правильном формате
                        import tempfile
                        import uuid
                        temp_speaker = os.path.join(tempfile.gettempdir(), f"speaker_temp_{uuid.uuid4()}.wav")
                        import librosa
                        data_resampled = librosa.resample(data, orig_sr=sr, target_sr=22050)
                        sf.write(temp_speaker, data_resampled, 22050)
                        ref_speaker = temp_speaker
                        logger.info("Speaker wav переконвертирован в 22050Hz")
                except Exception as e:
                    logger.warning(f"Не удалось проверить/конвертировать speaker_wav: {e}")
                
                # Синтез с клонированием
                self.tts.tts_to_file(
                    text=text,
                    file_path=output_path,
                    speaker_wav=ref_speaker,
                    language=lang
                )
            else:
                # БЕЗ клонирования - используем встроенный голос
                logger.info("Используется встроенный голос модели")
                
                # Пробуем разные способы получить speakers
                speakers = None
                
                # Способ 1: прямой атрибут
                if hasattr(self.tts, 'speakers') and self.tts.speakers:
                    speakers = self.tts.speakers
                    logger.info(f"Найдены speakers (способ 1): {speakers}")
                
                # Способ 2: через synthesizer
                if not speakers and hasattr(self.tts, 'synthesizer'):
                    synth = self.tts.synthesizer
                    if hasattr(synth, 'tts_model'):
                        model = synth.tts_model
                        if hasattr(model, 'speaker_manager') and model.speaker_manager:
                            sm = model.speaker_manager
                            if hasattr(sm, 'speaker_ids') and sm.speaker_ids:
                                speakers = list(sm.speaker_ids.keys())
                                logger.info(f"Найдены speakers (способ 2): {speakers}")
                            elif hasattr(sm, 'speakers') and sm.speakers:
                                speakers = list(sm.speakers.keys())
                                logger.info(f"Найдены speakers (способ 3): {speakers}")
                
                # Если всё равно не нашли - используем дефолтное имя
                if not speakers or len(speakers) == 0:
                    logger.warning("Speakers не найдены, используем 'Claribel Dervla'")
                    speakers = ['Claribel Dervla']  # Дефолтный спикер XTTS
                
                logger.info(f"Финальный выбор спикера: {speakers[0]}")
                
                self.tts.tts_to_file(
                    text=text,
                    file_path=output_path,
                    speaker=speakers[0],
                    language=lang
                )
            
            # Получение информации об аудио
            import soundfile as sf
            audio_info = sf.info(output_path)
            duration_sec = audio_info.duration
            sample_rate = audio_info.samplerate
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            logger.info(
                f"TTS: '{text[:30]}...' → {duration_sec:.1f}s аудио [{latency_ms}ms]"
            )
            
            return {
                'audio_path': output_path,
                'duration_sec': duration_sec,
                'latency_ms': latency_ms,
                'sample_rate': sample_rate
            }
            
        except Exception as e:
            logger.error(f"Ошибка синтеза речи: {e}", exc_info=True)
            raise


    
    async def synthesize_stream(self, text_stream):
        """Стриминговый синтез с батчингом"""
        import re
        
        buffer = ""
        sentence_count = 0
        pending_sentences = []
        
        logger.info("🎤 Начало стримингового TTS (batch mode)...")
        
        async def synthesize_batch(sentences):
            """Синтезирует несколько предложений параллельно"""
            if not sentences:
                return
            
            # Батчим по 2 предложения
            import asyncio
            tasks = [self.synthesize(sent) for sent in sentences]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Ошибка синтеза: {result}")
                    continue
                
                with open(result['audio_path'], 'rb') as f:
                    audio_bytes = f.read()
                
                yield {
                    'audio': audio_bytes,
                    'text': sentences[i],
                    'duration_sec': result['duration_sec'],
                    'sentence_index': sentence_count + i + 1,
                    'done': False
                }
                
                if os.path.exists(result['audio_path']):
                    os.remove(result['audio_path'])
        
        async for chunk in text_stream:
            if chunk.get('error'):
                logger.error(f"Ошибка в LLM стриме: {chunk['error']}")
                break
            
            token = chunk.get('token', '')
            buffer += token
            
            # Ищем завершённые предложения
            sentences = re.split(r'([.!?]\s+)', buffer)
            
            while len(sentences) >= 2:
                sentence = sentences[0] + (sentences[1] if len(sentences) > 1 else '')
                sentence = sentence.strip()
                
                if sentence and len(sentence) > 3:
                    pending_sentences.append(sentence)
                    
                    # Когда накопилось 2 предложения - батчим!
                    if len(pending_sentences) >= 2:
                        logger.info(f"📦 Batch синтез: {len(pending_sentences)} предложений")
                        
                        async for audio_chunk in synthesize_batch(pending_sentences):
                            sentence_count += 1
                            audio_chunk['sentence_index'] = sentence_count
                            yield audio_chunk
                        
                        pending_sentences = []
                
                buffer = ''.join(sentences[2:]) if len(sentences) > 2 else ''
                sentences = re.split(r'([.!?]\s+)', buffer)
            
            # Если LLM завершил
            if chunk.get('done'):
                # Добавляем остаток буфера
                if buffer.strip():
                    pending_sentences.append(buffer.strip())
                
                # Синтезируем оставшиеся
                if pending_sentences:
                    logger.info(f"📦 Финальный batch: {len(pending_sentences)} предложений")
                    
                    async for audio_chunk in synthesize_batch(pending_sentences):
                        sentence_count += 1
                        audio_chunk['sentence_index'] = sentence_count
                        yield audio_chunk
                
                logger.success(f"✅ TTS стрим завершён ({sentence_count} предложений)")
                yield {
                    'audio': b'',
                    'text': '',
                    'done': True,
                    'total_sentences': sentence_count
                }
                break
    
    async def synthesize_batch(
        self,
        texts: list[str],
        output_dir: str = None
    ) -> list[Dict]:
        """
        Пакетный синтез
        
        Args:
            texts: Список текстов
            output_dir: Директория для сохранения
            
        Returns:
            Список результатов синтеза
        """
        import tempfile
        output_dir = output_dir or tempfile.gettempdir()
        results = []
        
        for i, text in enumerate(texts):
            output_path = os.path.join(output_dir, f"tts_batch_{i}.wav")
            
            try:
                result = await self.synthesize(text, output_path)
                results.append(result)
            except Exception as e:
                logger.error(f"Ошибка в пакетном синтезе {i}: {e}")
                results.append({
                    'audio_path': None,
                    'error': str(e)
                })
        
        return results
    
    def set_speaker(self, speaker_wav_path: str):
        """
        Установить новый референсный голос
        
        Args:
            speaker_wav_path: Путь к WAV файлу с голосом (5-10 сек)
        """
        if not os.path.exists(speaker_wav_path):
            raise FileNotFoundError(f"Файл голоса не найден: {speaker_wav_path}")
        
        self.speaker_wav = speaker_wav_path
        logger.info(f"Установлен новый референсный голос: {speaker_wav_path}")
    
    def get_supported_languages(self) -> list[str]:
        """Получить список поддерживаемых языков"""
        return [
            'ru',  # Русский
            'en',  # Английский
            'es',  # Испанский
            'fr',  # Французский
            'de',  # Немецкий
            'it',  # Итальянский
            'pt',  # Португальский
            'pl',  # Польский
            'tr',  # Турецкий
            'nl',  # Голландский
            'cs',  # Чешский
            'ar',  # Арабский
            'zh-cn',  # Китайский
            'ja',  # Японский
            'ko',  # Корейский
            'hu',  # Венгерский
        ]
    
    def validate_text(self, text: str) -> bool:
        """
        Проверить валидность текста для синтеза
        
        Args:
            text: Входной текст
            
        Returns:
            True если текст валидный
        """
        if not text or len(text.strip()) == 0:
            logger.warning("Пустой текст для TTS")
            return False
        
        if len(text) > 5000:
            logger.warning(f"Слишком длинный текст ({len(text)} символов)")
            return False
        
        return True