"""
API роуты для голосового ассистента
"""
import os
import time
import uuid
import tempfile
import json
import base64
import asyncio
from datetime import datetime
from typing import List

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from loguru import logger

from apps.api.schemas import (
    TextQueryRequest, TextQueryResponse,
    AudioQueryResponse, FeedbackRequest, FeedbackResponse,
    DocumentUploadRequest, DocumentUploadResponse, DocumentInfo,
    SessionInfo, RetrievedChunk, DialogMetrics
)

router = APIRouter()


def get_or_create_session(session_id: str = None, user_id: str = None) -> str:
    """Получить или создать сессию"""
    if not session_id:
        session_id = str(uuid.uuid4())
        logger.info(f"Создана новая сессия: {session_id}")
    return session_id


@router.post("/query/text", response_model=TextQueryResponse, tags=["Queries"])
async def text_query(request_data: TextQueryRequest, request: Request):
    """Текстовый запрос к ассистенту"""
    services = getattr(request.app.state, 'services', {})
    start_time = time.time()
    
    try:
        session_id = get_or_create_session(request_data.session_id, request_data.user_id)
        
        # RAG: поиск релевантного контекста
        retrieved_chunks = []
        retrieval_latency = 0
        context_text = None
        
        if request_data.use_rag and services.get('rag'):
            retrieval_start = time.time()
            results = await services['rag'].retrieve(request_data.text)
            retrieval_latency = int((time.time() - retrieval_start) * 1000)
            
            retrieved_chunks = [
                RetrievedChunk(
                    chunk_id=r['id'],
                    text=r['text'],
                    score=r['score'],
                    source=r['metadata'].get('source'),
                    metadata=r['metadata']
                )
                for r in results
            ]
            
            if retrieved_chunks:
                context_text = services['rag'].format_context(results)
        
        # LLM: генерация ответа
        llm_start = time.time()
        llm_response = await services['llm'].generate(
            user_message=request_data.text,
            context=context_text,
            session_id=session_id,
            max_history=request_data.max_history
        )
        llm_latency = int((time.time() - llm_start) * 1000)
        
        total_latency = int((time.time() - start_time) * 1000)
        
        # Сохранение в БД
        dialog_id = services['feedback'].save_dialog(
            session_id=session_id,
            user_text=request_data.text,
            llm_response=llm_response['text'],
            retrieved_chunk_ids=[c.chunk_id for c in retrieved_chunks],
            retrieval_scores=[c.score for c in retrieved_chunks],
            retrieval_latency_ms=retrieval_latency,
            llm_latency_ms=llm_latency,
            llm_tokens_input=llm_response.get('tokens_input'),
            llm_tokens_output=llm_response.get('tokens_output'),
            total_latency_ms=total_latency
        )
        
        metrics = DialogMetrics(
            retrieval_latency_ms=retrieval_latency,
            llm_latency_ms=llm_latency,
            total_latency_ms=total_latency,
            tokens_input=llm_response.get('tokens_input'),
            tokens_output=llm_response.get('tokens_output')
        )
        
        return TextQueryResponse(
            dialog_id=dialog_id,
            session_id=session_id,
            response=llm_response['text'],
            retrieved_chunks=retrieved_chunks,
            metrics=metrics,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Ошибка в text_query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query/audio", response_model=AudioQueryResponse, tags=["Queries"])
async def audio_query(
    request: Request,
    audio: UploadFile = File(...),
    session_id: str = Form(None),
    user_id: str = Form(None),
    use_rag: bool = Form(True),
    return_audio: bool = Form(True)
):
    """Голосовой запрос к ассистенту"""
    services = getattr(request.app.state, 'services', {})
    start_time = time.time()
    
    try:
        session_id = get_or_create_session(session_id, user_id)
        
        # Сохранение загруженного аудио
        audio_path = os.path.join(tempfile.gettempdir(), f"audio_{uuid.uuid4()}.wav")
        with open(audio_path, "wb") as f:
            f.write(await audio.read())
        
        # ASR: распознавание речи
        asr_start = time.time()
        asr_result = await services['asr'].transcribe(audio_path)
        asr_latency = int((time.time() - asr_start) * 1000)
        
        transcription = asr_result['text']
        logger.info(f"Распознано: {transcription}")
        
        # RAG: поиск контекста
        retrieved_chunks = []
        retrieval_latency = 0
        context_text = None
        
        if use_rag and services.get('rag'):
            retrieval_start = time.time()
            results = await services['rag'].retrieve(transcription)
            retrieval_latency = int((time.time() - retrieval_start) * 1000)
            
            retrieved_chunks = [
                RetrievedChunk(
                    chunk_id=r['id'],
                    text=r['text'],
                    score=r['score'],
                    source=r['metadata'].get('source'),
                    metadata=r['metadata']
                )
                for r in results
            ]
            
            if retrieved_chunks:
                context_text = services['rag'].format_context(results)
        
        # LLM: генерация ответа
        llm_start = time.time()
        llm_response = await services['llm'].generate(
            user_message=transcription,
            context=context_text,
            session_id=session_id
        )
        llm_latency = int((time.time() - llm_start) * 1000)
        
        response_text = llm_response['text']
        
        # TTS: синтез речи
        audio_url = None
        audio_duration = None
        tts_latency = 0
        
        if return_audio and services.get('tts'):
            tts_start = time.time()
            tts_result = await services['tts'].synthesize(response_text)
            tts_latency = int((time.time() - tts_start) * 1000)
            
            audio_filename = os.path.basename(tts_result['audio_path'])
            audio_url = f"/api/v1/audio/{audio_filename}"
            audio_duration = tts_result.get('duration_sec')
        
        total_latency = int((time.time() - start_time) * 1000)
        
        # Сохранение в БД
        dialog_id = services['feedback'].save_dialog(
            session_id=session_id,
            user_text=transcription,
            llm_response=response_text,
            audio_duration_sec=asr_result.get('duration'),
            asr_confidence=asr_result.get('confidence'),
            asr_latency_ms=asr_latency,
            retrieved_chunk_ids=[c.chunk_id for c in retrieved_chunks],
            retrieval_scores=[c.score for c in retrieved_chunks],
            retrieval_latency_ms=retrieval_latency,
            llm_latency_ms=llm_latency,
            llm_tokens_input=llm_response.get('tokens_input'),
            llm_tokens_output=llm_response.get('tokens_output'),
            tts_latency_ms=tts_latency,
            tts_audio_duration_sec=audio_duration,
            total_latency_ms=total_latency
        )
        
        # Удаление временного файла
        if os.path.exists(audio_path):
            os.remove(audio_path)
        
        metrics = DialogMetrics(
            asr_latency_ms=asr_latency,
            retrieval_latency_ms=retrieval_latency,
            llm_latency_ms=llm_latency,
            tts_latency_ms=tts_latency,
            total_latency_ms=total_latency,
            asr_confidence=asr_result.get('confidence'),
            tokens_input=llm_response.get('tokens_input'),
            tokens_output=llm_response.get('tokens_output')
        )
        
        return AudioQueryResponse(
            dialog_id=dialog_id,
            session_id=session_id,
            transcription=transcription,
            response=response_text,
            audio_url=audio_url,
            audio_duration_sec=audio_duration,
            retrieved_chunks=retrieved_chunks,
            metrics=metrics,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Ошибка в audio_query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query/audio/stream", tags=["Queries"])
async def audio_query_stream(
    request: Request,
    audio: UploadFile = File(...),
    session_id: str = Form(None),
    user_id: str = Form(None),
    use_rag: bool = Form(True)
):
    """СТРИМИНГОВЫЙ голосовой запрос - аудио отдаётся по предложениям"""
    services = getattr(request.app.state, 'services', {})
    
    async def stream_generator():
        try:
            session_id_final = get_or_create_session(session_id, user_id)
            
            # Сохранение загруженного аудио
            audio_path = os.path.join(tempfile.gettempdir(), f"audio_{uuid.uuid4()}.wav")
            with open(audio_path, "wb") as f:
                f.write(await audio.read())
            
            # 1. ASR
            logger.info("🎙️ Шаг 1: ASR...")
            asr_result = await services['asr'].transcribe(audio_path)
            transcription = asr_result['text']
            logger.info(f"✅ Распознано: {transcription}")
            
            yield f"data: {json.dumps({'type': 'transcription', 'text': transcription})}\n\n"
            
            # 2. RAG ПАРАЛЛЕЛЬНО с подготовкой
            rag_task = None
            if use_rag and services.get('rag'):
                logger.info("📚 Шаг 2: RAG (параллельно)...")
                rag_task = asyncio.create_task(services['rag'].retrieve(transcription))
            
            # Получаем контекст
            context_text = None
            if rag_task:
                results = await rag_task
                if results:
                    context_text = services['rag'].format_context(results)
                    logger.info(f"✅ Найдено {len(results)} чанков")
            
            # 3. LLM СТРИМ + TTS СТРИМ
            logger.info("🚀 Шаг 3: Стриминг LLM → TTS...")
            
            llm_stream = services['llm'].generate_stream(
                user_message=transcription,
                context=context_text,
                session_id=session_id_final
            )
            
            tts_stream = services['tts'].synthesize_stream(llm_stream)
            
            sentence_index = 0
            async for audio_chunk in tts_stream:
                if audio_chunk.get('done'):
                    yield f"data: {json.dumps({'type': 'done', 'total_sentences': audio_chunk.get('total_sentences', 0)})}\n\n"
                    break
                
                sentence_index += 1
                audio_b64 = base64.b64encode(audio_chunk['audio']).decode('utf-8')
                
                yield f"data: {json.dumps({'type': 'audio', 'audio': audio_b64, 'text': audio_chunk['text'], 'index': sentence_index})}\n\n"
                
                logger.info(f"📤 Отправлено предложение #{sentence_index}")
            
            # Удаление временного файла
            if os.path.exists(audio_path):
                os.remove(audio_path)
            
            logger.success("✅ Стриминг завершён!")
            
        except Exception as e:
            logger.error(f"Ошибка в стриминге: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
    
    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@router.websocket("/ws/voice")
async def websocket_voice(websocket: WebSocket):
    """WebSocket для real-time голосового взаимодействия"""
    await websocket.accept()
    services = getattr(websocket.app.state, 'services', {})
    
    logger.info("🔌 WebSocket подключён")
    
    try:
        while True:
            # Получаем данные (JSON с аудио)
            data = await websocket.receive_json()
            
            message_type = data.get('type')
            
            if message_type == 'audio':
                # Декодируем base64 аудио
                audio_b64 = data.get('audio')
                session_id = data.get('session_id')
                use_rag = data.get('use_rag', True)
                
                # Декодируем и сохраняем
                audio_bytes = base64.b64decode(audio_b64)
                audio_path = os.path.join(tempfile.gettempdir(), f"ws_audio_{uuid.uuid4()}.wav")
                
                with open(audio_path, 'wb') as f:
                    f.write(audio_bytes)
                
                # Обработка
                try:
                    # ASR
                    asr_result = await services['asr'].transcribe(audio_path)
                    transcription = asr_result['text']
                    
                    await websocket.send_json({
                        'type': 'transcription',
                        'text': transcription
                    })
                    
                    # RAG
                    context_text = None
                    if use_rag and services.get('rag'):
                        results = await services['rag'].retrieve(transcription)
                        if results:
                            context_text = services['rag'].format_context(results)
                    
                    # LLM стрим
                    llm_stream = services['llm'].generate_stream(
                        user_message=transcription,
                        context=context_text,
                        session_id=session_id
                    )
                    
                    # TTS стрим
                    tts_stream = services['tts'].synthesize_stream(llm_stream)
                    
                    # Отправляем аудио чанки
                    async for audio_chunk in tts_stream:
                        if audio_chunk.get('done'):
                            await websocket.send_json({
                                'type': 'done',
                                'total_sentences': audio_chunk.get('total_sentences', 0)
                            })
                            break
                        
                        audio_b64 = base64.b64encode(audio_chunk['audio']).decode('utf-8')
                        
                        await websocket.send_json({
                            'type': 'audio',
                            'audio': audio_b64,
                            'text': audio_chunk['text'],
                            'index': audio_chunk.get('sentence_index', 0)
                        })
                    
                    # Удаляем временный файл
                    if os.path.exists(audio_path):
                        os.remove(audio_path)
                
                except Exception as e:
                    logger.error(f"Ошибка обработки WebSocket аудио: {e}")
                    await websocket.send_json({
                        'type': 'error',
                        'error': str(e)
                    })
            
            elif message_type == 'ping':
                await websocket.send_json({'type': 'pong'})
            
    except WebSocketDisconnect:
        logger.info("🔌 WebSocket отключён")
    except Exception as e:
        logger.error(f"Ошибка WebSocket: {e}", exc_info=True)


@router.post("/feedback", response_model=FeedbackResponse, tags=["Feedback"])
async def submit_feedback(feedback_request: FeedbackRequest, request: Request):
    """Отправка фидбека на ответ"""
    services = getattr(request.app.state, 'services', {})
    try:
        feedback_id = services['feedback'].save_feedback(
            dialog_id=feedback_request.dialog_id,
            rating=feedback_request.rating.value,
            feedback_type=feedback_request.feedback_type.value if feedback_request.feedback_type else None,
            correction_text=feedback_request.correction_text,
            comment=feedback_request.comment
        )
        
        return FeedbackResponse(
            feedback_id=feedback_id,
            dialog_id=feedback_request.dialog_id,
            rating=feedback_request.rating.value
        )
        
    except Exception as e:
        logger.error(f"Ошибка сохранения фидбека: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents", response_model=DocumentUploadResponse, tags=["Documents"])
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(None),
    auto_index: bool = Form(True)
):
    """Загрузка документа в базу знаний"""
    services = getattr(request.app.state, 'services', {})
    try:
        file_path = f"data/raw/{uuid.uuid4()}_{file.filename}"
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        file_size = len(content)
        
        doc_id = services['feedback'].save_document(
            title=title or file.filename,
            source_path=file_path,
            file_size=file_size,
            content_type=file.content_type
        )
        
        indexed = False
        if auto_index and services.get('rag'):
            try:
                await services['rag'].index_document(file_path, doc_id)
                indexed = True
                logger.success(f"Документ {file.filename} проиндексирован")
            except Exception as e:
                logger.error(f"Ошибка индексации: {e}")
        
        return DocumentUploadResponse(
            document_id=doc_id,
            title=title or file.filename,
            file_path=file_path,
            file_size_bytes=file_size,
            message="Документ успешно загружен" + (" и проиндексирован" if indexed else ""),
            indexed=indexed
        )
        
    except Exception as e:
        logger.error(f"Ошибка загрузки документа: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents", response_model=List[DocumentInfo], tags=["Documents"])
async def list_documents(request: Request, limit: int = 100, offset: int = 0):
    """Получить список загруженных документов"""
    services = getattr(request.app.state, 'services', {})
    try:
        documents = services['feedback'].get_documents(limit=limit, offset=offset)
        return documents
    except Exception as e:
        logger.error(f"Ошибка получения документов: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/audio/{filename}", tags=["Audio"])
async def get_audio(filename: str):
    """Получить синтезированное аудио"""
    audio_path = os.path.join(tempfile.gettempdir(), filename)
    
    if not os.path.exists(audio_path):
        logger.error(f"Аудио файл не найден: {audio_path}")
        raise HTTPException(status_code=404, detail="Аудио не найдено")
    
    return FileResponse(
        audio_path,
        media_type="audio/wav",
        filename=filename
    )


@router.get("/sessions/{session_id}", response_model=SessionInfo, tags=["Sessions"])
async def get_session(session_id: str, request: Request):
    """Получить информацию о сессии"""
    services = getattr(request.app.state, 'services', {})
    try:
        session = services['feedback'].get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Сессия не найдена")
        return session
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка получения сессии: {e}")
        raise HTTPException(status_code=500, detail=str(e))