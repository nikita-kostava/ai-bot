"""
LoRA Fine-tuning для Qwen на CPU
Использует коррекции из базы данных
"""
import os
import json
from datetime import datetime
from typing import Optional

from loguru import logger


def run_lora_finetune(
    data_path: str,
    output_dir: str = "models/adapters/latest",
    base_model: str = "Qwen/Qwen2.5-7B-Instruct",
    num_epochs: int = 3,
    batch_size: int = 1,
    learning_rate: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_length: int = 512
) -> dict:
    """
    Запуск LoRA fine-tuning
    
    Args:
        data_path: Путь к JSON с данными обучения
        output_dir: Куда сохранить адаптер
        base_model: Базовая модель (для токенизатора)
        num_epochs: Количество эпох
        batch_size: Размер батча (1 для CPU)
        learning_rate: Скорость обучения
        lora_r: LoRA rank
        lora_alpha: LoRA alpha
        max_length: Максимальная длина последовательности
        
    Returns:
        Словарь с результатами обучения
    """
    
    logger.info("=" * 50)
    logger.info("🚀 ЗАПУСК LORA FINE-TUNING")
    logger.info("=" * 50)
    
    start_time = datetime.now()
    
    try:
        # Импорты (тяжёлые, поэтому здесь)
        logger.info("📦 Загрузка библиотек...")
        
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForCausalLM,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling
        )
        from peft import LoraConfig, get_peft_model, TaskType
        from datasets import Dataset
        
        # Проверка данных
        logger.info(f"📄 Загрузка данных: {data_path}")
        
        with open(data_path, 'r', encoding='utf-8') as f:
            training_data = json.load(f)
        
        logger.info(f"📊 Загружено {len(training_data)} примеров")
        
        if len(training_data) < 5:
            raise ValueError(f"Слишком мало данных: {len(training_data)}. Минимум 5.")
        
        # Загрузка токенизатора
        logger.info(f"🔤 Загрузка токенизатора: {base_model}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            base_model,
            trust_remote_code=True,
            padding_side="right"
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Подготовка датасета
        logger.info("📝 Подготовка датасета...")
        
        def format_instruction(example):
            """Форматирование в ChatML формат"""
            instruction = example.get('instruction', '')
            input_text = example.get('input', '')
            output = example.get('output', '')
            
            if input_text:
                prompt = f"<|im_start|>user\n{instruction}\n{input_text}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
            else:
                prompt = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
            
            return prompt
        
        # Создание текстов для обучения
        texts = [format_instruction(ex) for ex in training_data]
        
        # Токенизация
        logger.info("🔢 Токенизация...")
        
        def tokenize_function(examples):
            return tokenizer(
                examples['text'],
                truncation=True,
                max_length=max_length,
                padding='max_length'
            )
        
        dataset = Dataset.from_dict({'text': texts})
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=['text']
        )
        
        logger.info(f"✅ Датасет готов: {len(tokenized_dataset)} примеров")
        
        # Загрузка модели
        logger.info(f"🧠 Загрузка модели: {base_model}")
        logger.info("⚠️ Это может занять несколько минут...")
        
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float32,  # CPU требует float32
            device_map="cpu",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        
        # Конфигурация LoRA
        logger.info("⚙️ Настройка LoRA...")
        
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        model = get_peft_model(model, lora_config)
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        
        logger.info(f"📊 Обучаемых параметров: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")
        
        # Директория для сохранения
        os.makedirs(output_dir, exist_ok=True)
        
        # Аргументы обучения
        logger.info("⚙️ Настройка обучения...")
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=4,
            learning_rate=learning_rate,
            warmup_steps=10,
            logging_steps=5,
            save_steps=50,
            save_total_limit=2,
            fp16=False,  # CPU не поддерживает
            bf16=False,
            optim="adamw_torch",
            lr_scheduler_type="cosine",
            max_grad_norm=1.0,
            report_to="none",
            dataloader_num_workers=0,
            remove_unused_columns=False
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False
        )
        
        # Trainer
        logger.info("🏋️ Создание Trainer...")
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator
        )
        
        # ОБУЧЕНИЕ!
        logger.info("=" * 50)
        logger.info("🚀 НАЧАЛО ОБУЧЕНИЯ")
        logger.info(f"   Эпох: {num_epochs}")
        logger.info(f"   Примеров: {len(tokenized_dataset)}")
        logger.info(f"   Batch size: {batch_size}")
        logger.info("=" * 50)
        
        trainer.train()
        
        # Сохранение
        logger.info(f"💾 Сохранение адаптера в {output_dir}...")
        
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        
        # Сохранение информации об обучении
        training_info = {
            "base_model": base_model,
            "num_epochs": num_epochs,
            "num_examples": len(training_data),
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "learning_rate": learning_rate,
            "trained_at": datetime.now().isoformat(),
            "training_time_minutes": (datetime.now() - start_time).total_seconds() / 60
        }
        
        with open(os.path.join(output_dir, "training_info.json"), 'w') as f:
            json.dump(training_info, f, indent=2)
        
        elapsed = datetime.now() - start_time
        
        logger.success("=" * 50)
        logger.success("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
        logger.success(f"   Время: {elapsed}")
        logger.success(f"   Адаптер: {output_dir}")
        logger.success("=" * 50)
        
        return {
            "success": True,
            "output_dir": output_dir,
            "num_examples": len(training_data),
            "elapsed_minutes": elapsed.total_seconds() / 60,
            "info": training_info
        }
        
    except Exception as e:
        logger.error(f"❌ Ошибка fine-tuning: {e}", exc_info=True)
        return {
            "success": False,
            "error": str(e)
        }


if __name__ == "__main__":
    # Тест
    import sys
    
    if len(sys.argv) < 2:
        print("Использование: python finetune.py <путь_к_данным.json>")
        sys.exit(1)
    
    result = run_lora_finetune(
        data_path=sys.argv[1],
        output_dir="models/adapters/test",
        num_epochs=1
    )
    
    print(f"\nРезультат: {result}")