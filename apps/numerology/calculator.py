"""
Калькулятор Мультинумерологии
4 базовых расчёта + сравнение совместимости
"""
import re
from typing import Dict, Optional, Tuple, List
from loguru import logger


class NumerologyCalculator:
    """Калькулятор нумерологических расчётов"""
    
    # ============ БАЗОВЫЕ РАСЧЁТЫ ============
    
    @staticmethod
    def parse_date(date_str: str) -> Optional[Tuple[int, int, int]]:
        """
        Парсинг даты из строки
        Поддерживает форматы: 
        - DD.MM.YYYY, DD/MM/YYYY, DD-MM-YYYY
        - DD MM YYYY (через пробелы)
        - DDMMYYYY (слитно)
        
        Returns:
            (день, месяц, год) или None
        """
        # Убираем лишние пробелы
        date_str = date_str.strip()
        
        # Паттерны для разных форматов
        patterns = [
            r'(\d{1,2})[./\-](\d{1,2})[./\-](\d{4})',  # DD.MM.YYYY
            r'(\d{1,2})\s+(\d{1,2})\s+(\d{4})',        # DD MM YYYY
            r'^(\d{2})(\d{2})(\d{4})$',                 # DDMMYYYY (слитно)
        ]
        
        for pattern in patterns:
            match = re.search(pattern, date_str)
            if match:
                day = int(match.group(1))
                month = int(match.group(2))
                year = int(match.group(3))
                
                # Валидация
                if 1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2100:
                    return (day, month, year)
        
        return None
    
    @staticmethod
    def sum_digits(number: int) -> int:
        """Сумма цифр числа"""
        return sum(int(d) for d in str(abs(number)))
    
    @staticmethod
    def reduce_to_single(number: int, max_value: int = 9) -> int:
        """
        Приводит число к однозначному (или до max_value)
        Например: 28 → 2+8=10 → 1+0=1
        """
        while number > max_value:
            number = NumerologyCalculator.sum_digits(number)
        return number
    
    # ============ 4 ОСНОВНЫХ РАСЧЁТА ============
    
    @classmethod
    def growth_point(cls, day: int) -> int:
        """
        1. ТОЧКА РОСТА
        Берём день рождения и складываем цифры до 1-11
        
        Примеры:
        - День 5 → 5
        - День 13 → 1+3 = 4
        - День 29 → 2+9 = 11 (оставляем 11)
        """
        if day < 10:
            return day
        
        result = cls.sum_digits(day)
        
        # Если больше 11 — продолжаем складывать
        while result > 11:
            result = cls.sum_digits(result)
        
        return result
    
    @classmethod
    def hidden_talent(cls, month: int) -> int:
        """
        2. СКРЫТЫЙ ТАЛАНТ
        Берём месяц и складываем цифры до 1-12
        
        Примеры:
        - Месяц 5 → 5
        - Месяц 10 → 1+0 = 1
        - Месяц 12 → оставляем 12 (или 1+2=3)
        """
        if month < 10:
            return month
        
        # 10 → 1, 11 → 2, 12 → 3
        result = cls.sum_digits(month)
        return result
    
    @classmethod
    def soul_interest(cls, year: int) -> int:
        """
        3. ИНТЕРЕС ДУШИ
        Складываем все цифры года (НЕ приводим к однозначному!)
        
        Примеры:
        - 1990 → 1+9+9+0 = 19
        - 1985 → 1+9+8+5 = 23
        - 2000 → 2+0+0+0 = 2
        """
        return cls.sum_digits(year)
    
    @classmethod
    def profession_number(cls, day: int, month: int, year: int) -> int:
        """
        4. ЧИСЛО ПРОФЕССИИ
        Перемножаем день × месяц × год, берём ПЕРВУЮ цифру
        
        Примеры:
        - 13.05.1990 → 13 × 5 × 1990 = 129350 → первая цифра = 1
        - 07.11.1985 → 7 × 11 × 1985 = 153195 → первая цифра = 1
        """
        product = day * month * year
        first_digit = int(str(product)[0])
        return first_digit
    
    # ============ ПОЛНЫЙ РАСЧЁТ ============
    
    @classmethod
    def full_calculation(cls, date_str: str) -> Optional[Dict]:
        """
        Полный расчёт всех 4 показателей по дате рождения
        
        Args:
            date_str: Дата в формате DD.MM.YYYY
            
        Returns:
            Словарь с результатами или None если дата невалидна
        """
        parsed = cls.parse_date(date_str)
        if not parsed:
            return None
        
        day, month, year = parsed
        
        return {
            'date': f"{day:02d}.{month:02d}.{year}",
            'day': day,
            'month': month,
            'year': year,
            'growth_point': cls.growth_point(day),
            'hidden_talent': cls.hidden_talent(month),
            'soul_interest': cls.soul_interest(year),
            'profession': cls.profession_number(day, month, year)
        }
    
    # ============ СРАВНЕНИЕ СОВМЕСТИМОСТИ ============
    
    @classmethod
    def compare_compatibility(cls, date1: str, date2: str) -> Optional[Dict]:
        """
        Сравнение совместимости двух людей по всем 4 параметрам
        
        Returns:
            Словарь с результатами сравнения
        """
        calc1 = cls.full_calculation(date1)
        calc2 = cls.full_calculation(date2)
        
        if not calc1 or not calc2:
            return None
        
        # Проверяем совпадения
        matches = []
        
        # 1. Точка роста
        if calc1['growth_point'] == calc2['growth_point']:
            matches.append({
                'type': 'growth_point',
                'name': 'Точка роста',
                'value': calc1['growth_point'],
                'emoji': '🌱'
            })
        
        # 2. Скрытый талант
        if calc1['hidden_talent'] == calc2['hidden_talent']:
            matches.append({
                'type': 'hidden_talent',
                'name': 'Скрытый талант',
                'value': calc1['hidden_talent'],
                'emoji': '✨'
            })
        
        # 3. Интерес души (проверяем пересечение цифр)
        digits1 = set(str(calc1['soul_interest']))
        digits2 = set(str(calc2['soul_interest']))
        common_digits = digits1 & digits2
        
        if common_digits:
            matches.append({
                'type': 'soul_interest',
                'name': 'Интерес души',
                'value': f"{calc1['soul_interest']} и {calc2['soul_interest']}",
                'common_digits': list(common_digits),
                'emoji': '💫'
            })
        
        # 4. Профессия
        if calc1['profession'] == calc2['profession']:
            matches.append({
                'type': 'profession',
                'name': 'Число профессии',
                'value': calc1['profession'],
                'emoji': '💼'
            })
        
        return {
            'person1': calc1,
            'person2': calc2,
            'matches': matches,
            'match_count': len(matches),
            'compatibility_percent': len(matches) * 25  # 4 параметра = 100%
        }
    
    # ============ ФОРМАТИРОВАНИЕ РЕЗУЛЬТАТОВ ============
    
    @classmethod
    def format_single_result(cls, result: Dict) -> str:
        """Форматирование результата для одного человека"""
        return (
            f"📅 Дата: {result['date']}\n\n"
            f"🌱 *Точка роста:* {result['growth_point']}\n"
            f"✨ *Скрытый талант:* {result['hidden_talent']}\n"
            f"💫 *Интерес души:* {result['soul_interest']}\n"
            f"💼 *Число профессии:* {result['profession']}"
        )
    
    @classmethod
    def format_compatibility_result(cls, result: Dict) -> str:
        """Форматирование результата совместимости"""
        lines = [
            f"👤 Человек 1: {result['person1']['date']}",
            f"👤 Человек 2: {result['person2']['date']}",
            ""
        ]
        
        if result['matches']:
            lines.append(f"🔥 *НАЙДЕНО СОВПАДЕНИЙ: {result['match_count']}*\n")
            
            for match in result['matches']:
                lines.append(f"{match['emoji']} *{match['name']}:* {match['value']}")
            
            lines.append(f"\n💯 Совместимость: {result['compatibility_percent']}%")
        else:
            lines.append("😔 Совпадений не найдено")
        
        return "\n".join(lines)


# ============ ИНТЕГРАЦИЯ С LLM (TOOLS) ============

def calculate_numerology(date: str) -> Dict:
    """
    Tool: Расчёт нумерологии по дате рождения
    
    Args:
        date: Дата рождения в формате DD.MM.YYYY
        
    Returns:
        Результаты всех 4 расчётов
    """
    calc = NumerologyCalculator()
    result = calc.full_calculation(date)
    
    if not result:
        return {"error": f"Не удалось распознать дату: {date}"}
    
    return result


def compare_numerology(date1: str, date2: str) -> Dict:
    """
    Tool: Сравнение совместимости двух людей
    
    Args:
        date1: Дата рождения первого человека
        date2: Дата рождения второго человека
        
    Returns:
        Результаты сравнения
    """
    calc = NumerologyCalculator()
    result = calc.compare_compatibility(date1, date2)
    
    if not result:
        return {"error": "Не удалось распознать одну из дат"}
    
    return result


def extract_date_from_text(text: str) -> Optional[str]:
    """
    Извлечение даты из текста пользователя
    
    Примеры:
    - "Я родился 15 марта 1990" → "15.03.1990"
    - "моя дата рождения 15.03.1990" → "15.03.1990"
    - "15/03/1990" → "15.03.1990"
    - "16 02 2001" → "16.02.2001"
    - "дата 16022001" → "16.02.2001"
    - "1602 2001" → "16.02.2001"
    - "16 022001" → "16.02.2001"
    """
    # Месяцы словами
    months = {
        'января': 1, 'февраля': 2, 'марта': 3, 'апреля': 4,
        'мая': 5, 'июня': 6, 'июля': 7, 'августа': 8,
        'сентября': 9, 'октября': 10, 'ноября': 11, 'декабря': 12,
        'январь': 1, 'февраль': 2, 'март': 3, 'апрель': 4,
        'май': 5, 'июнь': 6, 'июль': 7, 'август': 8,
        'сентябрь': 9, 'октябрь': 10, 'ноябрь': 11, 'декабрь': 12
    }
    
    text_lower = text.lower()
    
    # Паттерн: "15 марта 1990"
    for month_name, month_num in months.items():
        pattern = rf'(\d{{1,2}})\s+{month_name}\s+(\d{{4}})'
        match = re.search(pattern, text_lower)
        if match:
            day = int(match.group(1))
            year = int(match.group(2))
            return f"{day:02d}.{month_num:02d}.{year}"
    
    # Паттерн: DD.MM.YYYY или DD/MM/YYYY или DD-MM-YYYY
    pattern = r'(\d{1,2})[./\-](\d{1,2})[./\-](\d{4})'
    match = re.search(pattern, text)
    if match:
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}.{month:02d}.{year}"
    
    # Паттерн: DD MM YYYY (через пробелы, 3 числа)
    pattern = r'(\d{1,2})\s+(\d{1,2})\s+(\d{4})'
    match = re.search(pattern, text)
    if match:
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}.{month:02d}.{year}"
    
    # Паттерн: DDMM YYYY (4 цифры пробел 4 цифры) - например "1602 2001"
    pattern = r'\b(\d{2})(\d{2})\s+(\d{4})\b'
    match = re.search(pattern, text)
    if match:
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}.{month:02d}.{year}"
    
    # Паттерн: DD MMYYYY (2 цифры пробел 6 цифр) - например "16 022001"
    pattern = r'\b(\d{1,2})\s+(\d{2})(\d{4})\b'
    match = re.search(pattern, text)
    if match:
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}.{month:02d}.{year}"
    
    # Паттерн: DDMMYYYY (слитно, 8 цифр)
    pattern = r'\b(\d{2})(\d{2})(\d{4})\b'
    match = re.search(pattern, text)
    if match:
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}.{month:02d}.{year}"
    
    # Паттерн: D MM YYYY или DD M YYYY (одна цифра дня или месяца)
    pattern = r'\b(\d{1,2})\s+(\d{1,2})\s+(\d{4})\b'
    match = re.search(pattern, text)
    if match:
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}.{month:02d}.{year}"
    
    return None


def extract_two_dates_from_text(text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Извлечение двух дат из текста для сравнения
    
    Примеры:
    - "сравни 15.03.1990 и 20.05.1985"
    - "я родился 15 марта 1990, она 20 мая 1985"
    - "16 02 2001 и 25 12 1995"
    """
    dates = []
    
    # Ищем все даты в формате DD.MM.YYYY
    pattern = r'(\d{1,2})[./\-](\d{1,2})[./\-](\d{4})'
    for match in re.finditer(pattern, text):
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            dates.append(f"{day:02d}.{month:02d}.{year}")
    
    # Ищем даты через пробелы: DD MM YYYY
    pattern = r'(\d{1,2})\s+(\d{1,2})\s+(\d{4})'
    for match in re.finditer(pattern, text):
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            date_str = f"{day:02d}.{month:02d}.{year}"
            if date_str not in dates:
                dates.append(date_str)
    
    # Ищем слитные даты: DDMMYYYY
    pattern = r'\b(\d{2})(\d{2})(\d{4})\b'
    for match in re.finditer(pattern, text):
        day = int(match.group(1))
        month = int(match.group(2))
        year = int(match.group(3))
        if 1 <= day <= 31 and 1 <= month <= 12:
            date_str = f"{day:02d}.{month:02d}.{year}"
            if date_str not in dates:
                dates.append(date_str)
    
    # Ищем даты словами
    months = {
        'января': 1, 'февраля': 2, 'марта': 3, 'апреля': 4,
        'мая': 5, 'июня': 6, 'июля': 7, 'августа': 8,
        'сентября': 9, 'октября': 10, 'ноября': 11, 'декабря': 12
    }
    
    text_lower = text.lower()
    for month_name, month_num in months.items():
        pattern = rf'(\d{{1,2}})\s+{month_name}\s+(\d{{4}})'
        for match in re.finditer(pattern, text_lower):
            day = int(match.group(1))
            year = int(match.group(2))
            date_str = f"{day:02d}.{month_num:02d}.{year}"
            if date_str not in dates:
                dates.append(date_str)
    
    if len(dates) >= 2:
        return dates[0], dates[1]
    elif len(dates) == 1:
        return dates[0], None
    
    return None, None


# ============ ТЕСТЫ ============

if __name__ == "__main__":
    calc = NumerologyCalculator()
    
    # Тест парсинга
    print("=" * 50)
    print("ТЕСТ ПАРСИНГА ДАТ")
    print("=" * 50)
    
    test_dates = [
        "15.03.1990",
        "07/11/1985",
        "25-12-2000",
        "я родился 15 марта 1990",
        "16 02 2001",
        "1602 2001",          # ← НОВЫЙ ФОРМАТ!
        "16 022001",          # ← НОВЫЙ ФОРМАТ!
        "16022001",
        "дай точку роста моя дата 1602 2001",  # ← РЕАЛЬНЫЙ ЗАПРОС
        "моя дата рождения 16 02 2001 какой талант",
    ]
    
    for d in test_dates:
        extracted = extract_date_from_text(d)
        print(f"'{d}' → {extracted}")
    
    # Тест расчётов
    print("\n" + "=" * 50)
    print("ТЕСТ РАСЧЁТОВ")
    print("=" * 50)
    
    test_calcs = ["13.05.1990", "07.11.1985", "25.12.2000"]
    
    for date in test_calcs:
        result = calc.full_calculation(date)
        if result:
            print(f"\n{date}:")
            print(f"  Точка роста: {result['growth_point']}")
            print(f"  Скрытый талант: {result['hidden_talent']}")
            print(f"  Интерес души: {result['soul_interest']}")
            print(f"  Профессия: {result['profession']}")
    
    # Тест совместимости
    print("\n" + "=" * 50)
    print("ТЕСТ СОВМЕСТИМОСТИ")
    print("=" * 50)
    
    compat = calc.compare_compatibility("13.05.1990", "07.11.1985")
    if compat:
        print(calc.format_compatibility_result(compat))
    
    # Тест извлечения двух дат
    print("\n" + "=" * 50)
    print("ТЕСТ ИЗВЛЕЧЕНИЯ ДВУХ ДАТ")
    print("=" * 50)
    
    test_texts = [
        "сравни 15.03.1990 и 20.05.1985",
        "я родился 15 марта 1990, она 20 мая 1985",
        "совместимость между 01.01.2000 и 31.12.1999"
    ]
    
    for text in test_texts:
        d1, d2 = extract_two_dates_from_text(text)
        print(f"{text} → {d1}, {d2}")