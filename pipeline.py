from transformers import AutoTokenizer
from catboost import CatBoostClassifier
import numpy as np
import json
import faiss
import sqlite3
import re
import Levenshtein
import onnxruntime as ort
import os
import math
import random
import time


class MatchingPipeline:
    def __init__(self, sbert_path, reranker_path, catboost_path, faiss_path, db_path):
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = min(4, os.cpu_count())

        self.sbert_model = ort.InferenceSession(
            sbert_path, 
            sess_options=sess_options, 
            providers=['CPUExecutionProvider']
        )

        self.reranker_model = ort.InferenceSession(
            reranker_path, 
            sess_options=sess_options, 
            providers=['CPUExecutionProvider']
        )

        self.sbert_tokenizer = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
        self.reranker_tokenizer = AutoTokenizer.from_pretrained("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

        self.catboost_model = CatBoostClassifier()
        self.catboost_model.load_model(catboost_path)

        self.index = faiss.read_index(faiss_path)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row 

        self.extractor = FeatureExtractor()
        
        self.lower_bound = 0.4 
        self.upper_bound = 0.87
        self.catboost_threshold = 0.876914

        self.all_ids = None
        self._cache_ids()

    def _cache_ids(self):
        """
        Выполняет in-memory кэширование всех идентификаторов товаров.
        """
        cursor = self.conn.cursor()
        cursor.execute("SELECT id FROM products")
        id_rows = cursor.fetchall()
        self.all_ids = [row["id"] for row in id_rows]

    def get_random_query(self):
        """
        Извлекает случайный товар из базы данных для тестирования пайплайна.

        Return:
            dict: Словарь с полным набором атрибутов случайного товара.
        """
        cursor = self.conn.cursor()

        if not self.all_ids:
            self._cache_ids()

        cursor.execute("SELECT * FROM products WHERE id = ?", (random.choice(self.all_ids), ))
        random_query = dict(cursor.fetchone())

        return random_query

    @staticmethod
    def sigmoid(x):
        """
        Преобразует сырые логиты нейросети в вероятности на отрезке [0, 1].
        """
        return (1 / (1 + np.exp(-x)))

    def _combine_texts(self, texts, model_type="sbert"):
        """
        Объединяет JSON-признаки товара в единую текстовую 
        строку с префиксами для подачи в модель.

        Args:
            texts (dict): Словарь с атрибутами товара.
            model_type (str): ["sbert" или "reranker"].

        Return:
            str: Сформированная строка контекста.
        """
        features = ["text", "count", "color", "article_number", "russian_size", 
                    "season", "gender", "material", "brand"]  
        prefix_name = ["", "Количество: ", "Цвет: ", "Артикул: ", "Размер: ", 
                       "Сезон: ", "Пол: ", "Материал: ", "Brand: "]

        if model_type == "reranker":
            features.append("description")
            prefix_name.append("")
            separator = " ; "
            global_prefix = ""
        elif model_type == "sbert":
            separator = " | "
            global_prefix = "query: "
        else:
            raise ValueError("model_type должен быть 'sbert' или 'reranker'")

        parts = []
        for feature, prefix in zip(features, prefix_name):
            val = texts.get(feature) 
            
            # 1. if val: отсекает None, пустые строки "", пустые списки [] и нули 
            # 2. isinstance(val, float) and math.isnan(val): отлавливает NaN
            if val and not (isinstance(val, float) and math.isnan(val)):
                parts.append(prefix + str(val))
                
        return global_prefix + separator.join(parts)

    def _sbert_predict(self, texts, max_length=256):
        """
        Генерирует векторные представления (эмбеддинги) с помощью Bi-encoder.

        Args:
            texts (list[dict]): Батч товаров в виде словарей.
            max_length (int): Ограничение длины контекста токенизатора.

        Return:
            np.ndarray: Матрица эмбеддингов формы (batch_size, hidden_size).
        """
        texts = [self._combine_texts(text) for text in texts]
        inputs = self.sbert_tokenizer(
            texts, 
            padding=True, 
            truncation=True, 
            max_length=max_length, 
            return_tensors="np"
        )
        
        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64)
        }
        
        embeddings = self.sbert_model.run(None, ort_inputs)[0]
        return embeddings

    def _reranker_predict(self, text1, text2, max_length=350):
        """
        Выполняет попарное семантическое сравнение запроса и кандидата.

        Args:
            text1 (list[str]): Размноженный текст товара-запроса.
            text2 (list[str]): Тексты товаров-кандидатов.
            max_length (int): Ограничение длины контекста.

        Return:
            np.ndarray: Одномерный массив сырых логитов уверенности модели.
        """
        inputs = self.reranker_tokenizer(
            text1, 
            text2, 
            truncation=True, 
            max_length=max_length, 
            padding=True, 
            return_tensors="np"
        )
        
        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }
        logits = self.reranker_model.run(None, ort_inputs)[0] 
        
        return logits[:, 0]

    def _extract_from_db(self, ids):
        """
        Выполняет извлечение данных о товарах из SQL.

        Args:
            ids (list[int]): Массив ID товаров, полученных от FAISS.

        Return:
            list[sqlite3.Row]: Батч строк базы данных.
        """
        cursor = self.conn.cursor()
        placeholders = ', '.join(['?'] * len(ids))
        query_db = f"SELECT * FROM products WHERE id IN ({placeholders})"
        cursor.execute(query_db, ids)
        rows = cursor.fetchall()

        return rows

    def predict(self, query, top_k=10):
        """
        Прогоняет товар-запрос через всю воронку матчинга:
        1. Извлечение эмбеддинга и поиск кандидатов в векторном пространстве (FAISS).
        2. Фильтрация и ранжирование через Cross-Encoder.
        3. Вычисление эвристик и классификация серой зоны через CatBoost.

        Args:
            query (dict): Товар-запрос со всеми атрибутами.
            top_k (int): Число кандидатов, которое выдает FAISS.

        Return:
            dict: Подробный результат инференса, включая список дубликатов, 
                  затраченное время инференса и т.д.
        """
        start_time = time.perf_counter()

        query_emb = self._sbert_predict([query])
        query_emb = query_emb.astype('float32') 
        faiss.normalize_L2(query_emb)

        cosine_sims, candidate_ids = self.index.search(query_emb, top_k)
        cosine_sims, candidate_ids = cosine_sims[0], candidate_ids[0]

        query_id = query["id"]
        mask = candidate_ids != query_id
        cosine_sims = cosine_sims[mask]
        candidate_ids = candidate_ids[mask]

        ids = [int(x) for x in candidate_ids]
        rows_unordered = self._extract_from_db(ids)

        cand_dict = {row["id"]: dict(row) for row in rows_unordered}
        candidates = []
        valid_cosine_sims = []
        for cid, sim in zip(ids, cosine_sims):
            if cid in cand_dict:
                candidates.append(cand_dict[cid])
                valid_cosine_sims.append(sim)

        texts1 = [self._combine_texts(query, "reranker")] * len(candidates)
        texts2 = [self._combine_texts(dict(cand), "reranker") for cand in candidates]
        logits = self._reranker_predict(texts1, texts2)
        bert_probs = self.sigmoid(logits)

        duplicates = []
        cb_logits = []
        cb_sims = []
        potential_duplicates = []

        for logit, cos_sim, bert_prob, cand in zip(logits, valid_cosine_sims, bert_probs, candidates):
            if bert_prob >= self.upper_bound:
                duplicates.append((cand, bert_prob, "Reranker"))
            elif bert_prob > self.lower_bound:
                cb_logits.append(logit)
                cb_sims.append(cos_sim)
                potential_duplicates.append(cand)

        if potential_duplicates:
            cb_features = self.extractor.extract_batch(query, potential_duplicates)
            cb_inputs = np.column_stack((cb_logits, cb_sims, cb_features))
            catboost_probs = self.catboost_model.predict_proba(cb_inputs)[:, 1]
            
            for proba, cand in zip(catboost_probs, potential_duplicates):
                if proba > self.catboost_threshold:
                    duplicates.append((cand, proba, "Catboost"))

        total_time = time.perf_counter() - start_time

        return {
            "query": query,
            "matches": duplicates,
            "time": total_time,
            "faiss_metrics": (min(cosine_sims), max(cosine_sims)),
            "grey_zone_size": len(potential_duplicates)
        }


class FeatureExtractor:
    def __init__(self):
        self.num_pattern = re.compile(r"\d+(?:[.,]\d+)?")
        self.word_pattern = re.compile(r'[^\w\s]')

    def difference(self, x1, x2):
        """
        Парсит числовые значения из строк и вычисляет
        минимальную абсолютную разницу между ними.

        Args:
            x1 (str): Значение атрибута первого товара.
            x2 (str): Значение атрибута второго товара.

        Return:
            float: Абсолютная математическая разность или np.nan, 
                   если данные отсутствуют/некорректны.
        """
        if not isinstance(x1, str) or not isinstance(x2, str):
            return np.nan
    
        x1_values = self.num_pattern.findall(str(x1))
        x2_values = self.num_pattern.findall(str(x2))
    
        if not x1_values or not x2_values:
            return np.nan
    
        try:
            x1_floats = [float(v.replace(",", ".")) for v in x1_values if v]
            x2_floats = [float(v.replace(",", ".")) for v in x2_values if v]
        except ValueError:
            return np.nan
    
        if not x1_floats or not x2_floats:
            return np.nan
    
        min_diff = min(abs(a - b) for a in x1_floats for b in x2_floats)
        return min_diff
        
    def intersection(self, x1, x2):
        """
        Вычисляет меру сходства Жаккара для строковых полей,
        предварительно очищая их от спецсимволов.

        Args:
            x1 (str): Текст первого товара.
            x2 (str): Текст второго товара.

        Return:
            float: Степень пересечения слов [0.0, 1.0] или np.nan.
        """
        if not isinstance(x1, str) or not isinstance(x2, str):
            return np.nan
    
        x1_clean = self.word_pattern.sub(' ', str(x1).lower())
        x2_clean = self.word_pattern.sub(' ', str(x2).lower())
        
        s1 = set(x1_clean.split())
        s2 = set(x2_clean.split())
        
        union_len = len(s1 | s2)
        if union_len == 0:
            return np.nan
    
        return len(s1 & s2) / union_len
        
    def levenshtein(self, x1, x2):
        """
        Вычисляет расстояние Левенштейна.

        Args:
            x1 (str): Текст первого товара.
            x2 (str): Текст второго товара.

        Return:
            int/float: Значение расстояния или np.nan.
        """
        if not isinstance(x1, str) or not isinstance(x2, str):
            return np.nan
            
        return Levenshtein.distance(str(x1), str(x2))

    def keys_intersection(self, attr1, attr2, normalize=True):
        """
        Вычисляет пересечение ключей атрибутов товаров.
        Помогает отличить схожие товары по полноте заполнения карточки.

        Args:
            attr1 (dict): Распарсенные атрибуты первого товара.
            attr2 (dict): Распарсенные атрибуты второго товара.
            normalize (bool): Если True, возвращает долю Jaccard, иначе - абсолютное число.

        Return:
            int/float: Степень совпадения атрибутов.
        """
        keys1 = attr1.keys()
        keys2 = attr2.keys()
    
        res = len(keys1 & keys2)
        if normalize:
            union_len = len(keys1 | keys2)
            if union_len == 0:
                return 0
                
            res = res / union_len
    
        return res

    def extract_pair(self, query_dict, candidate_dict, query_attrs, candidate_attrs):
        """
        Компонует финальный вектор из 31 эвристического признака.
        Порядок признаков жестко зафиксирован и соответствует тому, 
        как обучался CatBoost.

        Args:
            query_dict (dict): Словарь признаков запроса.
            candidate_dict (dict): Словарь признаков кандидата.
            query_attrs (dict): Распарсенный JSON атрибутов запроса.
            candidate_attrs (dict): Распарсенный JSON атрибутов кандидата.

        Return:
            list: Вектор вычисленных признаков.
        """
        features = [
            self.intersection(query_dict["text"], candidate_dict["text"]),
            self.intersection(query_dict["cat2"], candidate_dict["cat2"]),
            self.intersection(query_dict["cat3"], candidate_dict["cat3"]),
            self.intersection(query_dict["cat4"], candidate_dict["cat4"]),
            self.intersection(query_dict["color"], candidate_dict["color"]),
            self.intersection(query_dict["material"], candidate_dict["material"]),
            self.difference(query_dict["count"], candidate_dict["count"]),
            self.intersection(query_dict["gender"], candidate_dict["gender"]),
            self.intersection(query_dict["brand"], candidate_dict["brand"]),
            self.levenshtein(query_dict["brand"], candidate_dict["brand"]),
            self.intersection(query_dict["article_number"], candidate_dict["article_number"]),
            self.levenshtein(query_dict["article_number"], candidate_dict["article_number"]),
            self.intersection(query_dict["season"], candidate_dict["season"]),
            self.difference(query_dict["russian_size"], candidate_dict["russian_size"]),
            self.intersection(query_dict["description"], candidate_dict["description"]),
            self.intersection(query_dict["country"], candidate_dict["country"]),
            self.intersection(query_dict["equipment"], candidate_dict["equipment"]),
            self.difference(query_dict["weight"], candidate_dict["weight"]),
            self.difference(query_dict["warranty"], candidate_dict["warranty"]),
            self.intersection(query_dict["audience"], candidate_dict["audience"]),
            self.intersection(query_dict["product_size"], candidate_dict["product_size"]),
            self.intersection(query_dict["pack"], candidate_dict["pack"]),
            self.intersection(query_dict["composition"], candidate_dict["composition"]),
            self.difference(query_dict["dims_mm"], candidate_dict["dims_mm"]),
            self.difference(query_dict["width_cm"], candidate_dict["width_cm"]),
            self.difference(query_dict["height_cm"], candidate_dict["height_cm"]),
            self.difference(query_dict["length_cm"], candidate_dict["length_cm"]),
            self.difference(query_dict["volume"], candidate_dict["volume"]),
            self.intersection(query_dict["type"], candidate_dict["type"]),
            self.keys_intersection(query_attrs, candidate_attrs),
            self.keys_intersection(query_attrs, candidate_attrs, normalize=False)
        ]

        return features

    def parse_attributes(self, query):
        """
        Безопасно преобразует сырую строку атрибутов в JSON-объект.
        Обрабатывает пустые значения, NaN и некорректные типы.
        """
        attrs = query.get("attributes")
    
        if not attrs or attrs == "NaN": 
            return {}
            
        if isinstance(attrs, float) and math.isnan(attrs):
            return {}
            
        return json.loads(attrs)

    def extract_batch(self, query_dict, candidates_list):
        """
        Выполняет извлечение признаков для батча данных.

        Args:
            query_dict (dict): Товар-запрос.
            candidates_list (list[dict]): Список товаров-кандидатов.

        Return:
            list[list]: 2D-матрица (батч) извлеченных эвристик.
        """
        query_attrs = self.parse_attributes(query_dict)
        cand_attrs_list = [self.parse_attributes(cand) for cand in candidates_list]

        cand_iterator = zip(candidates_list, cand_attrs_list)
        res = [
            self.extract_pair(
                query_dict, 
                cand, 
                query_attrs, 
                cand_attrs
            ) for cand, cand_attrs in cand_iterator
        ]

        return res