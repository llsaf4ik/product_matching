import streamlit as st
import json
from pipeline import MatchingPipeline


st.set_page_config(page_title="E-commerce Matcher", page_icon="🛍️", layout="wide")

st.markdown("""
    <style>
        .block-container {
            padding-top: 1rem;
            padding-bottom: 0rem;
        }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    return MatchingPipeline(
        "model_weights/sbert_model.onnx", 
        "model_weights/reranker_model.onnx", 
        "model_weights/catboost_model.cbm", 
        "data/faiss_index.bin", 
        "data/products.db"
    )

pipeline = load_pipeline()

if 'current_query' not in st.session_state:
    st.session_state.current_query = None
if 'match_result' not in st.session_state:
    st.session_state.match_result = None

def truncate_text(text, max_len=150):
    """
    Обрезает строку и добавляет '...', если она слишком длинная
    """
    if not text:
        return "Нет данных"
    text_str = str(text)
    return text_str[:max_len] + "..." if len(text_str) > max_len else text_str

def render_product_card(product, match_prob=None, model_name=None):
    """
    Создает карточку товара
    """
    attrs = {}
    if product.get("attributes"):
        try:
            attrs = json.loads(product["attributes"])
        except:
            pass

    with st.container(border=True):
        st.markdown(f"### {truncate_text(product.get('text', 'Без названия'), 100)}")
        st.caption(f"**ID:** `{product.get('id', 'N/A')}` | **Категория:** `{product.get('cat2', 'N/A')}`")
        
        # Если это дубликат, выводим метрику уверенности
        if match_prob is not None:
            color = "green" if model_name == "Catboost" else "blue"
            st.markdown(f"**Уверенность матча:** :{color}[**{match_prob:.4f}**] (Модель: *{model_name}*)")
        
        col_desc, spacer, col_attrs = st.columns([10, 1, 10])
        
        with col_desc:
            st.markdown("**📝 Описание:**")
            st.info(truncate_text(product.get("description", ""), max_len=450))
            
        with col_attrs:
            st.markdown("**⚙️ Характеристики:**")
            if attrs:
                # Берем только первые 7 атрибутов, чтобы не перегружать карточку
                for i, (k, v) in enumerate(attrs.items()):
                    if i >= 7:
                        break
                    v = ", ".join(map(str, v))
                    st.write(f"- **{k}:** {truncate_text(v, 40)}")
                st.write("")
            else:
                st.write("*Нет атрибутов*")

def pluralize_matches(n):
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} совпадение"
    elif 2 <= n % 10 <= 4 and (n % 100 < 10 or n % 100 >= 20):
        return f"{n} совпадения"
    else:
        return f"{n} совпадений"

# Основной интерфейс
col_title, col_btn = st.columns([3, 1])

with col_title:
    st.title("🛍️ ML Матчинг Товаров")

with col_btn:
    st.write("") 
    st.write("")
    if st.button("🎲 Выбрать случайный товар", type="primary", use_container_width=True):
        with st.spinner("Загрузка из БД..."):
            st.session_state.current_query = pipeline.get_random_query()
            st.session_state.match_result = None

st.divider()

# Если товар-запрос выбран
if st.session_state.current_query is not None:
    query = st.session_state.current_query
    
    st.subheader("🎯 Товар-запрос")
    render_product_card(query)
    
    if st.button("🔍 Найти дубликаты", type="secondary"):
        with st.spinner("Инференс (Bi-encoder -> Cross-encoder -> CatBoost)..."):
            st.session_state.match_result = pipeline.predict(query)

# Если есть результаты матчинга
if st.session_state.match_result is not None:
    res = st.session_state.match_result

    faiss_sim1 = round(res["faiss_metrics"][0] * 100)
    faiss_sim2 = round(res["faiss_metrics"][1] * 100)
    
    st.divider() 
    st.subheader("📊 Показатели инференса")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("FAISS (Top-K)", 10)
    m2.metric("FAISS (Мера сходства)", f"{faiss_sim1}-{faiss_sim2}%")
    m3.metric("Серая зона", res["grey_zone_size"])
    m4.metric("Найдено дубликатов", len(res["matches"]))
    m5.metric("Время выполнения", f"{res['time']:.3f} сек")

    st.divider()
    st.subheader(f"✅ Результаты ({pluralize_matches(len(res['matches']))})")
    
    if len(res['matches']) == 0:
        st.success("Дубликатов не найдено! Товар уникален.")
    else:
        # Выводим найденные дубликаты
        for cand, prob, model_name in res['matches']:
            render_product_card(cand, match_prob=prob, model_name=model_name)
else:
    if st.session_state.current_query is not None:
        st.info("👆 Нажмите «Найти дубликаты», чтобы запустить поиск.")