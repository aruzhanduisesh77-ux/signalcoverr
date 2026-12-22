import time
import numpy as np
import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="SignalCover Heatmap", page_icon="📡", layout="wide")

MATS = ["concrete", "brick", "drywall", "metal"]
ATT = {"concrete": (12, 18), "brick": (8, 11), "drywall": (3, 4), "metal": (22, 32)}  # дБ: 2,4 / 5 ГГц
FREQ = {"2,4": 2437, "5": 5500}
TEAM = ["Дүйсеш Аружан", "Ардақұлы Бауыржан", "Аманбай Алуа", "Мерекебай Макпал"]

# Модели ИИ по порядку: если первая недоступна, пробуем следующую.
# Проверьте актуальные названия в Google AI Studio.
AI_MODELS = ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.0-flash"]
AI_RETRIES = 3          # сколько раз пробуем каждую модель
AI_PAUSE = 2            # пауза между попытками, секунды

T = {
    "ru": {
        "badge": "AI + RF Coverage Simulator",
        "tag": "Тепловая карта Wi-Fi сигнала внутри здания",
        "sub": "Загрузите план помещения: система найдёт стены, посчитает затухание сигнала и покажет, куда лучше поставить роутер.",
        "start": "Начать работу →",
        "f": [("1. Загрузите план", "Подойдёт картинка или схема помещения"),
              ("2. Материал стен", "Железобетон, кирпич, гипсокартон, металл"),
              ("3. Тепловая карта", "Мёртвые зоны и рекомендации по оборудованию")],
        "team": "Команда StroyTech AI",
        "roles": ["Руководитель проекта", "Разработчик прототипа", "ИИ-инженер", "Дизайнер и спикер"],
        "foot": "КазГАСА · Основы искусственного интеллекта · Группа РПЗС 25-4",
        "back": "← Главная",
        "plan": "План и карта сигнала",
        "bw_title": "Чёрно-белая карта стен",
        "bw_cap": "Чёрное — стены, белое — свободное пространство (задаётся ползунком «Чувствительность стен»).",
        "upload": "Загрузить план (PNG, JPG)",
        "demo": "Демо-план",
        "hint": "Загрузите план или нажмите «Демо-план».",
        "click_hint": "Режим «Роутер»: нажмите на план, чтобы поставить роутер. Режим «Кисть»: нажимайте на стены, чтобы задать им материал.",
        "set": "Настройки",
        "mode": "Режим клика",
        "modes": {"router": "Роутер (поставить)", "brush": "Кисть материала"},
        "mat": "Материал стен",
        "band": "Диапазон",
        "w": "Ширина плана, м",
        "th": "Чувствительность стен",
        "best": "⚡ Лучшая точка",
        "reset": "Сбросить роутеры",
        "res": "Результат",
        "cov": "покрытие хорошим сигналом (≥ −75 дБм)",
        "rc": "Роутеров",
        "eq": "Оборудование",
        "noeq": "Поставьте роутер на плане",
        "leg": ["отлично > −65 дБм", "хорошо", "слабо", "мёртвая зона < −75"],
        "ai": "🤖 ИИ-помощник",
        "key": "Gemini API key",
        "q": "Ваш вопрос",
        "qdef": "Куда лучше поставить роутер и какое оборудование нужно?",
        "ask": "Спросить ИИ",
        "nokey": "Ключ Gemini API не найден. Добавьте его в secrets.toml или введите в боковой панели.",
        "norouter": "Сначала поставьте роутер на плане.",
        "lang_ans": "по-русски",
        "e1": "точка доступа Wi-Fi 6 (PoE)",
        "e2": "Коммутатор PoE",
        "e3": "Кабель Cat6, м",
        "e4": "Покрытие ниже 90%: добавьте ещё одну точку или репитер",
        "e5": "Тяжёлые стены: ставьте точку в каждом помещении, а не через стену",
        "ai_wait": "ИИ думает…",
        "ai_busy": "ИИ сейчас перегружен (много запросов к Google). Ниже готовая рекомендация по результатам расчёта.",
        "ai_model": "Модель",
        "fb_cov": "Покрытие сейчас {cov:.0f}%, роутеров: {n}.",
        "fb_low": "Покрытие ниже 90%: добавьте ещё одну точку доступа или репитер в мёртвой зоне.",
        "fb_ok": "Покрытие хорошее: текущей расстановки достаточно.",
        "fb_pos": "Ставьте роутер в центре плана, подальше от толстых стен, на высоте 2–2,5 м.",
        "fb_heavy": "Стены тяжёлые ({mat}): лучше ставить точку в каждом помещении, а не через стену.",
        "fb_light": "Стены лёгкие ({mat}): сигнал проходит неплохо, хватит одной-двух точек.",
        "fb_band": "Диапазон 2,4 ГГц проходит сквозь стены лучше, 5 ГГц быстрее, но слабее за стенами.",
        "fb_cable": "Кабель: Cat6, точки доступа Wi-Fi 6 с питанием PoE и PoE-коммутатор.",
        "mats": {"concrete": "Железобетон", "brick": "Кирпич",
                 "drywall": "Гипсокартон", "metal": "Металл"},
    },
    "kk": {
        "badge": "AI + RF Coverage Simulator",
        "tag": "Ғимарат ішіндегі Wi-Fi сигналының жылу картасы",
        "sub": "Бөлме жоспарын жүктеңіз: жүйе қабырғаларды табады, сигналдың әлсіреуін есептейді және роутерді қайда қою керектігін көрсетеді.",
        "start": "Жұмысты бастау →",
        "f": [("1. Жоспарды жүктеу", "Бөлменің суреті немесе сызбасы жеткілікті"),
              ("2. Қабырға материалы", "Темірбетон, кірпіш, гипсокартон, металл"),
              ("3. Жылу картасы", "Өлі аймақтар және жабдық бойынша кеңес")],
        "team": "StroyTech AI командасы",
        "roles": ["Жоба жетекшісі", "Прототип әзірлеушісі", "ЖИ инженері", "Дизайнер және баяндамашы"],
        "foot": "ҚазБСҚА · Жасанды интеллект негіздері · РПЗС 25-4 тобы",
        "back": "← Басты бет",
        "plan": "Жоспар және сигнал картасы",
        "bw_title": "Ақ-қара қабырға картасы",
        "bw_cap": "Қара түс — қабырғалар, ақ түс — бос кеңістік («Қабырға сезімталдығы» жүгіртпесімен реттеледі).",
        "upload": "Жоспарды жүктеу (PNG, JPG)",
        "demo": "Демо-жоспар",
        "hint": "Жоспар жүктеңіз немесе «Демо-жоспар» түймесін басыңыз.",
        "click_hint": "«Роутер» режимі: роутер қою үшін жоспарды басыңыз. «Қылқалам» режимі: қабырғаны басып, материалын беріңіз.",
        "set": "Баптаулар",
        "mode": "Басу режимі",
        "modes": {"router": "Роутер (қою)", "brush": "Материал қылқаламы"},
        "mat": "Қабырға материалы",
        "band": "Диапазон",
        "w": "Жоспар ені, м",
        "th": "Қабырға сезімталдығы",
        "best": "⚡ Үздік нүкте",
        "reset": "Роутерлерді тазалау",
        "res": "Нәтиже",
        "cov": "жақсы сигналмен қамту (≥ −75 дБм)",
        "rc": "Роутерлер",
        "eq": "Жабдықтар",
        "noeq": "Жоспарға роутер қойыңыз",
        "leg": ["тамаша > −65 дБм", "жақсы", "әлсіз", "өлі аймақ < −75"],
        "ai": "🤖 ЖИ-көмекші",
        "key": "Gemini API key",
        "q": "Сұрағыңыз",
        "qdef": "Роутерді қайда қою керек және қандай жабдық қажет?",
        "ask": "ЖИ-ден сұрау",
        "nokey": "Gemini API кілті табылмады. Оны secrets.toml файлына қосыңыз немесе бүйір тақтада енгізіңіз.",
        "norouter": "Алдымен жоспарға роутер қойыңыз.",
        "lang_ans": "қазақ тілінде",
        "e1": "Wi-Fi 6 қолжетімділік нүктесі (PoE)",
        "e2": "PoE коммутаторы",
        "e3": "Cat6 кабель, м",
        "e4": "Қамту 90%-дан төмен: тағы бір нүкте немесе репитер қосыңыз",
        "e5": "Ауыр қабырғалар: нүктені қабырға арқылы емес, әр бөлмеге қойыңыз",
        "ai_wait": "ЖИ ойланып жатыр…",
        "ai_busy": "ЖИ қазір бос емес (Google серверіне сұраныс көп). Төменде есеп нәтижесі бойынша дайын кеңес.",
        "ai_model": "Модель",
        "fb_cov": "Қазір қамту {cov:.0f}%, роутерлер саны: {n}.",
        "fb_low": "Қамту 90%-дан төмен: өлі аймаққа тағы бір қолжетімділік нүктесін немесе репитер қосыңыз.",
        "fb_ok": "Қамту жақсы: қазіргі орналасу жеткілікті.",
        "fb_pos": "Роутерді жоспардың ортасына, қалың қабырғалардан аулақ, 2–2,5 м биіктікке қойыңыз.",
        "fb_heavy": "Қабырғалар ауыр ({mat}): нүктені қабырға арқылы емес, әр бөлмеге қойған дұрыс.",
        "fb_light": "Қабырғалар жеңіл ({mat}): сигнал жақсы өтеді, бір-екі нүкте жеткілікті.",
        "fb_band": "2,4 ГГц қабырғадан жақсы өтеді, 5 ГГц жылдамырақ, бірақ қабырғаның арғы жағында әлсіз.",
        "fb_cable": "Кабель: Cat6, PoE қуаты бар Wi-Fi 6 нүктелері және PoE коммутаторы.",
        "mats": {"concrete": "Темірбетон", "brick": "Кірпіш",
                 "drywall": "Гипсокартон", "metal": "Металл"},
    },
}

# ---------- ЗАМАНАУИ ДИЗАЙН ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

#MainMenu, footer {visibility: hidden;}
.stApp {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  background: radial-gradient(circle at top left, #eef4ff 0%, #f5f7fb 45%, #f8fafc 100%);
}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3,
.stApp span, .stApp li, [data-testid="stMetricValue"],
[data-testid="stCaptionContainer"] {color: #0f172a;}

[data-testid="stSidebar"] {
  background: rgba(255, 255, 255, 0.94);
  border-right: 1px solid #e2e8f0;
  box-shadow: 4px 0 24px rgba(15, 23, 42, 0.03);
}
.block-container {padding-top: 2.8rem; padding-bottom: 3rem; max-width: 1180px;}

[data-testid="stVerticalBlockBorderWrapper"] {
  background: #ffffff;
  border: 1px solid #e2e8f0 !important;
  border-radius: 18px !important;
  box-shadow: 0 10px 30px -12px rgba(15, 23, 42, 0.08);
  padding: 6px 8px;
}

.stButton > button {
  border-radius: 12px;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #0f172a;
  font-weight: 600;
  padding: 0.55rem 1rem;
  width: 100%;
  transition: all 0.18s ease;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}
.stButton > button:hover {
  transform: translateY(-1px);
  border-color: #93c5fd;
  background: #f8fafc;
  box-shadow: 0 6px 14px rgba(37, 99, 235, 0.10);
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
  color: #ffffff;
  border: none;
  box-shadow: 0 8px 20px -6px rgba(37, 99, 235, 0.55);
}
.stButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%);
  box-shadow: 0 10px 24px -6px rgba(29, 78, 216, 0.65);
}
.stButton > button[kind="primary"] p {color: #ffffff;}

[data-testid="stFileUploader"] section {
  background: #f8fafc;
  border: 1.5px dashed #cbd5e1;
  border-radius: 14px;
  transition: border-color 0.2s ease, background 0.2s ease;
}
[data-testid="stFileUploader"] section:hover {
  border-color: #2563eb;
  background: #eff6ff;
}

.hero {
  background: linear-gradient(135deg, #ffffff 0%, #f8faff 100%);
  border: 1px solid #e2e8f0;
  border-radius: 24px;
  padding: 46px 28px;
  text-align: center;
  box-shadow: 0 20px 45px -20px rgba(15, 23, 42, 0.12);
  position: relative;
  overflow: hidden;
}
.hero::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 4px;
  background: linear-gradient(90deg, #2563eb, #0ea5e9, #10b981);
}
.badge {
  display: inline-block;
  background: #eff6ff;
  color: #1d4ed8 !important;
  border: 1px solid #bfdbfe;
  padding: 5px 14px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  margin-bottom: 14px;
}
.hero h1 {margin: 0 0 10px; font-size: 2.55rem; font-weight: 800; letter-spacing: -0.02em;}
.hero h1 span {
  background: linear-gradient(135deg, #2563eb, #0284c7);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero .tag {font-size: 1.18rem; font-weight: 600; color: #1e293b; margin-bottom: 8px;}
.hero .sub {max-width: 640px; margin: 0 auto; color: #64748b; line-height: 1.6; font-size: 0.98rem;}

.card {
  background: #ffffff;
  border: 1px solid #e2e8f0;
  border-radius: 18px;
  padding: 20px;
  height: 100%;
  box-shadow: 0 8px 24px -12px rgba(15, 23, 42, 0.08);
  transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.card:hover {
  transform: translateY(-3px);
  border-color: #bfdbfe;
  box-shadow: 0 16px 32px -14px rgba(37, 99, 235, 0.16);
}
.card h3 {margin: 0 0 6px; font-size: 1.03rem; font-weight: 700; color: #0f172a;}
.card p {margin: 0; color: #64748b; font-size: 0.9rem; line-height: 1.5;}

.sec {
  font-size: 1.35rem;
  font-weight: 800;
  margin: 34px 0 14px;
  color: #0f172a;
  letter-spacing: -0.01em;
}
.avatar {
  width: 46px; height: 46px;
  border-radius: 14px;
  background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
  color: #ffffff !important;
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; font-size: 1.1rem;
  margin-bottom: 12px;
  box-shadow: 0 8px 16px -6px rgba(37, 99, 235, 0.45);
}

.leg {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  margin-top: 12px;
  padding: 10px 14px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
}
.leg span {font-size: 0.85rem; color: #475569; font-weight: 500; display: inline-flex; align-items: center;}
.leg i {display: inline-block; width: 12px; height: 12px; border-radius: 4px; margin-right: 6px;}

.big {
  font-size: 2.5rem;
  font-weight: 800;
  line-height: 1.1;
  color: #2563eb !important;
  margin-bottom: 4px;
}
.muted {color: #64748b; font-size: 0.9rem; line-height: 1.45;}
.foot {
  text-align: center;
  color: #64748b;
  margin: 40px 0 12px;
  padding-top: 18px;
  border-top: 1px solid #e2e8f0;
  font-size: 0.88rem;
}
</style>
""", unsafe_allow_html=True)

S = st.session_state
for k, v in [("page", "home"), ("routers", []), ("demo", False), ("iid", None),
             ("last_click", None), ("last_mat", "concrete")]:
    if k not in S:
        S[k] = v

label = st.sidebar.radio("Тіл / Язык", ["Русский", "Қазақша"])
t = T["ru"] if label == "Русский" else T["kk"]

# ключ API: сначала из secrets.toml, иначе поле в боковой панели
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    api_key = ""
if not api_key:
    api_key = st.sidebar.text_input(t["key"], type="password")


# ---------- ИИ-ПОМОЩНИК (с запасными вариантами) ----------
def ask_gemini(prompt):
    """Спрашивает Gemini. При перегрузке (503/429) повторяет попытку,
    затем пробует следующую модель из AI_MODELS.
    Возвращает (текст, название модели). Если всё не удалось, бросает ошибку."""
    from google import genai
    client = genai.Client(api_key=api_key)
    last_err = None
    for model in AI_MODELS:
        for attempt in range(AI_RETRIES):
            try:
                r = client.models.generate_content(model=model, contents=prompt)
                if r.text:
                    return r.text, model
                last_err = RuntimeError("empty response")
            except Exception as e:
                last_err = e
                msg = str(e)
                busy = any(c in msg for c in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                if busy and attempt < AI_RETRIES - 1:
                    time.sleep(AI_PAUSE * (attempt + 1))   # ждём и пробуем снова
                    continue
                break                                       # другая ошибка: следующая модель
    raise last_err


def local_advice(cov, n, mat_key):
    """Готовая рекомендация без ИИ, на основе расчёта. Работает всегда."""
    out = [t["fb_cov"].format(cov=cov, n=n),
           t["fb_ok"] if cov >= 90 else t["fb_low"],
           t["fb_pos"]]
    mat_name = t["mats"][mat_key]
    if mat_key in ("concrete", "metal"):
        out.append(t["fb_heavy"].format(mat=mat_name))
    else:
        out.append(t["fb_light"].format(mat=mat_name))
    out += [t["fb_band"], t["fb_cable"]]
    return out


# ---------- РАСЧЁТ СИГНАЛА ----------
def signal_map(att, rx, ry, cell, freq, steps=160):
    """Уровень сигнала (дБм) в каждой клетке: расстояние + стены на пути луча."""
    H, W = att.shape
    ys, xs = np.mgrid[0:H, 0:W]
    loss = np.zeros((H, W))
    prev = np.zeros((H, W), bool)
    for i in range(1, steps + 1):
        k = i / steps
        px = np.clip(np.round(rx + (xs - rx) * k).astype(int), 0, W - 1)
        py = np.clip(np.round(ry + (ys - ry) * k).astype(int), 0, H - 1)
        a = att[py, px]
        cur = a > 0
        loss += np.where(cur & ~prev, a, 0.0)   # считаем каждую новую стену
        prev = cur
    dist = np.maximum(1.0, np.hypot(xs - rx, ys - ry) * cell)
    pl1 = 20 * np.log10(freq) - 27.55
    return 20 - (pl1 + 30 * np.log10(dist)) - loss


def best_signal(att, routers, cell, freq, steps=160):
    out = np.full(att.shape, -200.0)
    for (x, y) in routers:
        out = np.maximum(out, signal_map(att, x, y, cell, freq, steps))
    return out


def coverage_of(sig, walls):
    free = ~walls
    if not free.any():
        return 0.0
    return float((sig[free] >= -75).mean())


def find_best():
    att, walls, cell, freq = S.ctx
    H, W = walls.shape
    base = best_signal(att, S.routers, cell, freq, 60) if S.routers else np.full(walls.shape, -200.0)
    best, bpos = -1.0, None
    for y in range(6, H, 14):
        for x in range(6, W, 14):
            if walls[y, x]:
                continue
            s = np.maximum(base, signal_map(att, x, y, cell, freq, 60))
            c = coverage_of(s, walls)
            if c > best:
                best, bpos = c, (x, y)
    if bpos:
        S.routers = S.routers + [bpos]


def reset_routers():
    S.routers = []


def demo_image():
    img = np.full((560, 800, 3), 255, np.uint8)
    k = (20, 20, 20)
    cv2.rectangle(img, (30, 30), (770, 530), k, 8)
    for a, b in [((300, 30), (300, 330)), ((30, 330), (300, 330)), ((560, 30), (560, 530)),
                 ((300, 200), (770, 200)), ((300, 380), (560, 380))]:
        cv2.line(img, a, b, k, 6)
    for x0, y0, x1, y1 in [(290, 250, 314, 300), (430, 190, 480, 212),
                           (550, 300, 572, 350), (120, 320, 180, 342)]:
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), -1)
    return img


def render_bw(img, walls):
    """Отдельный чёрно-белый экран: стены — чёрные, остальное — белое."""
    w = 800
    h = int(img.shape[0] * w / img.shape[1])
    w_big = cv2.resize(walls.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    w_big = cv2.dilate(w_big, np.ones((3, 3), np.uint8), iterations=1)
    bw = np.full((h, w), 255, dtype=np.uint8)
    bw[w_big.astype(bool)] = 0
    return bw


def render(img, walls, sig, routers):
    """Рисует план, поверх него цветную карту сигнала и номера роутеров."""
    w = 800
    h = int(img.shape[0] * w / img.shape[1])
    base = cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB)
    out = base.copy()
    if sig is not None:
        grid = np.zeros(sig.shape + (3,), np.uint8)
        grid[sig > -65] = (22, 163, 74)
        grid[(sig <= -65) & (sig > -70)] = (234, 179, 8)
        grid[(sig <= -70) & (sig > -75)] = (249, 115, 22)
        grid[sig <= -75] = (220, 38, 38)
        big = cv2.resize(grid, (w, h), interpolation=cv2.INTER_NEAREST)
        free = cv2.resize((~walls).astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        out[free] = (0.5 * base[free] + 0.5 * big[free]).astype(np.uint8)
    H, W = walls.shape
    for i, (x, y) in enumerate(routers):
        cx, cy = int((x + .5) / W * w), int((y + .5) / H * h)
        cv2.circle(out, (cx, cy), 13, (255, 255, 255), -1)
        cv2.circle(out, (cx, cy), 11, (29, 78, 216), -1)
        cv2.putText(out, str(i + 1), (cx - 5, cy + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 2)
    return out


# ---------- ГЛАВНАЯ ----------
def home():
    st.markdown(
        f"""<div class="hero">
        <div class="badge">{t['badge']}</div>
        <h1>📡 SignalCover <span>Heatmap</span></h1>
        <div class="tag">{t['tag']}</div>
        <div class="sub">{t['sub']}</div></div>""", unsafe_allow_html=True)
    st.write("")
    for col, (a, b) in zip(st.columns(3), t["f"]):
        col.markdown(f'<div class="card"><h3>{a}</h3><p>{b}</p></div>', unsafe_allow_html=True)
    st.write("")
    _, mid, _ = st.columns([2, 1.2, 2])
    if mid.button(t["start"], type="primary"):
        S.page = "app"
        st.rerun()
    st.markdown(f'<div class="sec">{t["team"]}</div>', unsafe_allow_html=True)
    for col, n, r in zip(st.columns(4), TEAM, t["roles"]):
        col.markdown(f'<div class="card"><div class="avatar">{n[0]}</div><h3>{n}</h3><p>{r}</p></div>',
                     unsafe_allow_html=True)
    st.markdown(f'<div class="foot">{t["foot"]}</div>', unsafe_allow_html=True)


# ---------- ПРИЛОЖЕНИЕ ----------
def tool():
    c_back, _ = st.columns([1, 5])
    if c_back.button(t["back"]):
        S.page = "home"
        st.rerun()
    st.title("📡 SignalCover Heatmap")

    left, right = st.columns([2.2, 1])

    # --- правая колонка: настройки ---
    with right:
        with st.container(border=True):
            st.subheader(t["set"])
            mode = st.selectbox(t["mode"], ["router", "brush"],
                                format_func=lambda m: t["modes"][m])
            key = st.selectbox(t["mat"], MATS, format_func=lambda k: t["mats"][k])
            band = st.selectbox(t["band"], ["2,4", "5"],
                                format_func=lambda b: f"Wi-Fi {b} ГГц")
            width_m = st.number_input(t["w"], 3.0, 200.0, 20.0)
            threshold = st.slider(t["th"], 50, 230, 170)
            b1, b2 = st.columns(2)
            b1.button(t["best"], on_click=find_best, type="primary")
            b2.button(t["reset"], on_click=reset_routers)

    # --- левая колонка: загрузка и план ---
    with left:
        with st.container(border=True):
            st.subheader(t["plan"])
            cu, cd = st.columns([3, 1])
            uploaded = cu.file_uploader(t["upload"], type=["png", "jpg", "jpeg"],
                                        label_visibility="collapsed")
            if cd.button(t["demo"]):
                S.demo = True
            if uploaded is not None:
                img = cv2.imdecode(np.frombuffer(uploaded.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                iid = f"{uploaded.name}-{uploaded.size}"
            elif S.demo:
                img, iid = demo_image(), "demo"
            else:
                st.info(t["hint"])
                return

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            W = 160
            H = max(20, int(W * gray.shape[0] / gray.shape[1]))
            small = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
            walls = small < threshold

            if S.iid != iid:                       # новый план: сбросить всё
                S.iid = iid
                S.routers = []
                S.mat = np.zeros((H, W), int)
                S.last_click = None
            if key != S.last_mat:                  # сменили материал в режиме «Роутер»
                if mode == "router":
                    S.mat[:] = MATS.index(key)
                S.last_mat = key

            lut = np.array([ATT[m][0 if band == "2,4" else 1] for m in MATS], float)
            att = lut[S.mat] * walls
            cell = width_m / W
            freq = FREQ[band]
            S.ctx = (att, walls, cell, freq)

            sig = best_signal(att, S.routers, cell, freq) if S.routers else None
            shown = render(img, walls, sig, S.routers)
            click = streamlit_image_coordinates(shown, key="plan_img")

            st.markdown(
                '<div class="leg">'
                f'<span><i style="background:#16a34a"></i>{t["leg"][0]}</span>'
                f'<span><i style="background:#eab308"></i>{t["leg"][1]}</span>'
                f'<span><i style="background:#f97316"></i>{t["leg"][2]}</span>'
                f'<span><i style="background:#dc2626"></i>{t["leg"][3]}</span></div>',
                unsafe_allow_html=True)
            st.caption(t["click_hint"])

        with st.container(border=True):
            st.subheader(t["bw_title"])
            st.image(render_bw(img, walls), use_container_width=True)
            st.caption(t["bw_cap"])

    # --- обработка клика ---
    if click and click != S.last_click:
        S.last_click = click
        gx = min(W - 1, int(click["x"] / click["width"] * W))
        gy = min(H - 1, int(click["y"] / click["height"] * H))
        if mode == "router":
            if not walls[gy, gx]:
                S.routers = S.routers + [(gx, gy)]
        else:
            y0, y1, x0, x1 = max(0, gy - 3), gy + 4, max(0, gx - 3), gx + 4
            S.mat[y0:y1, x0:x1] = MATS.index(key)
        st.rerun()

    # --- правая колонка: результат ---
    cov = coverage_of(sig, walls) * 100 if sig is not None else None
    with right:
        with st.container(border=True):
            st.subheader(t["res"])
            st.markdown(f'<div class="big">{"—" if cov is None else f"{cov:.0f}%"}</div>'
                        f'<div class="muted">{t["cov"]}</div>'
                        f'<div class="muted">{t["rc"]}: {len(S.routers)}</div>',
                        unsafe_allow_html=True)
            st.markdown(f"**{t['eq']}**")
            if cov is None:
                st.caption(t["noeq"])
            else:
                n = len(S.routers)
                counts = np.bincount(S.mat[walls], minlength=4) if walls.any() else np.zeros(4)
                main = MATS[int(np.argmax(counts))]
                items = [f"{n} × {t['e1']}", f"{t['e2']}: {max(4, n + 2)}",
                         f"{t['e3']}: ≈ {int(n * width_m * 0.8)}"]
                if cov < 90:
                    items.append(t["e4"])
                if main in ("concrete", "metal"):
                    items.append(t["e5"])
                for it in items:
                    st.markdown(f"- {it}")

    # --- ИИ-помощник (Gemini) ---
    with st.container(border=True):
        st.subheader(t["ai"])
        question = st.text_input(t["q"], t["qdef"])
        if st.button(t["ask"]):
            if not api_key:
                st.warning(t["nokey"])
            else:
                # данные плана добавляются, только если роутер уже стоит
                if cov is None:
                    context = "Пользователь ещё не поставил роутер на плане."
                else:
                    context = (
                        f"План: ширина {width_m} м, диапазон {band} ГГц, "
                        f"основной материал стен: {t['mats'][key]}, роутеров: {len(S.routers)}, "
                        f"покрытие сигнала ≥ −75 дБм: {cov:.0f}%."
                    )
                prompt = (
                    "Ты универсальный ИИ-помощник сайта SignalCover Heatmap "
                    "(тепловая карта Wi-Fi сигнала в здании). "
                    "Отвечай на ЛЮБОЙ вопрос пользователя, даже если он не связан с Wi-Fi. "
                    "Если вопрос про Wi-Fi, роутеры или оборудование, опирайся на данные плана. "
                    f"Данные плана: {context} "
                    f"Вопрос: {question}. "
                    f"Ответь понятно и по делу, до 200 слов, {t['lang_ans']}."
                )
                try:
                    with st.spinner(t["ai_wait"]):
                        text, used = ask_gemini(prompt)
                    st.write(text)
                    st.caption(f"{t['ai_model']}: {used}")
                except Exception:
                    st.warning(t["ai_busy"])
                    if cov is not None:            # готовая рекомендация по расчёту
                        for line in local_advice(cov, len(S.routers), key):
                            st.markdown(f"- {line}")


if S.page == "home":
    home()
else:
    tool()
