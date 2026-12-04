# -*- coding: utf-8 -*-

import os
import re
import sys
from pathlib import Path

import gensim
import gensim.corpora as corpora
from gensim.corpora import Dictionary
from gensim.models.ldamodel import LdaModel
import pyLDAvis
import pyLDAvis.gensim_models
from pymystem3 import Mystem

# ---------- Настройки ----------
REPO_DIR = Path("universitates")          # папка с ep-*.md
STOP_URL = "https://raw.githubusercontent.com/nevmenandr/DigitalHumanitiesMinorFeatures/master/stop_ru.txt"
STOP_FILE = Path("stop_ru.txt")
NUM_TOPICS = 10
OUT_HTML = REPO_DIR / "lda.html"          # с обёрткой (для просмотра)
OUT_VIS = REPO_DIR / "lda-vis.html"       # чистый pyLDAvis (для iframe)

# ---------- Стоп-слова ----------
if not STOP_FILE.exists():
    print(f"Скачиваю стоп-слова: {STOP_URL}")
    import urllib.request
    urllib.request.urlretrieve(STOP_URL, STOP_FILE)

stopdict = set()
with open(STOP_FILE, encoding="utf-8") as f:
    for w in f:
        stopdict.add(w.strip())
stopdict.update({
    'какой-то', 'все-таки', 'поэтому', 'похоже', 'как-то',
    'безусловно', 'ничто', 'кто-то', 'поскольку', 'нету',
    'собственно', 'что-то', 'вообще', 'по-моему', 'что-нибудь',
    'где-то', 'либо', 'какой-нибудь',
})

# ---------- Чтение транскриптов ----------
if not REPO_DIR.exists():
    sys.exit(f"❌ Не найдена папка {REPO_DIR}/. Склонируйте репозиторий рядом со скриптом.")

m = Mystem()
texts = []
skipped = []

for fl in sorted(REPO_DIR.glob("ep-*.md")):
    with open(fl, encoding="utf-8") as f:
        t = f.read()

    if "Транскрипт" not in t:
        skipped.append(fl.name)
        continue

    t = t.split("Транскрипт", 1)[1]

    for paragraph in t.split("\n"):
        if not re.search("[а-я]+", paragraph):
            continue
        # Пропускаем строки вида "[Имя Фамилия, 0:12:34]"
        if re.search(r"^\[.+?\] — [а-яА-Я]+ [а-яА-Я]+\s?$", paragraph):
            continue
        paragraph = re.sub(r"\[[а-яА-Я]+ [а-яА-Я]+, 0:[0-9]{2}:[0-9]{2}\]", "", paragraph)

        lemmas = m.lemmatize(paragraph)
        p = []
        for l in lemmas:
            if not re.search("[а-я]+", l):
                continue
            if l in stopdict or len(l) == 1:
                continue
            if l == "курсы":
                l = "курс"
            if l == "орех":
                l = "орехов"
            p.append(l)
        if p:
            texts.append(p)

print(f"Прочитано файлов: {len(list(REPO_DIR.glob('ep-*.md')))}")
print(f"Пропущено (нет «Транскрипт»): {skipped or '—'}")
print(f"Абзацев в корпусе: {len(texts)}")

if not texts:
    sys.exit("❌ Корпус пуст — проверьте, что в ep-*.md есть транскрипты.")

# ---------- LDA ----------
id2word = Dictionary(texts)
corpus = [id2word.doc2bow(text) for text in texts]

lda_model = LdaModel(
    corpus=corpus,
    id2word=id2word,
    num_topics=NUM_TOPICS,
    random_state=0,
    chunksize=100,
    alpha="auto",
    per_word_topics=True,
)

# ---------- Сохранение ----------
vis = pyLDAvis.gensim_models.prepare(lda_model, corpus, id2word)
pyLDAvis.save_html(vis, str(OUT_VIS))   # без local=True   # чистый вывод для iframe

# Обёртка для просмотра (как в старом скрипте)
with open(OUT_VIS, encoding="utf-8") as f:
    html = f.read()

head1 = '''<!DOCTYPE html>
<html lang="ru">
  <head>
    <meta charset='utf-8'>
    <meta http-equiv="X-UA-Compatible" content="IE=edge">
    <meta name="viewport" content="width=640">
    <link rel="icon" type="image/x-icon" href="./favicon.ico">
    <link '''
head2 = '''.css">
<title>Лига Айвы | Подкаст об университете</title>
  </head>
  <body>
    <h1>Тематика подкаста «Лига Айвы»</h1>
    <p><a href="./">На главную</a></p>
'''
foot = '''
  </body>
</html>'''

html = html.replace("<link ", head1)
html = html.replace(".css\">", head2)
html += foot

with open(OUT_VIS, "r", encoding="utf-8") as f:
    html = f.read()

replacements = {
    "https://cdn.jsdelivr.net/gh/bmabey/pyLDAvis@3.4.0/pyLDAvis/js/ldavis.v1.0.0.css":
        "/assets/css/ldavis.v1.0.0.css",
    "https://cdn.jsdelivr.net/gh/bmabey/pyLDAvis@3.4.0/pyLDAvis/js/ldavis.v1.0.0.js":
        "/assets/js/ldavis.v1.0.0.js",
    "https://d3js.org/d3.v5.js": "/assets/js/d3.min.js",
    "https://d3js.org/d3.v5.min.js": "/assets/js/d3.min.js",
    "https://cdn.jsdelivr.net/npm/d3@5/dist/d3.min.js": "/assets/js/d3.min.js",
    "https://cdn.jsdelivr.net/npm/d3@5.16.0/dist/d3.min.js": "/assets/js/d3.min.js",
}

for old, new in replacements.items():
    html = html.replace(old, new)
with open(OUT_VIS, "w", encoding="utf-8") as f:
    f.write(html)

print(f"✅ Готово: {OUT_HTML} и {OUT_VIS}")
