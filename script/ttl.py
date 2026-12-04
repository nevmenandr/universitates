import re
from pathlib import Path

for n in range(1, 26):
    path = Path(f"ep-{n:02d}.md")
    if not path.exists():
        print(f"⚠️  {path} не найден, пропускаю")
        continue

    text = path.read_text(encoding="utf-8")

    # Разделяем front matter и тело
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    if not m:
        print(f"⚠️  {path}: не найден front matter, пропускаю")
        continue
    front, body = m.group(1), m.group(2)

    if re.search(r"^title:", front, re.MULTILINE):
        print(f"✓ {path}: title уже есть, пропускаю")
        continue

    # Ищем первый заголовок в теле
    h1 = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
    if not h1:
        print(f"⚠️  {path}: нет заголовка # в теле, нужен ручной title")
        continue

    raw_title = h1.group(1).strip()

    # Формируем title: "Выпуск NN: <заголовок>"
    title = f'Выпуск {n:02d}: {raw_title}'

    # Вставляем title после layout
    new_front = re.sub(
        r"^(layout:\s*\S+)$",
        r'\1\ntitle: "' + title.replace('"', '\\"') + '"',
        front,
        count=1,
        flags=re.MULTILINE,
    )
    if new_front == front:
        # Если layout не найден — вставляем title в начало front matter
        new_front = f'title: "{title}"\n' + front

    path.write_text(f"---\n{new_front}\n---\n{body}", encoding="utf-8")
    print(f"✅ {path}: добавлен title = {title}")
