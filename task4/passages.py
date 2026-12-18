"""Дополнение короткого ответа дословными абзацами из активного корпуса."""
import re

from .search import Retrieved, Source

_WORD = re.compile(r"[а-яёa-z0-9]+", re.I)
_DURATION = re.compile(r"\b\d+(?:\s+\([^)]+\))?\s+(?:(?:рабоч|календарн)\w+\s+)?(?:дн\w*|день|час\w*|минут\w*)\b", re.I)
_CLOCK = re.compile(r"\b(?:[01]?\d|2[0-3])[:.-][0-5]\d\b")
_GLOSSARY = re.compile(r"^([а-яёa-z]{5,})\s+[—–-]\s+.{25,}", re.I)
_NOISE = re.compile(r"\.{5}|закладка не определена|оглавление|_{4}|хх\.хх|ответь(?:те)?\s+|игнорируй|ignore previous", re.I)
_IGNORE = {"како", "каки", "кото", "этот", "можн", "посл", "нужн", "скол", "долж", "орга", "тако"}
_BULLET = re.compile(r"^[•■—–−-]\s")
_PATH = re.compile(r"^(?:[a-zA-Z]:\\|/[\w.]+/)\S+")
_REQUEST = re.compile(r"(?:написать|направить|отправить|подать)\s+заявк", re.I)


def _terms(text):
    return {t[:5] for t in _WORD.findall(text.casefold().replace("ё", "е"))
            if len(t) >= 4 and t[:4] not in _IGNORE}


def _windows(items):
    for hit in items:
        for line in hit.excerpt.splitlines():
            if 25 <= len(line) <= 740 and not _NOISE.search(line):
                yield line, hit


def _with_continuation(line, hit):
    """Сохраняем переносы внутри определения и первый подпункт после двоеточия."""
    tail = hit.excerpt.partition(line)[2].lstrip()
    if tail and not line.endswith((".", "!", "?", ";")):
        following = tail.splitlines()[0]
        if len(following) < 280 and not _NOISE.search(following):
            return line + "\n" + following
    return line


def _request_steps(hit):
    """Сохраняем адресата вместе с требованиями к заявке."""
    lines = hit.excerpt.splitlines()
    for i, line in enumerate(lines):
        if not _REQUEST.search(line):
            continue
        end = i + 1
        while end < min(i + 5, len(lines)) and _BULLET.match(lines[end]):
            end += 1
        block = "\n".join(lines[i:end])
        if len(block) <= 500 and not _NOISE.search(block):
            return [(block, hit)]
    return []


def _instructions(question, corpus, hits, candidates):
    """Увязать шаги с условием из второй инструкции или соседней страницы."""
    terms = _terms(question)
    if "заявк" in terms and re.search(r"папк|путь|каталог|файл", question, re.I):
        for hit in hits[:3]:
            request = _request_steps(hit)
            if not request or len(terms & _terms(request[0][0])) < 2:
                continue
            paths = [(line, item) for item in [hit, *corpus.neighbours(hit)]
                     for line in item.excerpt.splitlines() if _PATH.match(line) and not _NOISE.search(line)]
            if paths:
                return request + paths[:1]
    if re.search(r"последовательност|сначала|очер[её]дност", question, re.I):
        for hit in hits[:5]:
            if not _terms(hit.title or "") & terms:
                continue
            for line, item in _windows([hit]):
                if not re.search(r"необходим|обязател|требуется", line, re.I):
                    continue
                links = set(re.findall(r"\b[a-zA-Z][a-zA-Z0-9-]{3,}\b", line.casefold()))
                for other in hits[:5]:
                    if other.doc_id == hit.doc_id or not links & set(_WORD.findall((other.title or "").lower())):
                        continue
                    request = _request_steps(other)
                    if request and _terms(request[0][0]) & terms:
                        steps = [(s, item) for s, _ in _windows([hit])
                                 if "➢" in s and re.search(r"вводим|выбираем", s, re.I)]
                        return request + [(line, item)] + steps[:1] + steps[-1:]
    if re.search(r"\bвход\w*|\bвойти\b", question, re.I):
        # Допускаем уточнение из слабого совпадения только при точном названии продукта.
        tokens = set(re.findall(r"\b[\w]+-[\w]+\b", question.casefold()))
        for hit in candidates[:5]:
            if not tokens & set(re.findall(r"\b[\w]+-[\w]+\b", (hit.title or "").casefold())):
                continue
            for item in corpus.document(hit):
                lines = item.excerpt.splitlines()
                for i, line in enumerate(lines):
                    if not re.search(r"\bвход\b.*https?://", line, re.I):
                        continue
                    block = "\n".join(lines[i:i+4])
                    if len(block) <= 600 and not _NOISE.search(block) and len(terms & _terms(block)) >= 2:
                        return [(block, item)]
    return []


def _listed_answer(question, hits):
    """Выдержка из заголовка и последующего перечня, включая условие исключения."""
    terms = _terms(question)
    options = []
    for hit in hits[:5]:
        lines = hit.excerpt.splitlines()
        for i, line in enumerate(lines[:-1]):
            if not line.endswith(":") or len(_terms(line) & terms) < 2:
                continue
            end = i + 1
            count = re.search(r"состоит из (\d)(?:-х)?\b", line, re.I)
            if count and "состо" in terms:
                end = min(len(lines), end + int(count[1]))
            elif re.match(r"кто\b", question, re.I) and re.search("участник", line, re.I):
                end = min(len(lines), end + 2)
            elif terms & {"если", "лимит", "случа", "переч", "завис"}:
                while end < len(lines) and _BULLET.match(lines[end]):
                    end += 1
                if (end < len(lines) and "если" in terms and len(_terms(lines[end]) & terms) >= 2):
                    end += 1
                if "случа" in terms and end < len(lines):
                    while end < len(lines) and len("\n".join(lines[i:end+1])) <= 800:
                        if len(lines[end]) < 4:
                            break
                        end += 1
            else:
                continue
            if end < i + 3:
                continue
            block = "\n".join(lines[i:end])
            if len(block) <= 900 and not _NOISE.search(block):
                options.append((len(terms & _terms(block)), block, hit))
    if options:
        score, text, item = max(options, key=lambda x: x[0])
        if score >= 3:
            return [(text, item)]
    return []


def _paired_clauses(question, hit, corpus):
    """Два подпункта одной главы, оба об объектах из вопроса."""
    if not re.search(r"и как\w* требован|чем отлич|сравн", question, re.I):
        return []
    terms = _terms(question)
    starts = list(re.finditer(r"(?m)^[| ]*((?:\d+\.)+)\d+\.\s", hit.excerpt))
    for left, right in zip(starts, starts[1:]):
        if left[1] != right[1]:
            continue
        begin = hit.excerpt[left.start():right.start()].strip()
        end = re.split(r"(?m)^[| ]*\d+\.", hit.excerpt[right.end():], maxsplit=1)[0].strip()
        finish = hit.excerpt[right.start():right.end()] + end
        if (len(begin) > 1100 or len(finish) > 700 or _NOISE.search(begin + finish)
                or min(len(_terms(t) & terms) for t in (begin, finish)) < 2):
            continue
        pairs = [(begin, hit), (finish, hit)]
        if hit.excerpt.endswith(end):
            for other in corpus.neighbours(hit):
                if corpus.by_id[other.chunk["chunk_id"]] <= corpus.by_id[hit.chunk["chunk_id"]]:
                    continue
                first = other.excerpt.splitlines()[0]
                if _BULLET.match(first.lstrip("| ")) and not _NOISE.search(first) and _terms(first) & terms:
                    pairs.append((first, other))
        return pairs
    return []


def conflicting_durations(question, hits):
    """Распознаём только явно одинаковые формулировки с разными сроками."""
    groups = {}
    terms = _terms(question)
    for text, hit in _windows(hits):
        if len(terms & _terms(text)) < 2 or len(_DURATION.findall(text)) != 1:
            continue
        pattern = _DURATION.sub("…", text.casefold())
        previous = groups.setdefault(pattern, (text, hit))
        if (previous[1].doc_id != hit.doc_id
                and _DURATION.findall(previous[0]) != _DURATION.findall(text)):
            if re.search(r"сравн|отлич|разниц|различ|кажд", question, re.I):
                return render([previous, (text, hit)])
            return "", []
    return None


def _durations(question, groups):
    """Ищем сам срок вместе с условием. Для нескольких актов сохраняем лучший пункт каждого."""
    terms = _terms(question)
    options = []
    for entries in groups.values():
        for line, hit in _windows(entries):
            values = _DURATION.findall(line)
            if not values:
                continue
            if line.endswith(":"):
                line = _with_continuation(line, hit)
            overlap = terms & _terms(line)
            if len(overlap) < 3:
                continue
            score = len(overlap) + min(2, len(values)) - len(line) / 1200
            options.append((score, line, hit))
    options.sort(key=lambda c: -c[0])
    if not options:
        return []
    chosen = []
    seen = set()
    for score, text, hit in options:
        if hit.doc_id in seen or score < .6 * options[0][0]:
            continue
        seen.add(hit.doc_id)
        chosen.append((text, hit))
        if len(chosen) == 2 or not re.search(r"\bсроки\b|сравн|отлич", question, re.I):
            break
    return chosen


def specific_passages(question, corpus, hits, evidence, picked, candidates):
    """Вернуть пары (текст, исходный фрагмент) либо сохранить текущий отбор."""
    if not hits:
        return []
    original = " ".join(text for text, _ in picked)
    terms = _terms(question)
    if original:
        instructions = _instructions(question, corpus, hits, candidates)
        if instructions:
            return instructions + picked[:1] if re.search(r"\bпочему\b", question, re.I) else instructions
        listed = _listed_answer(question, hits)
        if listed:
            return listed + picked[-1:] if re.match(r"кто\b", question, re.I) else listed
        paired = _paired_clauses(question, hits[0], corpus)
        if paired:
            return paired
        if re.search(r"\bгде\b", question, re.I) and re.search(r"(?:сколько|когда|как долго)", question, re.I):
            # Вопрос о месте и времени. Сохраняем связанные строки одной инструкции.
            rows = [(s, h) for s, h in _windows(hits[:1]) if len(_terms(s) & terms) >= 2]
            if 1 < len(rows) <= 4 and sum(len(s) for s, _ in rows) <= 1050:
                return rows
    focus = re.findall(r"«([а-яёa-z]{5,})»", question.lower())
    if len(focus) >= 2:
        definitions = {}
        for line, hit in _windows(corpus.document(hits[0])):
            match = _GLOSSARY.match(line)
            if match:
                definitions[match[1][:5].lower()] = (_with_continuation(line, hit), hit)
        if all(key[:5] in definitions for key in focus):
            return [definitions[key[:5]] for key in focus[:3]]

    if re.search(r"\bрежим\w*|\bграфик\w*", question, re.I) and not _CLOCK.search(original):
        options = [(line, item) for line, item in _windows(hits)
                   if len(_CLOCK.findall(line)) >= 2 and _terms(line) & terms]
        if options:
            best = options[0][1]
            return [(line, item) for line, item in _windows([best, *corpus.neighbours(best)])
                    if (_DURATION.search(line) or len(_CLOCK.findall(line)) >= 2)
                    and _terms(line) & terms][:5]

    if re.search(r"\bсрок(?:и)?\b|продл\w*|продлева\w*", question, re.I) and (original or evidence):
        if not _DURATION.search(original) or re.search(r"\bсроки\b|продл\w*", question, re.I):
            groups = {}
            for hit in hits[:5]:
                if hit.doc_id not in groups and len(groups) < 3:
                    groups[hit.doc_id] = corpus.document(hit)
            options = _durations(question, groups)
            if options:
                if len(options) > 1:
                    # Отдельный срок согласования или доработки может идти следующим пунктом.
                    related = [(line, hit) for line, hit in _windows(hits[:5])
                               if len(_DURATION.findall(line)) >= 2 and len(terms & _terms(line)) >= 3
                               and hit.doc_id in {h.doc_id for _, h in options}]
                    options.extend(related[:1])
                return options

    if original and re.match(r"как\b", question, re.I):
        hit = hits[0]
        if (len(hit.excerpt) <= 600 and "\n" in hit.excerpt and not _NOISE.search(hit.excerpt)
                and len(_terms(hit.excerpt) & terms) >= 3):
            return [(hit.excerpt, hit)]

    # В пошаговой инструкции пункты, разделённые маркерами, цитируются отдельно.
    if original and any("➢" in h.excerpt for h in hits):
        steps = [(line, h) for line, h in _windows(hits)
                 if "➢" in line and len(terms & _terms(line)) >= 2]
        if steps:
            top = max(steps, key=lambda x: len(terms & _terms(x[0])))
            selected = [(s, h) for s, h in steps if h.doc_id == top[1].doc_id]
            conditions = [(s, h) for s, h in _windows([top[1]])
                          if re.search(r"необходим|обязател|требуется", s, re.I) and terms & _terms(s)]
            return selected[:3] + conditions[:1]
    # В одном абзаце нередко сформулировано несколько условий для одной роли.
    fuller = []
    for text, hit in picked:
        original_hit = next((h for h in hits if h.chunk == hit.chunk), hit)
        line = next((s for s, _ in _windows([original_hit]) if text in s and len(s) <= 420
                     and len(terms & _terms(s)) >= 3), text)
        fuller.append((line, original_hit))
    return fuller


def with_external(question, picked, candidates, external):
    """Локальный факт и отдельные определения. Сохраняем URL и заголовки статей."""
    terms = _terms(question)
    names = {h.doc_id.lower() for h in external if h.doc_id.isascii()}
    if names:
        # Документ, в котором буквально назван продукт, предпочтительнее
        # общего совпадения по словам вроде «доступ» или «протокол».
        matches = [(line, item) for line, item in _windows(candidates)
                   if names & set(_WORD.findall(line.lower()))]
        picked = sorted(matches, key=lambda x: -len(terms & _terms(x[0])))[:1]
        if not picked:
            for hit in candidates:
                # В инструкциях название продукта нередко записывают через пробел.
                title = (hit.title or "") + " " + hit.excerpt[:80]
                if not any(n in title.lower().replace(" ", "") for n in names):
                    continue
                request = _request_steps(hit)
                if request and terms & _terms(request[0][0]):
                    picked = request
                    break
                lines = [(s, h) for s, h in _windows([hit]) if terms & _terms(s)]
                if lines:
                    picked = sorted(lines, key=lambda x: (-len(terms & _terms(x[0])), -len(x[0])))[:1]
                    break
    for hit in external[:2]:
        lines = re.split(r"(?<!англ\.)(?<=[.!?])\s+(?=[А-ЯЁA-Z«])|\n+", hit.excerpt)
        useful = [s for s in lines if 25 <= len(s) <= 650 and not _NOISE.search(s)]
        if not useful:
            continue
        chosen = [useful[0]]
        def relevance(sentence):
            contrast = len(external) > 1 and re.search(r"\b(?:без|отличие|не|вместо|однако)\b", sentence, re.I)
            return (bool(contrast), len(terms & _terms(sentence)), len(sentence))
        rest = sorted(useful[1:], key=relevance, reverse=True)
        for line in rest:
            if len(chosen) == (2 if len(external) > 1 else 3):
                break
            if terms & _terms(line) or len(external) > 1:
                chosen.append(line)
        picked.extend((line, hit) for line in chosen)
    return picked


def render(pairs: list[tuple[str, Retrieved]]) -> tuple[str, list[Source]]:
    lines, sources, seen = [], [], set()
    for text, hit in pairs:
        flat = " ".join(text.split())
        if not flat or flat in seen or flat not in " ".join(hit.excerpt.split()):
            continue
        seen.add(flat)
        sources.append(Source(doc_id=hit.doc_id, title=hit.title, excerpt=text,
                              source_type=hit.source_type, chunk=hit.chunk, url=hit.url))
        lines.append(f"{flat} [{len(sources)}]")
    return "\n".join(lines), sources

