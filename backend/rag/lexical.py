"""Conservative lookup of whole parameter labels in the local glossary."""

import json
import re
import unicodedata
from pathlib import Path

GLOSSARY_PATH = Path(__file__).with_name("glossary.json")

# Explicit alternative labels from the checked-in definitions. A mention
# elsewhere in a definition need not be a synonym (e.g. ПТВ and МНО).
ALIASES = {
    "Гемоглобин": ("Hb", "Hgb"),
    "Эритроциты": ("красные кровяные тельца",),
    "СОЭ": ("скорость оседания эритроцитов",),
    "Глюкоза": ("декстроза",),
    "Мочевина": ("карбамид", "урея"),
    "Аланинаминотрансфераза": ("АЛТ", "АлАт", "аланиновая трансаминаза"),
    "Аспартатаминотрансфераза": ("АСТ", "АсАт", "аспарагиновая трансаминаза"),
    "Щелочная фосфатаза": ("ALP", "ALKP"),
    "Гамма-глутамилтрансфераза": ("ГГТ", "ГГТП"),
    "Холестерин": ("холестерол",),
    "Липопротеины низкой плотности": ("ЛПНП", "ЛНП", "LDL"),
    "Липопротеины высокой плотности": ("ЛПВП", "ЛВП", "HDL"),
    "Лактатдегидрогеназа": ("ЛДГ", "LDH"),
    "Тиреотропный гормон": ("ТТГ", "TSH", "тиреотропин", "тиротропин"),
    "Пролактин": ("PRL", "LTH"),
    "Фолликулостимулирующий гормон": ("ФСГ", "фоллитропин"),
    "Протромбиновое время": ("ПТВ",),
    "Активированное частичное тромбопластиновое время": ("АЧТВ",),
    "Простатический специфический антиген": ("ПСА",),
    "Раково-эмбриональный антиген": ("РЭА", "CEA"),
    "Альфа-фетопротеин": ("АФП",),
    "Эхокардиография": ("УЗИ сердца",),
    "Ультразвуковое исследование": ("УЗИ", "сонография"),
}


def normalize(label: str) -> str:
    text = unicodedata.normalize("NFKC", label).casefold().replace("\u0301", "")
    text = " ".join(text.replace("ё", "е").split())
    return re.sub(r" ?[-‐‑–—] ?", "-", text)


class Glossary:
    def __init__(self, records: list[dict]):
        if not records:
            raise ValueError("Empty glossary")
        self.size = len(records)
        self._index: dict[str, dict | None] = {}
        for record in records:
            term = record["term"]
            if not term.strip() or not record["plain"].strip():
                raise ValueError("Empty glossary term or definition")
            for name in (term, *ALIASES.get(term, ())):
                key = normalize(name)
                # Ambiguous labels must not depend on file order.
                if key in self._index and self._index[key] is not record:
                    self._index[key] = None
                else:
                    self._index[key] = record

    def lookup(self, label: str) -> dict | None:
        key = normalize(label)
        if key in self._index:
            return self._index[key]
        # Accept a parenthetical abbreviation only if both labels agree.
        pair = re.fullmatch(r"([^()]+?) ?\(([^()]+)\)", key)
        if pair:
            left = self._index.get(pair[1].strip())
            if left is self._index.get(pair[2].strip()):
                return left
        return None


def load_records() -> list[dict]:
    return json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))
