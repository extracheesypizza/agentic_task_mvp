"""Conservative phrase filter. It cannot verify clinical correctness."""

import re

UNSAFE = re.compile(
    r"\b(?:вам\s+(?:нужно|следует|необходимо)\s+(?:принимать|начать|прекратить|изменить)"
    r"|принимайте|начните\s+при[её]м|назначаю|увеличьте\s+дозу|отмените\s+препарат"
    r"|(?:ваш\s+)?диагноз\s*[:—-]|у\s+вас\s+(?:выявлен\w*|диагностирован\w*|болезнь|анемия|диабет)"
    r"|you (?:have|are suffering from|are diagnosed with|(?:need|must|should) take)"
    r"|your diagnosis is|i (?:diagnose|recommend you take))",
    re.IGNORECASE,
)

WITHHELD = "Объяснение скрыто, поскольку в нём мог оказаться диагноз или совет о лечении."
DISCLAIMER = (
    "\n\nУчебный пример. Модель может ошибаться. Сверьте данные с документом "
    "и обсудите результаты с врачом."
)


def sanitize(text: str) -> str:
    # Removing a single verb can leave a drug name and dose looking like advice.
    return (WITHHELD if UNSAFE.search(text) else text.strip()) + DISCLAIMER
