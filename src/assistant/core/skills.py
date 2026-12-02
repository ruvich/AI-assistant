"""Навыки по стандарту SKILL.md с прогрессивной загрузкой (CORE-06).

<skills_dir>/<name>/SKILL.md:
    ---
    name: hello
    description: Что делает навык и КОГДА его использовать
    ---
    Тело — подробная инструкция для модели.

В контекст модели всегда попадает только индекс (имя + описание); тело — по запросу через load_skill
или при ручном вызове владельцем командой /<name>.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from assistant.observability.logging import get_logger

log = get_logger(__name__)

SKILL_FILE = "SKILL.md"
NAME_RE = re.compile(r"^[a-z0-9-]{1,64}$")
DESCRIPTION_MAX = 1024
INDEX_HEADER = "Навыки. Если задача подходит под описание, сначала вызови load_skill(name):"
_COMMAND_RE = re.compile(r"^/([a-z0-9-]{1,64})(?:\s+(.*))?$", re.DOTALL)


class SkillError(ValueError):
    """Невалидный SKILL.md."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    path: Path  # папка навыка

    def files(self) -> list[str]:
        """Остальные файлы папки навыка (относительные пути), кроме SKILL.md."""
        return sorted(
            p.relative_to(self.path).as_posix()
            for p in self.path.rglob("*")
            if p.is_file() and p.name != SKILL_FILE
        )


def parse_skill(skill_file: Path) -> Skill:
    """Разбирает SKILL.md; при ошибке бросает SkillError с причиной."""
    text = skill_file.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n")
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        raise SkillError("нет frontmatter: файл должен начинаться со строки ---")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise SkillError("frontmatter не закрыт строкой ---") from None
    try:
        meta = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as exc:
        raise SkillError(f"битый YAML во frontmatter: {exc}") from None
    if not isinstance(meta, dict):
        raise SkillError("frontmatter должен быть словарём YAML")

    name, description = meta.get("name"), meta.get("description")
    folder = skill_file.parent.name
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise SkillError(f"name должен соответствовать ^[a-z0-9-]{{1,64}}$, получено {name!r}")
    if name != folder:
        raise SkillError(f"name {name!r} не совпадает с именем папки {folder!r}")
    if not isinstance(description, str) or not description.strip():
        raise SkillError("description обязателен")
    if len(description) > DESCRIPTION_MAX:
        raise SkillError(f"description длиннее {DESCRIPTION_MAX} символов")
    body = "\n".join(lines[end + 1 :]).strip()
    return Skill(name=name, description=" ".join(description.split()), body=body, path=skill_file.parent)


def parse_command(text: str) -> tuple[str, str] | None:
    """«/hello привет» → ("hello", "привет"); не команда → None."""
    match = _COMMAND_RE.match(text.strip())
    if not match:
        return None
    return match.group(1), (match.group(2) or "").strip()


class SkillRegistry:
    """Реестр навыков из нескольких каталогов. Перечитывает их без рестарта, если что-то изменилось."""

    def __init__(self, dirs: list[Path]) -> None:
        self.dirs = [Path(d) for d in dirs]
        self._skills: dict[str, Skill] = {}
        self._signature: tuple[tuple[str, int], ...] | None = None
        self.errors: list[str] = []  # причины пропуска невалидных навыков — для логов и тестов
        self.refresh()

    def _current_signature(self) -> tuple[tuple[str, int], ...]:
        """mtime каталогов навыков и их SKILL.md: меняется при добавлении, удалении и правке навыка."""
        stamps: list[tuple[str, int]] = []
        for base in self.dirs:
            if not base.is_dir():
                continue
            stamps.append((str(base), base.stat().st_mtime_ns))
            for skill_file in base.glob(f"*/{SKILL_FILE}"):
                stamps.append((str(skill_file.parent), skill_file.parent.stat().st_mtime_ns))
                stamps.append((str(skill_file), skill_file.stat().st_mtime_ns))
        return tuple(sorted(stamps))

    def refresh(self) -> bool:
        """Перечитывает навыки, если каталоги изменились. Возвращает True, если перечитал."""
        signature = self._current_signature()
        if signature == self._signature:
            return False
        skills: dict[str, Skill] = {}
        errors: list[str] = []
        for base in self.dirs:
            if not base.is_dir():
                continue
            for skill_file in sorted(base.glob(f"*/{SKILL_FILE}")):
                try:
                    skill = parse_skill(skill_file)
                except (SkillError, OSError) as exc:
                    errors.append(f"{skill_file}: {exc}")
                    log.warning("skill.invalid", path=str(skill_file), reason=str(exc))
                    continue
                if skill.name in skills:
                    errors.append(
                        f"{skill_file}: навык {skill.name} уже загружен из {skills[skill.name].path}"
                    )
                    log.warning("skill.duplicate", path=str(skill_file), name=skill.name)
                    continue
                skills[skill.name] = skill
        self._skills, self.errors, self._signature = skills, errors, signature
        return True

    def get(self, name: str) -> Skill | None:
        self.refresh()
        return self._skills.get(name)

    def names(self) -> list[str]:
        self.refresh()
        return sorted(self._skills)

    def index_text(self) -> str | None:
        """Индекс для контекста модели: только имена и описания, без тел. Нет навыков — None."""
        self.refresh()
        if not self._skills:
            return None
        lines = [f"- {s.name}: {s.description}" for s in sorted(self._skills.values(), key=lambda s: s.name)]
        return "\n".join([INDEX_HEADER, *lines])
