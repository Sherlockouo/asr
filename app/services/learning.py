import json
import re
from difflib import SequenceMatcher
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time


@dataclass
class LearningExample:
    raw_text: str
    model_text: str
    final_text: str
    context: str = "general"
    focus_app: str = ""
    created_at: float = 0.0


@dataclass
class CorrectionRule:
    source: str
    target: str
    count: int = 0
    updated_at: float = 0.0
    context: str = "general"
    focus_app: str = ""


class LearningStore:
    def __init__(self, path: str | None = None):
        self.path = Path(path or Path.home() / ".voiceinject" / "learning_examples.jsonl")
        self.rules_path = self.path.with_name("correction_memory.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.examples: list[LearningExample] = []
        self.rules: dict[str, CorrectionRule] = {}
        self._load()
        self._load_rules()

    def add(self, raw_text: str, model_text: str, final_text: str, context: str = "general", focus_app: str = "") -> bool:
        raw_text = raw_text.strip()
        model_text = model_text.strip()
        final_text = final_text.strip()
        if not raw_text or not final_text or final_text == model_text:
            return False

        example = LearningExample(
            raw_text=raw_text,
            model_text=model_text,
            final_text=final_text,
            context=context or "general",
            focus_app=focus_app or "",
            created_at=time(),
        )
        self.examples.append(example)
        self.examples = self.examples[-500:]
        self._learn_corrections(model_text=model_text, final_text=final_text, context=context, focus_app=focus_app)

        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(example), ensure_ascii=False) + "\n")
        return True

    def relevant(self, text: str, context: str = "general", focus_app: str = "", limit: int = 3) -> list[LearningExample]:
        query_tokens = self._tokens(text)
        if not query_tokens:
            return []

        scored: list[tuple[float, LearningExample]] = []
        for example in self.examples:
            score = len(query_tokens & self._tokens(example.raw_text + " " + example.model_text + " " + example.final_text))
            if example.context == context:
                score += 1
            if focus_app and example.focus_app == focus_app:
                score += 1
            if score > 0:
                scored.append((score + example.created_at / 1_000_000_000_000, example))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [example for _, example in scored[:limit]]

    def relevant_rules(self, text: str, context: str = "general", focus_app: str = "", limit: int = 8) -> list[CorrectionRule]:
        scored: list[tuple[float, CorrectionRule]] = []
        text_lower = text.lower()
        tokens = self._tokens(text)

        for rule in self.rules.values():
            score = 0.0
            if rule.source.lower() in text_lower:
                score += 6.0
            if self._tokens(rule.source) & tokens:
                score += 2.0
            if rule.context == context:
                score += 0.6
            if focus_app and rule.focus_app == focus_app:
                score += 0.8
            score += min(rule.count, 6) * 0.35
            score += rule.updated_at / 10_000_000_000_000
            if score >= 2.0:
                scored.append((score, rule))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [rule for _, rule in scored[:limit]]

    def list_rules(self) -> list[CorrectionRule]:
        return sorted(self.rules.values(), key=lambda rule: (rule.count, rule.updated_at), reverse=True)

    def add_rule(self, source: str, target: str, context: str = "general", focus_app: str = "") -> bool:
        source = source.strip()
        target = target.strip()
        if not self._valid_replacement(source, target):
            return False
        key = f"{source}\0{target}"
        existing = self.rules.get(key)
        if existing:
            existing.count += 1
            existing.updated_at = time()
        else:
            self.rules[key] = CorrectionRule(
                source=source,
                target=target,
                count=1,
                updated_at=time(),
                context=context or "general",
                focus_app=focus_app or "",
            )
        self._save_rules()
        return True

    def replace_rules(self, rules: list[dict]) -> int:
        self.rules = {}
        for item in rules[:300]:
            self.add_rule(
                source=str(item.get("source", "")),
                target=str(item.get("target", "")),
                context=str(item.get("context", "general")),
                focus_app=str(item.get("focus_app", "")),
            )
        return len(self.rules)

    def _load(self):
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines()[-500:]:
            try:
                data = json.loads(line)
                self.examples.append(LearningExample(**data))
            except Exception:
                continue

    def _load_rules(self):
        if not self.rules_path.exists():
            return
        try:
            data = json.loads(self.rules_path.read_text(encoding="utf-8"))
        except Exception:
            return
        for key, value in data.items():
            try:
                self.rules[key] = CorrectionRule(**value)
            except Exception:
                continue

    def _save_rules(self):
        data = {key: asdict(rule) for key, rule in self.rules.items()}
        self.rules_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _learn_corrections(self, model_text: str, final_text: str, context: str, focus_app: str):
        for source, target in self._extract_replacements(model_text, final_text):
            key = f"{source}\0{target}"
            existing = self.rules.get(key)
            if existing:
                existing.count += 1
                existing.updated_at = time()
                existing.context = context or existing.context
                existing.focus_app = focus_app or existing.focus_app
            else:
                self.rules[key] = CorrectionRule(
                    source=source,
                    target=target,
                    count=1,
                    updated_at=time(),
                    context=context or "general",
                    focus_app=focus_app or "",
                )

        # Keep memory compact and prompt-friendly.
        ranked = sorted(self.rules.items(), key=lambda item: (item[1].count, item[1].updated_at), reverse=True)
        self.rules = dict(ranked[:300])
        self._save_rules()

    @staticmethod
    def _extract_replacements(before: str, after: str) -> list[tuple[str, str]]:
        replacements: list[tuple[str, str]] = []
        source, target = LearningStore._changed_span(before, after)
        if LearningStore._valid_replacement(source, target):
            replacements.append((source, target))

        matcher = SequenceMatcher(a=before, b=after, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "replace":
                continue
            source = before[i1:i2].strip()
            target = after[j1:j2].strip()
            is_subrule = any(source in old_source and target in old_target for old_source, old_target in replacements)
            if LearningStore._valid_replacement(source, target) and not is_subrule and (source, target) not in replacements:
                replacements.append((source, target))
        return replacements[:8]

    @staticmethod
    def _changed_span(before: str, after: str) -> tuple[str, str]:
        prefix = 0
        max_prefix = min(len(before), len(after))
        while prefix < max_prefix and before[prefix] == after[prefix]:
            prefix += 1

        suffix = 0
        max_suffix = min(len(before) - prefix, len(after) - prefix)
        while suffix < max_suffix and before[len(before) - 1 - suffix] == after[len(after) - 1 - suffix]:
            suffix += 1

        end_before = len(before) - suffix if suffix else len(before)
        end_after = len(after) - suffix if suffix else len(after)
        return before[prefix:end_before].strip(), after[prefix:end_after].strip()

    @staticmethod
    def _valid_replacement(source: str, target: str) -> bool:
        if not source or not target or source == target:
            return False
        if len(source) > 40 or len(target) > 40:
            return False
        if len(source) == 1 and len(target) == 1 and source in "，。！？,.!?" and target in "，。！？,.!?":
            return False
        if re.fullmatch(r"\W+", source) and re.fullmatch(r"\W+", target):
            return False
        return True

    @staticmethod
    def _tokens(text: str) -> set[str]:
        normalized = text.lower()
        ascii_tokens = set(re.findall(r"[a-z0-9_#+.-]{2,}", normalized))
        cjk_tokens = set(re.findall(r"[\u4e00-\u9fff]{2,}", normalized))
        return ascii_tokens | cjk_tokens
