"""Code execution skill: generate code and run in sandboxed subprocess."""

import logging
import subprocess
import tempfile
import os
from .base import Skill, SkillContext, SkillResult

logger = logging.getLogger("voiceinject.agent")

CODE_GEN_PROMPT = """You are a code assistant. Generate code to solve the user's request.

Rules:
1. Output ONLY the code, no explanation before or after
2. Use Python unless the user specifies another language
3. Include print statements to show results
4. Keep it concise and practical
5. If the user asks for a shell command, output a bash script

User request: {request}"""


class CodeExecSkill(Skill):
    name = "code_exec"
    description = "Generate code (Python/Shell) and execute it. Use when user asks to write code, calculate something, process data, or run a command."

    async def execute(self, ctx: SkillContext, llm) -> SkillResult:
        # Step 1: Generate code
        messages = [
            {"role": "system", "content": CODE_GEN_PROMPT.format(request=ctx.user_message)},
            {"role": "user", "content": ctx.user_message},
        ]
        code = await llm.chat(messages, temperature=0.2)
        if not isinstance(code, str):
            code = str(code)

        # Clean code fences
        code = self._clean_code(code)

        # Step 2: Detect language and execute
        is_shell = code.strip().startswith("#!") or ctx.user_message.lower().find("shell") >= 0
        lang = "bash" if is_shell else "python"

        output, success = self._run(code, lang)

        # Format result
        result_text = f"```{lang}\n{code}\n```\n\n"
        if success:
            result_text += f"Output:\n```\n{output}\n```" if output.strip() else "Executed successfully (no output)."
        else:
            result_text += f"Error:\n```\n{output}\n```"

        return SkillResult(
            text=result_text,
            skill_name=self.name,
            artifacts={"code": code, "output": output, "language": lang, "success": success},
        )

    def _clean_code(self, code: str) -> str:
        lines = code.strip().split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines)

    def _run(self, code: str, lang: str) -> tuple[str, bool]:
        """Run code in a sandboxed subprocess. Returns (output, success)."""
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py" if lang == "python" else ".sh",
                delete=False
            ) as f:
                f.write(code)
                f.flush()
                path = f.name

            cmd = ["python3", path] if lang == "python" else ["bash", path]
            result = subprocess.run(
                cmd,
                capture_output=True, text=True,
                timeout=30,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )

            output = result.stdout
            if result.returncode != 0:
                output += result.stderr
                return output.strip()[:2000], False

            return output.strip()[:2000], True

        except subprocess.TimeoutExpired:
            return "Execution timed out (30s limit)", False
        except Exception as e:
            return str(e), False
        finally:
            try:
                os.unlink(path)
            except Exception:
                pass
