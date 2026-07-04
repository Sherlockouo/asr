import tempfile
import unittest
from pathlib import Path

from app.agent.tasks import (
    AgentTaskCreate,
    AgentTaskFeedbackRequest,
    AgentTaskRetryRequest,
    AgentTaskService,
    AgentTaskStore,
    WorkerRunResult,
    WorkerSpec,
)


def worker_specs(executable: str = "python3"):
    return {
        "hermes": WorkerSpec(
            id="hermes",
            label="Hermes",
            role="Coordinator",
            executable=executable,
            capabilities=("research", "general"),
        ),
        "codex": WorkerSpec(
            id="codex",
            label="Codex",
            role="Code worker",
            executable=executable,
            capabilities=("code",),
        ),
        "claudecode": WorkerSpec(
            id="claudecode",
            label="Claude Code",
            role="Writing worker",
            executable=executable,
            capabilities=("writing",),
        ),
    }


class AgentTaskServiceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = str(Path(self.tmp.name))
        self.store = AgentTaskStore(Path(self.tmp.name) / "tasks.db")

    def tearDown(self):
        self.tmp.cleanup()

    async def test_sync_task_completion_records_events(self):
        async def runner(spec, prompt, cwd, max_seconds):
            return WorkerRunResult(returncode=0, stdout="done")

        service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        task = await service.create(
            AgentTaskCreate(text="总结这个产品方向", worker="claudecode", cwd=self.cwd, run_async=False)
        )

        self.assertEqual(task.status, "completed")
        self.assertEqual(task.worker, "claudecode")
        self.assertEqual(task.intent, "writing")
        self.assertEqual(task.result, "done")
        self.assertTrue(task.unread)

        events = service.events(task.id)
        event_types = [event.type for event in events]
        self.assertIn("created", event_types)
        self.assertIn("routed", event_types)
        self.assertIn("started", event_types)
        self.assertIn("completed", event_types)

    async def test_empty_worker_output_is_failed_not_completed(self):
        async def runner(spec, prompt, cwd, max_seconds):
            return WorkerRunResult(returncode=0, stdout="")

        service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        task = await service.create(
            AgentTaskCreate(text="研究一下 TSLA 最近资讯", worker="hermes", cwd=self.cwd, run_async=False)
        )

        self.assertEqual(task.status, "failed")
        self.assertIn("returned no output", task.error)
        self.assertIsNone(task.result)

    async def test_retry_can_rerun_failed_task(self):
        calls = 0

        async def runner(spec, prompt, cwd, max_seconds):
            nonlocal calls
            calls += 1
            if calls == 1:
                return WorkerRunResult(returncode=1, stderr="first failure")
            return WorkerRunResult(returncode=0, stdout="second success")

        service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        task = await service.create(
            AgentTaskCreate(text="修复 backend bug", worker="codex", cwd=self.cwd, run_async=False)
        )
        self.assertEqual(task.status, "failed")

        retried = await service.retry(task.id, AgentTaskRetryRequest(run_async=False))

        self.assertEqual(retried.status, "completed")
        self.assertEqual(retried.result, "second success")
        self.assertEqual(calls, 2)

    async def test_archive_and_feedback_are_persisted(self):
        async def runner(spec, prompt, cwd, max_seconds):
            return WorkerRunResult(returncode=0, stdout="done")

        service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        task = await service.create(AgentTaskCreate(text="写一个方案", cwd=self.cwd, run_async=False))

        feedback = service.feedback(task.id, AgentTaskFeedbackRequest(feedback="accepted", note="looks good"))
        self.assertEqual(feedback.user_feedback, "accepted")

        archived = service.archive(task.id)
        self.assertEqual(archived.status, "archived")
        self.assertFalse(archived.unread)
        self.assertEqual(self.store.list(), [])
        self.assertEqual(len(self.store.list(include_archived=True)), 1)

    async def test_mark_read_consumes_unread_without_reordering_task(self):
        async def runner(spec, prompt, cwd, max_seconds):
            return WorkerRunResult(returncode=0, stdout="done")

        service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        task = await service.create(AgentTaskCreate(text="查一下特斯拉最近资讯", cwd=self.cwd, run_async=False))
        before = task.updated_at

        read = service.mark_read(task.id)

        self.assertFalse(read.unread)
        self.assertEqual(read.updated_at, before)
        self.assertIn("read", [event.type for event in service.events(task.id)])

    async def test_worker_diagnostics_report_unavailable(self):
        async def runner(spec, prompt, cwd, max_seconds):
            return WorkerRunResult(returncode=0, stdout="unused")

        service = AgentTaskService(
            store=self.store,
            worker_specs=worker_specs(executable="voiceinject-missing-worker-bin"),
            runner=runner,
        )

        statuses = {worker["id"]: worker["status"] for worker in service.workers()}
        self.assertEqual(statuses["hermes"], "unavailable")
        self.assertEqual(statuses["codex"], "unavailable")
        self.assertEqual(statuses["claudecode"], "unavailable")

    async def test_worker_diagnostics_restore_recent_auth_error_from_store(self):
        async def runner(spec, prompt, cwd, max_seconds):
            return WorkerRunResult(returncode=1, stderr="401 invalid API key token")

        first_service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        task = await first_service.create(
            AgentTaskCreate(text="研究一下 TSLA 最近资讯", worker="hermes", cwd=self.cwd, run_async=False)
        )
        self.assertEqual(task.status, "failed")

        second_service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        hermes = next(worker for worker in second_service.workers() if worker["id"] == "hermes")

        self.assertEqual(hermes["status"], "needs_auth")
        self.assertIn("Authentication failed", hermes["last_error"])

    async def test_auto_route_falls_back_when_preferred_worker_needs_auth(self):
        async def runner(spec, prompt, cwd, max_seconds):
            if spec.id == "hermes":
                return WorkerRunResult(returncode=1, stderr="401 invalid API key token")
            return WorkerRunResult(returncode=0, stdout=f"{spec.id} handled")

        service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        failed = await service.create(
            AgentTaskCreate(text="研究一下 TSLA 最近资讯", worker="hermes", cwd=self.cwd, run_async=False)
        )
        self.assertEqual(failed.status, "failed")

        fallback = await service.create(
            AgentTaskCreate(text="研究一下 TSLA 最近资讯", cwd=self.cwd, run_async=False)
        )

        self.assertEqual(fallback.status, "completed")
        self.assertEqual(fallback.worker, "claudecode")
        self.assertEqual(fallback.intent, "research")
        self.assertIn("fell back to claudecode", fallback.routing_reason)

    async def test_code_intent_routes_to_codex(self):
        async def runner(spec, prompt, cwd, max_seconds):
            return WorkerRunResult(returncode=0, stdout="fixed")

        service = AgentTaskService(store=self.store, worker_specs=worker_specs(), runner=runner)
        task = await service.create(AgentTaskCreate(text="修复这个 backend bug", cwd=self.cwd, run_async=False))

        self.assertEqual(task.worker, "codex")
        self.assertEqual(task.intent, "code")
        self.assertEqual(task.status, "completed")


if __name__ == "__main__":
    unittest.main()
