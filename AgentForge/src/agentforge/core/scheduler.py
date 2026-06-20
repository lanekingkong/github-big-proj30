"""Task Scheduler — persistent, priority-based job scheduling.

Supports cron-like, interval, and one-shot triggers with a pluggable
storage backend (SQLite default, PostgreSQL for production).  Integrates
with the AgentForge engine to schedule agent executions and workflows.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class TriggerType(str, Enum):
    """Trigger types for scheduled tasks."""

    CRON = "cron"
    INTERVAL = "interval"
    ONCE = "once"


class TaskStatus(str, Enum):
    """Lifecycle states of a scheduled task."""

    ACTIVE = "active"
    PAUSED = "paused"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    EXPIRED = "expired"


class TaskPriority(int, Enum):
    """Priority levels for task scheduling."""

    LOW = 0
    NORMAL = 5
    HIGH = 8
    CRITICAL = 10


class TaskTrigger(BaseModel):
    """Trigger configuration for a scheduled task."""

    trigger_type: TriggerType
    cron_expression: Optional[str] = None  # e.g. "*/5 * * * *"
    interval_seconds: Optional[int] = None
    run_at: Optional[datetime] = None  # ISO timestamp for once triggers
    timezone: str = Field(default="UTC")
    misfire_grace_seconds: int = Field(default=60)


class ScheduledTask(BaseModel):
    """A scheduled task definition."""

    task_id: str = Field(default_factory=lambda: f"task_{int(time.time() * 1000)}")
    name: str = Field(..., min_length=1)
    description: str = Field(default="")
    trigger: TaskTrigger
    payload: Dict[str, Any] = Field(default_factory=dict)
    priority: TaskPriority = TaskPriority.NORMAL
    max_retries: int = Field(default=3, ge=0)
    retry_delay_seconds: float = Field(default=10.0)
    timeout_seconds: float = Field(default=300.0)
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    enabled: bool = Field(default=True)


class TaskExecution(BaseModel):
    """Record of a single task execution."""

    execution_id: str = Field(default_factory=lambda: f"exec_{int(time.time() * 1000)}")
    task_id: str
    status: TaskStatus = TaskStatus.RUNNING
    started_at: float = 0.0
    completed_at: Optional[float] = None
    duration_ms: float = 0.0
    result: Any = None
    error: Optional[str] = None
    retry_count: int = 0


# ---------------------------------------------------------------------------
# Cron Parser (minimal)
# ---------------------------------------------------------------------------


class CronParser:
    """Minimal cron expression parser.

    Supports the standard 5-field format: minute hour day month weekday.
    """

    RANGES = {
        "minute": (0, 59),
        "hour": (0, 23),
        "day": (1, 31),
        "month": (1, 12),
        "weekday": (0, 6),
    }

    @staticmethod
    def matches(expression: str, dt: Optional[datetime] = None) -> bool:
        """Check if a cron expression matches a given datetime (or now)."""
        if dt is None:
            dt = datetime.now(timezone.utc)

        fields = expression.strip().split()
        if len(fields) != 5:
            return False

        values = [dt.minute, dt.hour, dt.day, dt.month, dt.weekday()]
        for field_expr, value, (name, (lo, hi)) in zip(fields, values, CronParser.RANGES.items()):
            if not CronParser._field_matches(field_expr, value, lo, hi):
                return False
        return True

    @staticmethod
    def _field_matches(expr: str, value: int, lo: int, hi: int) -> bool:
        if expr == "*":
            return True
        for part in expr.split(","):
            part = part.strip()
            if "/" in part:
                base, step = part.split("/")
                base = lo if base == "*" else int(base)
                step = int(step)
                if value >= base and (value - base) % step == 0:
                    return True
            elif "-" in part:
                start, end = map(int, part.split("-"))
                if start <= value <= end:
                    return True
            else:
                if int(part) == value:
                    return True
        return False


# ---------------------------------------------------------------------------
# Storage Backend
# ---------------------------------------------------------------------------


class InMemoryStorage:
    """In-memory task storage backed by a dict.  For production use SQLAlchemy."""

    def __init__(self) -> None:
        self._tasks: Dict[str, ScheduledTask] = {}
        self._executions: List[TaskExecution] = []
        self._lock = asyncio.Lock()

    async def save_task(self, task: ScheduledTask) -> None:
        async with self._lock:
            self._tasks[task.task_id] = task

    async def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        return self._tasks.get(task_id)

    async def list_active(self) -> List[ScheduledTask]:
        return [t for t in self._tasks.values() if t.enabled]

    async def delete_task(self, task_id: str) -> bool:
        async with self._lock:
            return self._tasks.pop(task_id, None) is not None

    async def save_execution(self, execution: TaskExecution) -> None:
        async with self._lock:
            self._executions.append(execution)

    async def list_executions(self, task_id: str, limit: int = 50) -> List[TaskExecution]:
        return [e for e in self._executions if e.task_id == task_id][-limit:]


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class TaskScheduler:
    """Priority-based task scheduler with persistent storage.

    Features
    --------
    - Cron / interval / once trigger modes
    - Persistent task queue (in-memory for dev, SQLAlchemy for prod)
    - Priority scheduling (critical > high > normal > low)
    - Execution history with per-task retention
    - Graceful shutdown
    """

    def __init__(self, storage: Optional[InMemoryStorage] = None, tick_interval: float = 1.0) -> None:
        self.storage = storage or InMemoryStorage()
        self.tick_interval = tick_interval
        self._running = False
        self._tick_task: Optional[asyncio.Task[Any]] = None
        self._running_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._executors: Dict[str, Callable[..., Any]] = {}
        logger.info("scheduler_initialized", tick_interval=tick_interval)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the scheduler loop."""
        self._running = True
        self._tick_task = asyncio.create_task(self._tick_loop())
        logger.info("scheduler_started")

    async def stop(self) -> None:
        """Stop the scheduler gracefully."""
        self._running = False
        if self._tick_task is not None:
            self._tick_task.cancel()
            try:
                await self._tick_task
            except asyncio.CancelledError:
                pass
        # Wait for running tasks
        if self._running_tasks:
            await asyncio.gather(*self._running_tasks.values(), return_exceptions=True)
        logger.info("scheduler_stopped")

    # ------------------------------------------------------------------
    # Task Management
    # ------------------------------------------------------------------

    async def schedule(self, task: ScheduledTask) -> ScheduledTask:
        """Register a new scheduled task."""
        await self.storage.save_task(task)
        logger.info("task_scheduled", task_id=task.task_id, name=task.name)
        return task

    async def unschedule(self, task_id: str) -> bool:
        """Remove a scheduled task."""
        return await self.storage.delete_task(task_id)

    async def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        """Retrieve a scheduled task by ID."""
        return await self.storage.get_task(task_id)

    async def list_tasks(self, tags: Optional[List[str]] = None) -> List[ScheduledTask]:
        """List all active tasks, optionally filtered by tags."""
        tasks = await self.storage.list_active()
        if tags:
            tasks = [t for t in tasks if any(tag in t.tags for tag in tags)]
        return tasks

    async def get_executions(self, task_id: str, limit: int = 50) -> List[TaskExecution]:
        """Return recent executions for a task."""
        return await self.storage.list_executions(task_id, limit)

    # ------------------------------------------------------------------
    # Executor Registration
    # ------------------------------------------------------------------

    def register_executor(self, task_name: str, executor: Callable[..., Any]) -> None:
        """Register a callback for tasks with a given name."""
        self._executors[task_name] = executor

    # ------------------------------------------------------------------
    # Tick Loop
    # ------------------------------------------------------------------

    async def _tick_loop(self) -> None:
        """Main scheduler loop — evaluates triggers and dispatches ready tasks."""
        while self._running:
            try:
                await self._tick()
            except Exception:
                logger.exception("scheduler_tick_error")
            await asyncio.sleep(self.tick_interval)

    async def _tick(self) -> None:
        """Evaluate all active tasks and dispatch those due for execution."""
        now = datetime.now(timezone.utc)
        tasks = await self.storage.list_active()

        # Sort by priority (highest first), then by task_id for determinism
        tasks.sort(key=lambda t: (-t.priority.value, t.task_id))

        for task in tasks:
            if task.task_id in self._running_tasks:
                continue
            if self._should_run(task, now):
                self._running_tasks[task.task_id] = asyncio.create_task(self._execute_task(task))

    def _should_run(self, task: ScheduledTask, now: datetime) -> bool:
        """Determine if a task is due for execution."""
        trigger = task.trigger
        if trigger.trigger_type == TriggerType.CRON:
            return trigger.cron_expression is not None and CronParser.matches(trigger.cron_expression, now)
        elif trigger.trigger_type == TriggerType.INTERVAL:
            # In production, track last execution time; for skeleton, always ready
            return True
        elif trigger.trigger_type == TriggerType.ONCE:
            if trigger.run_at is None:
                return False
            return now >= trigger.run_at
        return False

    async def _execute_task(self, task: ScheduledTask) -> None:
        """Execute a single task with retry logic."""
        execution = TaskExecution(task_id=task.task_id, started_at=time.time())
        logger.info("task_execution_started", task_id=task.task_id, name=task.name)

        executor = self._executors.get(task.name)
        if executor is None:
            execution.status = TaskStatus.FAILED
            execution.error = f"No executor registered for '{task.name}'"
            await self.storage.save_execution(execution)
            self._running_tasks.pop(task.task_id, None)
            return

        last_exc: Optional[Exception] = None
        for attempt in range(task.max_retries + 1):
            try:
                result = await asyncio.wait_for(
                    executor(task.payload),
                    timeout=task.timeout_seconds,
                )
                execution.status = TaskStatus.COMPLETED
                execution.result = result
                execution.retry_count = attempt
                execution.completed_at = time.time()
                execution.duration_ms = (execution.completed_at - execution.started_at) * 1000
                await self.storage.save_execution(execution)
                logger.info("task_execution_completed", task_id=task.task_id, attempts=attempt + 1)
                break
            except asyncio.TimeoutError:
                last_exc = Exception(f"Task timed out after {task.timeout_seconds}s")
                execution.status = TaskStatus.FAILED
                execution.error = str(last_exc)
                execution.retry_count = attempt
                logger.error("task_timeout", task_id=task.task_id)
                break
            except Exception as exc:
                last_exc = exc
                logger.warning("task_retry", task_id=task.task_id, attempt=attempt + 1, error=str(exc))
                if attempt < task.max_retries:
                    await asyncio.sleep(task.retry_delay_seconds)
        else:
            execution.status = TaskStatus.FAILED
            execution.error = str(last_exc)
            execution.retry_count = task.max_retries
            execution.completed_at = time.time()
            execution.duration_ms = (execution.completed_at - execution.started_at) * 1000
            await self.storage.save_execution(execution)
            logger.error("task_execution_failed", task_id=task.task_id, error=str(last_exc))

        self._running_tasks.pop(task.task_id, None)

        # Auto-disable one-shot tasks after completion
        if task.trigger.trigger_type == TriggerType.ONCE:
            task.enabled = False
            await self.storage.save_task(task)
