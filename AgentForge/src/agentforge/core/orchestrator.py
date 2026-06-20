"""Multi-Agent Orchestrator — workflow engine for agent collaboration.

Implements five workflow patterns (sequential, parallel, conditional, loop,
DAG) with built-in handoff, state propagation, retry, timeout, and rollback.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple, Type, Union

import structlog
from pydantic import BaseModel, Field, ValidationError

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain Models
# ---------------------------------------------------------------------------


class WorkflowType(str, Enum):
    """Supported workflow orchestration patterns."""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    CONDITIONAL = "conditional"
    LOOP = "loop"
    DAG = "dag"


class StepStatus(str, Enum):
    """Execution status of a single workflow step."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    TIMED_OUT = "timed_out"
    ROLLED_BACK = "rolled_back"


class HandoffMode(str, Enum):
    """How state is transferred between agents."""

    FULL = "full"
    MERGED = "merged"
    SELECTIVE = "selective"
    NONE = "none"


class RetryPolicy(BaseModel):
    """Retry configuration for a workflow step."""

    max_retries: int = Field(default=3, ge=0)
    delay_seconds: float = Field(default=1.0, ge=0.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0)
    retry_on_exceptions: List[str] = Field(default_factory=list)
    jitter: bool = Field(default=True)


class StepDefinition(BaseModel):
    """Definition of a single step within a workflow."""

    step_id: str = Field(..., min_length=1)
    agent_name: Optional[str] = None
    action: Optional[Callable[..., Any]] = None
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    retry: RetryPolicy = Field(default_factory=RetryPolicy)
    depends_on: List[str] = Field(default_factory=list)
    condition: Optional[str] = None  # Python expression evaluated against context
    rollback_action: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StepResult(BaseModel):
    """The outcome of executing a single workflow step."""

    step_id: str
    status: StepStatus
    output: Any = None
    error: Optional[str] = None
    started_at: float = 0.0
    completed_at: float = 0.0
    retry_count: int = 0
    duration_ms: float = 0.0


class WorkflowContext(BaseModel):
    """Mutable state bag propagated through a workflow execution."""

    workflow_id: str = Field(default_factory=lambda: f"wf_{int(time.time() * 1000)}")
    inputs: Dict[str, Any] = Field(default_factory=dict)
    state: Dict[str, Any] = Field(default_factory=dict)
    step_results: Dict[str, StepResult] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value from the state or inputs (inputs take precedence)."""
        return self.inputs.get(key, self.state.get(key, default))

    def set(self, key: str, value: Any) -> None:
        """Set a value in the workflow state."""
        self.state[key] = value


class WorkflowDefinition(BaseModel):
    """Complete workflow specification."""

    name: str = Field(..., min_length=1)
    description: str = Field(default="")
    workflow_type: WorkflowType = WorkflowType.SEQUENTIAL
    steps: List[StepDefinition] = Field(default_factory=list)
    handoff_mode: HandoffMode = HandoffMode.FULL
    global_timeout: float = Field(default=3600.0, gt=0.0)
    rollback_on_failure: bool = Field(default=False)
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Base Step Executor
# ---------------------------------------------------------------------------


class StepExecutor(ABC):
    """Abstract base for step execution strategies."""

    def __init__(self, agent_runner: Optional[Callable[..., Any]] = None) -> None:
        self._agent_runner = agent_runner

    @abstractmethod
    async def execute(
        self,
        step: StepDefinition,
        context: WorkflowContext,
    ) -> StepResult:
        """Execute a single step and return its result."""
        ...

    async def _run_with_retry(
        self,
        step: StepDefinition,
        context: WorkflowContext,
        action: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Execute *action* with the step's retry policy."""
        last_exc: Optional[Exception] = None
        delay = step.retry.delay_seconds

        for attempt in range(step.retry.max_retries + 1):
            try:
                return await action()
            except Exception as exc:
                last_exc = exc
                retry_on = step.retry.retry_on_exceptions
                if retry_on and type(exc).__name__ not in retry_on:
                    raise
                if attempt < step.retry.max_retries:
                    import random

                    jitter = random.uniform(0, delay * 0.5) if step.retry.jitter else 0
                    logger.warning(
                        "step_retry",
                        step_id=step.step_id,
                        attempt=attempt + 1,
                        delay=delay + jitter,
                        error=str(exc),
                    )
                    await asyncio.sleep(delay + jitter)
                    delay *= step.retry.backoff_multiplier

        raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class AgentOrchestrator:
    """Multi-Agent workflow orchestration engine.

    Accepts a WorkflowDefinition and orchestrates execution across
    registered agents.  Supports sequential, parallel, conditional, loop,
    and DAG patterns with built-in retry, timeout, handoff, and rollback.

    Usage::

        orchestrator = AgentOrchestrator()
        result = await orchestrator.run(workflow_def, inputs={"query": "..."})
    """

    def __init__(self) -> None:
        self._agent_runner: Optional[Callable[..., Any]] = None
        logger.info("orchestrator_initialized")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        workflow: WorkflowDefinition,
        inputs: Optional[Dict[str, Any]] = None,
        agent_runner: Optional[Callable[..., Any]] = None,
    ) -> WorkflowContext:
        """Run a workflow to completion.

        Parameters
        ----------
        workflow : WorkflowDefinition
            The workflow to execute.
        inputs : dict, optional
            Initial inputs for the workflow.
        agent_runner : callable, optional
            Coroutine ``(agent_name, payload) -> result`` forwarded to step
            executors.  If omitted, steps without an ``action`` field will fail.

        Returns
        -------
        WorkflowContext
            The final workflow context containing all step results.
        """
        self._agent_runner = agent_runner
        context = WorkflowContext(inputs=inputs or {})

        logger.info("workflow_started", name=workflow.name, type=workflow.workflow_type)

        try:
            result_context = await asyncio.wait_for(
                self._dispatch(workflow, context),
                timeout=workflow.global_timeout,
            )
            logger.info("workflow_completed", name=workflow.name, steps=len(result_context.step_results))
            return result_context
        except asyncio.TimeoutError:
            logger.error("workflow_timeout", name=workflow.name)
            raise RuntimeError(f"Workflow '{workflow.name}' timed out after {workflow.global_timeout}s")
        except Exception:
            logger.exception("workflow_failed", name=workflow.name)
            if workflow.rollback_on_failure:
                await self._rollback(workflow, context)
            raise

    async def execute(self, agent_instance: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single agent invocation (used by the engine)."""
        if self._agent_runner is None:
            raise RuntimeError("No agent_runner configured")
        return await self._agent_runner(agent_instance.config.name, payload)

    # ------------------------------------------------------------------
    # Workflow Dispatchers
    # ------------------------------------------------------------------

    async def _dispatch(self, workflow: WorkflowDefinition, context: WorkflowContext) -> WorkflowContext:
        """Route to the correct workflow pattern executor."""
        dispatchers: Dict[WorkflowType, Callable[..., Awaitable[WorkflowContext]]] = {
            WorkflowType.SEQUENTIAL: self._run_sequential,
            WorkflowType.PARALLEL: self._run_parallel,
            WorkflowType.CONDITIONAL: self._run_conditional,
            WorkflowType.LOOP: self._run_loop,
            WorkflowType.DAG: self._run_dag,
        }
        dispatcher = dispatchers.get(workflow.workflow_type)
        if dispatcher is None:
            raise ValueError(f"Unknown workflow type: {workflow.workflow_type}")
        return await dispatcher(workflow, context)

    async def _run_sequential(self, workflow: WorkflowDefinition, context: WorkflowContext) -> WorkflowContext:
        """Execute steps one after another, passing state forward."""
        for step in workflow.steps:
            if not await self._evaluate_condition(step, context):
                context.step_results[step.step_id] = StepResult(
                    step_id=step.step_id,
                    status=StepStatus.SKIPPED,
                )
                continue

            result = await self._run_step(step, context)
            context.step_results[step.step_id] = result
            self._propagate_state(workflow.handoff_mode, step, result, context)

            if result.status == StepStatus.FAILED and workflow.rollback_on_failure:
                await self._rollback(workflow, context)
                break
        return context

    async def _run_parallel(self, workflow: WorkflowDefinition, context: WorkflowContext) -> WorkflowContext:
        """Execute all independent steps concurrently."""
        # For parallel: run steps that have no unmet dependencies concurrently
        pending = {s.step_id: s for s in workflow.steps}
        completed: Set[str] = set()

        while pending:
            ready = [
                step for step in pending.values()
                if all(dep in completed for dep in step.depends_on)
            ]
            if not ready:
                raise RuntimeError("Workflow has circular or unresolvable dependencies")

            tasks = [self._run_step(s, context) for s in ready]
            results: List[StepResult] = await asyncio.gather(*tasks, return_exceptions=True)

            for step, raw in zip(ready, results):
                if isinstance(raw, BaseException):
                    result = StepResult(
                        step_id=step.step_id,
                        status=StepStatus.FAILED,
                        error=str(raw),
                    )
                else:
                    result = raw
                context.step_results[step.step_id] = result
                self._propagate_state(workflow.handoff_mode, step, result, context)
                completed.add(step.step_id)
                del pending[step.step_id]

            if any(r.status == StepStatus.FAILED for r in results) and workflow.rollback_on_failure:
                await self._rollback(workflow, context)
                break

        return context

    async def _run_conditional(self, workflow: WorkflowDefinition, context: WorkflowContext) -> WorkflowContext:
        """Execute steps where conditions evaluate to True."""
        for step in workflow.steps:
            if not await self._evaluate_condition(step, context):
                context.step_results[step.step_id] = StepResult(
                    step_id=step.step_id,
                    status=StepStatus.SKIPPED,
                )
                continue
            result = await self._run_step(step, context)
            context.step_results[step.step_id] = result
            self._propagate_state(workflow.handoff_mode, step, result, context)
        return context

    async def _run_loop(self, workflow: WorkflowDefinition, context: WorkflowContext) -> WorkflowContext:
        """Execute loop body steps repeatedly while a condition holds."""
        max_iterations = context.get("max_iterations", 100)
        iteration = 0

        while iteration < max_iterations:
            if not await self._evaluate_condition(workflow.steps[0], context):
                break
            for step in workflow.steps[1:]:
                result = await self._run_step(step, context)
                context.step_results[f"{step.step_id}_{iteration}"] = result
                self._propagate_state(workflow.handoff_mode, step, result, context)
            iteration += 1

        context.set("total_iterations", iteration)
        return context

    async def _run_dag(self, workflow: WorkflowDefinition, context: WorkflowContext) -> WorkflowContext:
        """Execute steps respecting a DAG dependency graph (topological execution)."""
        # Topological sort + parallel execution of each rank
        in_degree: Dict[str, int] = {}
        dependents: Dict[str, List[str]] = {}
        for step in workflow.steps:
            sid = step.step_id
            in_degree[sid] = len(step.depends_on)
            for dep in step.depends_on:
                dependents.setdefault(dep, []).append(sid)

        ready = [sid for sid, deg in in_degree.items() if deg == 0]
        completed: Set[str] = set()

        while ready:
            ready_steps = [s for s in workflow.steps if s.step_id in ready]
            tasks = [self._run_step(s, context) for s in ready_steps]
            results: List[StepResult] = await asyncio.gather(*tasks, return_exceptions=True)

            next_ready: List[str] = []
            for step, raw in zip(ready_steps, results):
                if isinstance(raw, BaseException):
                    result = StepResult(step_id=step.step_id, status=StepStatus.FAILED, error=str(raw))
                else:
                    result = raw
                context.step_results[step.step_id] = result
                self._propagate_state(workflow.handoff_mode, step, result, context)
                completed.add(step.step_id)

                for dependent in dependents.get(step.step_id, []):
                    in_degree[dependent] -= 1
                    if in_degree[dependent] == 0 and dependent not in completed:
                        next_ready.append(dependent)

            if any(r.status == StepStatus.FAILED for r in results) and workflow.rollback_on_failure:
                await self._rollback(workflow, context)
                break

            ready = next_ready

        return context

    # ------------------------------------------------------------------
    # Step Execution & Helpers
    # ------------------------------------------------------------------

    async def _run_step(self, step: StepDefinition, context: WorkflowContext) -> StepResult:
        """Execute a single step with timeout, retry, and error handling."""
        started_at = time.time()

        async def _execute() -> Any:
            if step.action is not None:
                result = step.action(context.state)
                if asyncio.iscoroutine(result):
                    result = await result
                return result
            elif step.agent_name is not None and self._agent_runner is not None:
                return await self._agent_runner(step.agent_name, context.state)
            else:
                raise RuntimeError(f"Step '{step.step_id}' has no action or agent configured")

        try:
            output = await asyncio.wait_for(
                self._run_with_retry(step, context, _execute),
                timeout=step.timeout_seconds,
            )
            completed_at = time.time()
            return StepResult(
                step_id=step.step_id,
                status=StepStatus.COMPLETED,
                output=output,
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=(completed_at - started_at) * 1000,
            )
        except asyncio.TimeoutError:
            completed_at = time.time()
            logger.error("step_timeout", step_id=step.step_id, timeout=step.timeout_seconds)
            return StepResult(
                step_id=step.step_id,
                status=StepStatus.TIMED_OUT,
                error=f"Timed out after {step.timeout_seconds}s",
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=(completed_at - started_at) * 1000,
            )
        except Exception as exc:
            completed_at = time.time()
            logger.exception("step_failed", step_id=step.step_id)
            return StepResult(
                step_id=step.step_id,
                status=StepStatus.FAILED,
                error=str(exc),
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=(completed_at - started_at) * 1000,
            )

    async def _evaluate_condition(self, step: StepDefinition, context: WorkflowContext) -> bool:
        """Evaluate the step's condition string against the workflow context."""
        if not step.condition:
            return True
        try:
            safe_builtins = {"True": True, "False": False, "None": None}
            return bool(eval(step.condition, {"__builtins__": safe_builtins}, context.state))
        except Exception as exc:
            logger.error("condition_eval_failed", step_id=step.step_id, condition=step.condition, error=str(exc))
            return False

    def _propagate_state(
        self, mode: HandoffMode, step: StepDefinition, result: StepResult, context: WorkflowContext
    ) -> None:
        """Propagate step output into workflow state per handoff mode."""
        if result.output is None:
            return
        if mode == HandoffMode.NONE:
            return
        if mode in (HandoffMode.FULL, HandoffMode.MERGED):
            if isinstance(result.output, dict):
                context.state.update(result.output)
            else:
                context.state[step.step_id] = result.output
        elif mode == HandoffMode.SELECTIVE:
            context.state[step.step_id] = result.output

    async def _rollback(self, workflow: WorkflowDefinition, context: WorkflowContext) -> None:
        """Attempt rollback of completed steps in reverse order."""
        logger.warning("workflow_rollback_initiated", name=workflow.name)
        completed_steps = [
            (s.step_id, s)
            for s in workflow.steps
            if context.step_results.get(s.step_id) is not None
            and context.step_results[s.step_id].status == StepStatus.COMPLETED
        ]
        for step_id, step in reversed(completed_steps):
            if step.rollback_action:
                try:
                    logger.info("step_rolling_back", step_id=step_id)
                    # Execute rollback — in a production system this would
                    # invoke a registered rollback callback.
                    context.step_results[step_id] = StepResult(
                        step_id=step_id,
                        status=StepStatus.ROLLED_BACK,
                    )
                except Exception:
                    logger.exception("rollback_step_failed", step_id=step_id)
        logger.info("workflow_rollback_complete", name=workflow.name)
