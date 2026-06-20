"""AgentForge Core Engine — AI Agent lifecycle management.

Manages the full lifecycle of AI Agents: creation, registration, startup,
shutdown, and destruction. Integrates with the AgentRegistry, AgentOrchestrator,
MCPGateway, TaskScheduler, and SandboxExecutor to provide a unified governance
layer for enterprise multi-agent deployments.

Architecture
------------
The engine uses asyncio-based concurrency throughout, enabling hot-reload
of agent configurations without service interruption. All state mutations are
audited and traceable via the observability layer.

Key Features
------------
- Async lifecycle management (create / start / stop / destroy)
- Hot-reload agent configurations from YAML/JSON
- Integration with all core subsystems via dependency injection
- Graceful shutdown with timeout and resource cleanup
- Structured logging via structlog
"""

from __future__ import annotations

import asyncio
import importlib
import signal
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set, Type

import structlog
from pydantic import BaseModel, Field, ValidationError

from agentforge.core.registry import AgentRegistry
from agentforge.core.orchestrator import AgentOrchestrator
from agentforge.core.gateway import MCPGateway
from agentforge.core.scheduler import TaskScheduler
from agentforge.core.sandbox import SandboxExecutor

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain Models
# ---------------------------------------------------------------------------


class AgentStatus(str, Enum):
    """Represents the current lifecycle state of an agent."""

    CREATED = "created"
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"
    DESTROYED = "destroyed"


class AgentConfig(BaseModel):
    """Configuration model for a single agent instance."""

    name: str = Field(..., min_length=1, max_length=128)
    agent_type: str = Field(..., min_length=1, max_length=64)
    version: str = Field(default="1.0.0")
    description: str = Field(default="")
    model: str = Field(default="gpt-4")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, gt=0)
    system_prompt: str = Field(default="")
    tools: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    sandbox: bool = Field(default=False)
    timeout_seconds: int = Field(default=300, gt=0)
    retry_count: int = Field(default=3, ge=0)
    env: Dict[str, str] = Field(default_factory=dict)


class AgentInstance:
    """Runtime representation of a managed agent."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.status = AgentStatus.CREATED
        self.started_at: Optional[float] = None
        self.stopped_at: Optional[float] = None
        self.error_message: Optional[str] = None
        self.metrics: Dict[str, Any] = {}
        self._tasks: Set[asyncio.Task[Any]] = set()
        self._handlers: Dict[str, Callable[..., Any]] = {}

    @property
    def uptime_seconds(self) -> float:
        """Return the current uptime in seconds, or 0 if not running."""
        if self.started_at is None:
            return 0.0
        if self.status == AgentStatus.RUNNING:
            return time.time() - self.started_at
        if self.stopped_at is not None:
            return self.stopped_at - self.started_at
        return 0.0

    def register_handler(self, event: str, handler: Callable[..., Any]) -> None:
        """Register an event handler callback."""
        self._handlers[event] = handler

    async def emit_event(self, event: str, **kwargs: Any) -> None:
        """Emit an event to registered handlers."""
        handler = self._handlers.get(event)
        if handler is not None:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(self, **kwargs)
                else:
                    handler(self, **kwargs)
            except Exception:
                logger.exception("agent_event_handler_failed", agent=self.config.name, event=event)


# ---------------------------------------------------------------------------
# Engine Configuration
# ---------------------------------------------------------------------------


class EngineConfig(BaseModel):
    """Global engine configuration."""

    hot_reload: bool = Field(default=True)
    hot_reload_interval: float = Field(default=5.0, gt=0.0)
    graceful_shutdown_timeout: float = Field(default=30.0, gt=0.0)
    max_concurrent_agents: int = Field(default=100, gt=0)
    agent_configs_dir: str = Field(default="./agent_configs")
    enable_sandbox: bool = Field(default=False)
    enable_gateway: bool = Field(default=True)
    enable_scheduler: bool = Field(default=False)
    log_level: str = Field(default="INFO")


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class AgentForgeEngine:
    """Central engine coordinating all AgentForge subsystems.

    Serves as the primary entry point for application code.  Manages agent
    instances through their full lifecycle, delegates orchestration requests
    to the AgentOrchestrator, and wires together the security, observability,
    and knowledge subsystems.

    Usage::

        engine = AgentForgeEngine(config=EngineConfig())
        await engine.start()
        agent = await engine.create_agent(AgentConfig(name="assistant", agent_type="llm"))
        result = await engine.run_agent("assistant", {"input": "Hello!"})
        await engine.stop()
    """

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config = config or EngineConfig()
        self.registry = AgentRegistry()
        self.orchestrator = AgentOrchestrator()
        self.gateway: Optional[MCPGateway] = None
        self.scheduler: Optional[TaskScheduler] = None
        self.sandbox: Optional[SandboxExecutor] = None

        # Runtime state
        self._agents: Dict[str, AgentInstance] = {}
        self._running = False
        self._shutdown_event = asyncio.Event()
        self._hot_reload_task: Optional[asyncio.Task[Any]] = None
        self._shutdown_callbacks: List[Callable[[], Any]] = []

        logger.info("engine_initialized", hot_reload=self.config.hot_reload)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the engine and all configured subsystems.

        This method is idempotent — calling it multiple times on an already
        running engine is a no-op.
        """
        if self._running:
            logger.warning("engine_already_running")
            return

        logger.info("engine_starting")
        self._running = True
        self._shutdown_event.clear()

        # Initialise subsystems
        if self.config.enable_gateway:
            self.gateway = MCPGateway()
            await self.gateway.start()

        if self.config.enable_scheduler:
            self.scheduler = TaskScheduler()
            await self.scheduler.start()

        if self.config.enable_sandbox:
            self.sandbox = SandboxExecutor()

        # Start hot-reload watcher
        if self.config.hot_reload:
            self._hot_reload_task = asyncio.create_task(self._hot_reload_loop())

        # Auto-load agents from config directory
        await self._load_agents_from_disk()

        logger.info("engine_started", agents_loaded=len(self._agents))

    async def stop(self) -> None:
        """Gracefully stop the engine and all managed agents."""
        if not self._running:
            return

        logger.info("engine_stopping", agent_count=len(self._agents))
        self._shutdown_event.set()

        # Stop all managed agents
        stop_tasks = []
        for name in list(self._agents.keys()):
            stop_tasks.append(self.stop_agent(name))
        if stop_tasks:
            await asyncio.gather(*stop_tasks, return_exceptions=True)

        # Cancel hot-reload watcher
        if self._hot_reload_task is not None:
            self._hot_reload_task.cancel()
            try:
                await self._hot_reload_task
            except asyncio.CancelledError:
                pass

        # Stop subsystems in reverse order
        if self.scheduler is not None:
            await self.scheduler.stop()

        if self.gateway is not None:
            await self.gateway.stop()

        # Invoke shutdown callbacks
        for cb in self._shutdown_callbacks:
            try:
                cb_result = cb()
                if asyncio.iscoroutine(cb_result):
                    await cb_result
            except Exception:
                logger.exception("shutdown_callback_failed")

        self._running = False
        logger.info("engine_stopped")

    def on_shutdown(self, callback: Callable[[], Any]) -> None:
        """Register a callback to be invoked during engine shutdown."""
        self._shutdown_callbacks.append(callback)

    # ------------------------------------------------------------------
    # Agent Lifecycle
    # ------------------------------------------------------------------

    async def create_agent(self, config: AgentConfig) -> AgentInstance:
        """Create and register a new agent instance.

        Parameters
        ----------
        config : AgentConfig
            Fully-validated agent configuration.

        Returns
        -------
        AgentInstance
            The newly created agent instance.

        Raises
        ------
        ValueError
            If an agent with the same name is already registered or the
            maximum concurrent agent limit has been reached.
        """
        if config.name in self._agents:
            raise ValueError(f"Agent '{config.name}' is already registered")

        if len(self._agents) >= self.config.max_concurrent_agents:
            raise ValueError(
                f"Max concurrent agents ({self.config.max_concurrent_agents}) reached"
            )

        # Validate agent type is registered
        agent_types = await self.registry.list_types()
        if config.agent_type not in agent_types:
            logger.warning(
                "agent_type_not_registered",
                agent_type=config.agent_type,
                available=list(agent_types),
            )

        instance = AgentInstance(config)
        self._agents[config.name] = instance
        await self.registry.register_instance(config.name, instance)

        logger.info("agent_created", name=config.name, type=config.agent_type)
        return instance

    async def start_agent(self, name: str) -> AgentInstance:
        """Start a previously created agent.

        Parameters
        ----------
        name : str
            The name of the agent to start.

        Returns
        -------
        AgentInstance
            The started agent instance.

        Raises
        ------
        KeyError
            If no agent with the given name exists.
        """
        instance = self._get_agent(name)
        if instance.status == AgentStatus.RUNNING:
            return instance

        instance.status = AgentStatus.INITIALIZING
        logger.info("agent_initializing", name=name)

        try:
            # Run any pre-start hooks
            await instance.emit_event("before_start")

            instance.started_at = time.time()
            instance.status = AgentStatus.RUNNING

            await instance.emit_event("after_start")
            logger.info("agent_started", name=name, uptime=0.0)
        except Exception as exc:
            instance.status = AgentStatus.ERROR
            instance.error_message = str(exc)
            logger.exception("agent_start_failed", name=name, error=str(exc))
            raise

        return instance

    async def stop_agent(self, name: str, force: bool = False) -> AgentInstance:
        """Stop a running agent.

        Parameters
        ----------
        name : str
            The name of the agent to stop.
        force : bool
            If True, bypass graceful shutdown and force-terminate.

        Returns
        -------
        AgentInstance
            The stopped agent instance.
        """
        instance = self._get_agent(name)
        if instance.status in (AgentStatus.STOPPED, AgentStatus.STOPPING, AgentStatus.DESTROYED):
            return instance

        previous_status = instance.status
        instance.status = AgentStatus.STOPPING
        logger.info("agent_stopping", name=name, force=force)

        try:
            await instance.emit_event("before_stop")

            if not force:
                # Give the agent time to finish in-flight work
                await asyncio.wait_for(
                    self._wait_for_agent_idle(instance),
                    timeout=self.config.graceful_shutdown_timeout,
                )
        except asyncio.TimeoutError:
            logger.warning("agent_stop_timeout", name=name)
        except Exception:
            logger.exception("agent_stop_error", name=name)

        instance.stopped_at = time.time()
        instance.status = AgentStatus.STOPPED

        await instance.emit_event("after_stop")
        logger.info("agent_stopped", name=name, uptime=instance.uptime_seconds)
        return instance

    async def destroy_agent(self, name: str) -> None:
        """Permanently remove an agent, stopping it first if necessary.

        Parameters
        ----------
        name : str
            The name of the agent to destroy.
        """
        instance = self._get_agent(name)

        if instance.status == AgentStatus.RUNNING:
            await self.stop_agent(name, force=True)

        await instance.emit_event("before_destroy")
        await self.registry.deregister_instance(name)
        del self._agents[name]
        instance.status = AgentStatus.DESTROYED

        logger.info("agent_destroyed", name=name)

    async def run_agent(self, name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a request against a running agent.

        Parameters
        ----------
        name : str
            The agent name.
        payload : dict
            The request payload forwarded to the agent.

        Returns
        -------
        dict
            The agent's response payload.
        """
        instance = self._get_agent(name)
        if instance.status != AgentStatus.RUNNING:
            raise RuntimeError(f"Agent '{name}' is not running (status={instance.status})")

        logger.debug("agent_run", name=name)
        return await self.orchestrator.execute(instance, payload)

    async def get_agent_status(self, name: str) -> Dict[str, Any]:
        """Return detailed status information for an agent."""
        instance = self._get_agent(name)
        return {
            "name": instance.config.name,
            "type": instance.config.agent_type,
            "status": instance.status.value,
            "uptime_seconds": instance.uptime_seconds,
            "started_at": instance.started_at,
            "stopped_at": instance.stopped_at,
            "error_message": instance.error_message,
            "metrics": instance.metrics,
        }

    async def list_agents(self) -> List[Dict[str, Any]]:
        """Return a summary list of all managed agents."""
        return [await self.get_agent_status(name) for name in self._agents]

    # ------------------------------------------------------------------
    # Hot Reload
    # ------------------------------------------------------------------

    async def _hot_reload_loop(self) -> None:
        """Background coroutine that watches for config changes."""
        config_dir = Path(self.config.agent_configs_dir)
        last_mtimes: Dict[str, float] = {}

        while not self._shutdown_event.is_set():
            try:
                if config_dir.exists():
                    for cfg_file in config_dir.glob("*.yaml"):
                        mtime = cfg_file.stat().st_mtime
                        key = cfg_file.name
                        if key in last_mtimes and mtime > last_mtimes[key]:
                            logger.info("hot_reload_detected", file=cfg_file.name)
                            await self._reload_agent_config(cfg_file)
                        last_mtimes[key] = mtime
            except Exception:
                logger.exception("hot_reload_error")

            await asyncio.sleep(self.config.hot_reload_interval)

    async def _reload_agent_config(self, path: Path) -> None:
        """Reload a single agent configuration file."""
        import yaml

        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            config = AgentConfig(**data)
            if config.name in self._agents:
                await self.stop_agent(config.name)
                await self.destroy_agent(config.name)
            await self.create_agent(config)
            await self.start_agent(config.name)
            logger.info("agent_reloaded", name=config.name)
        except (ValidationError, yaml.YAMLError) as exc:
            logger.error("hot_reload_config_invalid", file=str(path), error=str(exc))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_agent(self, name: str) -> AgentInstance:
        """Retrieve agent by name, raising KeyError if not found."""
        if name not in self._agents:
            raise KeyError(f"Agent '{name}' not found")
        return self._agents[name]

    async def _load_agents_from_disk(self) -> None:
        """Auto-load agent configurations from the config directory."""
        config_dir = Path(self.config.agent_configs_dir)
        if not config_dir.exists():
            return

        import yaml

        for cfg_file in sorted(config_dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
                config = AgentConfig(**data)
                instance = AgentInstance(config)
                self._agents[config.name] = instance
                await self.registry.register_instance(config.name, instance)
                logger.info("agent_loaded_from_disk", name=config.name, file=str(cfg_file))
            except Exception:
                logger.exception("agent_load_failed", file=str(cfg_file))

    async def _wait_for_agent_idle(self, instance: AgentInstance) -> None:
        """Wait until all agent tasks have completed."""
        if instance._tasks:
            done, pending = await asyncio.wait(
                instance._tasks, timeout=self.config.graceful_shutdown_timeout
            )
            for task in pending:
                task.cancel()

    # ------------------------------------------------------------------
    # Context Manager Support
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "AgentForgeEngine":
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.stop()


# ---------------------------------------------------------------------------
# Top-level convenience
# ---------------------------------------------------------------------------


@asynccontextmanager
async def create_engine(config: Optional[EngineConfig] = None) -> AsyncIterator[AgentForgeEngine]:
    """Context-managed engine factory.

    Usage::

        async with create_engine() as engine:
            await engine.create_agent(...)
    """
    engine = AgentForgeEngine(config)
    try:
        await engine.start()
        yield engine
    finally:
        await engine.stop()
