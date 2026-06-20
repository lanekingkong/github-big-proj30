"""MCP Unified Gateway — Model Context Protocol compatibility layer.

Provides a unified entry point for multi-backend Agent access, supporting
request routing, load balancing, protocol translation, rate limiting,
and circuit breaking.  Compatible with the Model Context Protocol (MCP)
specification for interoperability.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Domain Models
# ---------------------------------------------------------------------------


class BackendType(str, Enum):
    """Supported agent backend types."""

    LANGCHAIN = "langchain"
    OPENAI = "openai"
    CLAUDE = "claude"
    CREWAI = "crewai"
    AUTOGEN = "autogen"
    CUSTOM = "custom"


class CircuitState(str, Enum):
    """Circuit breaker states for the resilience pattern."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class RouteStrategy(str, Enum):
    """Load-balancing strategies."""

    ROUND_ROBIN = "round_robin"
    LEAST_CONNECTIONS = "least_connections"
    RANDOM = "random"
    WEIGHTED = "weighted"


class RateLimitPolicy(BaseModel):
    """Rate limiting configuration."""

    requests_per_second: int = Field(default=100, gt=0)
    burst_size: int = Field(default=200, gt=0)
    enabled: bool = Field(default=True)


class CircuitBreakerConfig(BaseModel):
    """Circuit breaker configuration."""

    failure_threshold: int = Field(default=5, gt=0)
    recovery_timeout: float = Field(default=30.0, gt=0.0)
    half_open_max_requests: int = Field(default=3, gt=0)
    enabled: bool = Field(default=True)


class BackendConfig(BaseModel):
    """Configuration for a registered backend."""

    name: str = Field(..., min_length=1)
    backend_type: BackendType
    endpoint: str = Field(..., min_length=1)
    weight: int = Field(default=1, ge=1)
    max_concurrent: int = Field(default=10, ge=1)
    headers: Dict[str, str] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    health_check_path: str = Field(default="/health")


class GatewayRequest(BaseModel):
    """Normalised incoming request to the gateway."""

    request_id: str = Field(default_factory=lambda: f"req_{int(time.time() * 1000)}")
    agent_id: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)
    headers: Dict[str, str] = Field(default_factory=dict)
    timeout: float = Field(default=30.0, gt=0.0)
    preferred_backend: Optional[str] = None


class GatewayResponse(BaseModel):
    """Normalised response from the gateway."""

    request_id: str
    backend: str
    status_code: int = 200
    payload: Dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------


class CircuitBreaker:
    """Per-backend circuit breaker with three states: closed, open, half-open."""

    def __init__(self, config: CircuitBreakerConfig) -> None:
        self.config = config
        self.state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._half_open_counter = 0
        self._lock = asyncio.Lock()

    async def before_request(self) -> bool:
        """Check if a request can be forwarded.

        Returns True if the request should proceed.
        """
        if not self.config.enabled:
            return True

        async with self._lock:
            if self.state == CircuitState.CLOSED:
                return True

            if self.state == CircuitState.OPEN:
                elapsed = time.time() - self._last_failure_time
                if elapsed >= self.config.recovery_timeout:
                    self.state = CircuitState.HALF_OPEN
                    self._half_open_counter = 0
                    logger.info("circuit_half_open")
                    return True
                return False

            if self.state == CircuitState.HALF_OPEN:
                if self._half_open_counter < self.config.half_open_max_requests:
                    self._half_open_counter += 1
                    return True
                return False

        return True

    async def on_success(self) -> None:
        """Report a successful request."""
        async with self._lock:
            if self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.CLOSED
                self._failure_count = 0
                logger.info("circuit_closed")

    async def on_failure(self) -> None:
        """Report a failed request."""
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()
            if (
                self.state == CircuitState.CLOSED
                and self._failure_count >= self.config.failure_threshold
            ):
                self.state = CircuitState.OPEN
                logger.warning("circuit_opened", failures=self._failure_count)
            elif self.state == CircuitState.HALF_OPEN:
                self.state = CircuitState.OPEN
                logger.warning("circuit_reopened")


# ---------------------------------------------------------------------------
# Rate Limiter
# ---------------------------------------------------------------------------


class TokenBucket:
    """Token bucket rate limiter implementation."""

    def __init__(self, rate: float, burst: int) -> None:
        self.rate = rate
        self.burst = burst
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> bool:
        """Try to acquire a token.  Returns False if rate-limited."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
            self._last_refill = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False


# ---------------------------------------------------------------------------
# Gateway
# ---------------------------------------------------------------------------


class MCPGateway:
    """Unified MCP-compatible gateway for multi-backend agent routing.

    Features
    --------
    - Protocol translation between MCP and backend-specific formats
    - Load balancing (round-robin / least-connections / random / weighted)
    - Rate limiting with token-bucket algorithm
    - Circuit breaking per backend
    - Health checks
    - Request/response interception hooks
    """

    def __init__(
        self,
        route_strategy: RouteStrategy = RouteStrategy.ROUND_ROBIN,
        rate_limit: Optional[RateLimitPolicy] = None,
        circuit_config: Optional[CircuitBreakerConfig] = None,
    ) -> None:
        self.route_strategy = route_strategy
        self.rate_limit = rate_limit or RateLimitPolicy()
        self.circuit_config = circuit_config or CircuitBreakerConfig()

        # Runtime state
        self._backends: Dict[str, BackendConfig] = {}
        self._circuits: Dict[str, CircuitBreaker] = {}
        self._buckets: Dict[str, TokenBucket] = {}
        self._connections: Dict[str, int] = {}
        self._rr_index = 0

        # Hooks
        self._pre_routing_hooks: List[Callable[..., Any]] = []
        self._post_routing_hooks: List[Callable[..., Any]] = []
        self._running = False

        self._lock = asyncio.Lock()
        logger.info("gateway_initialized", strategy=route_strategy.value)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the gateway and begin health checks."""
        self._running = True
        logger.info("gateway_started", backends=len(self._backends))

    async def stop(self) -> None:
        """Stop the gateway gracefully."""
        self._running = False
        logger.info("gateway_stopped")

    # ------------------------------------------------------------------
    # Backend Management
    # ------------------------------------------------------------------

    async def register_backend(self, config: BackendConfig) -> None:
        """Register a new backend for routing."""
        async with self._lock:
            self._backends[config.name] = config
            self._circuits[config.name] = CircuitBreaker(self.circuit_config)
            self._buckets[config.name] = TokenBucket(
                self.rate_limit.requests_per_second, self.rate_limit.burst_size
            )
            self._connections[config.name] = 0
        logger.info("backend_registered", name=config.name, type=config.backend_type.value)

    async def deregister_backend(self, name: str) -> None:
        """Remove a backend from the routing pool."""
        async with self._lock:
            self._backends.pop(name, None)
            self._circuits.pop(name, None)
            self._buckets.pop(name, None)
            self._connections.pop(name, None)
        logger.info("backend_deregistered", name=name)

    async def list_backends(self) -> List[Dict[str, Any]]:
        """Return a summary of all registered backends."""
        result = []
        for name, cfg in self._backends.items():
            result.append({
                "name": name,
                "type": cfg.backend_type.value,
                "endpoint": cfg.endpoint,
                "weight": cfg.weight,
                "connections": self._connections.get(name, 0),
                "circuit_state": self._circuits[name].state.value if name in self._circuits else "unknown",
            })
        return result

    # ------------------------------------------------------------------
    # Request Handling
    # ------------------------------------------------------------------

    async def route(self, request: GatewayRequest) -> GatewayResponse:
        """Route an incoming request to the best available backend.

        Parameters
        ----------
        request : GatewayRequest
            Normalised request.

        Returns
        -------
        GatewayResponse
            The backend's response wrapped in a normalised envelope.
        """
        start = time.monotonic()

        # Run pre-routing hooks
        for hook in self._pre_routing_hooks:
            try:
                result = hook(request)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.exception("pre_routing_hook_failed")

        # Select backend
        backend_name = await self._select_backend(request)
        if backend_name is None:
            return GatewayResponse(
                request_id=request.request_id,
                backend="",
                status_code=503,
                error="No available backend",
                latency_ms=(time.monotonic() - start) * 1000,
            )

        backend = self._backends[backend_name]

        # Rate limit check
        if self.rate_limit.enabled:
            bucket = self._buckets[backend_name]
            if not await bucket.acquire():
                logger.warning("rate_limited", backend=backend_name)
                return GatewayResponse(
                    request_id=request.request_id,
                    backend=backend_name,
                    status_code=429,
                    error="Rate limit exceeded",
                    latency_ms=(time.monotonic() - start) * 1000,
                )

        # Circuit breaker check
        circuit = self._circuits[backend_name]
        if not await circuit.before_request():
            logger.warning("circuit_open", backend=backend_name)
            # Try another backend if possible
            return await self._route_fallback(request, start, excluded={backend_name})

        # Forward request
        try:
            self._connections[backend_name] += 1
            response = await self._forward(backend, request)
            await circuit.on_success()
        except Exception as exc:
            await circuit.on_failure()
            logger.error("backend_request_failed", backend=backend_name, error=str(exc))
            response = GatewayResponse(
                request_id=request.request_id,
                backend=backend_name,
                status_code=502,
                error=str(exc),
                latency_ms=(time.monotonic() - start) * 1000,
            )
        finally:
            self._connections[backend_name] = max(0, self._connections[backend_name] - 1)

        # Run post-routing hooks
        for hook in self._post_routing_hooks:
            try:
                result = hook(request, response)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.exception("post_routing_hook_failed")

        return response

    # ------------------------------------------------------------------
    # Routing Strategy
    # ------------------------------------------------------------------

    async def _select_backend(self, request: GatewayRequest) -> Optional[str]:
        """Select the best backend based on the configured strategy."""
        # Honour explicit preference
        if request.preferred_backend and request.preferred_backend in self._backends:
            return request.preferred_backend

        available = [
            name
            for name, cfg in self._backends.items()
            if cfg.max_concurrent > self._connections.get(name, 0)
        ]
        if not available:
            return None

        strategies: Dict[RouteStrategy, Callable[[List[str]], Optional[str]]] = {
            RouteStrategy.ROUND_ROBIN: self._pick_round_robin,
            RouteStrategy.LEAST_CONNECTIONS: self._pick_least_connections,
            RouteStrategy.RANDOM: self._pick_random,
            RouteStrategy.WEIGHTED: self._pick_weighted,
        }
        picker = strategies.get(self.route_strategy, self._pick_round_robin)
        return picker(available)

    def _pick_round_robin(self, available: List[str]) -> str:
        self._rr_index = (self._rr_index + 1) % len(available)
        return available[self._rr_index]

    def _pick_least_connections(self, available: List[str]) -> str:
        return min(available, key=lambda n: self._connections.get(n, 0))

    def _pick_random(self, available: List[str]) -> str:
        import random
        return random.choice(available)

    def _pick_weighted(self, available: List[str]) -> str:
        import random

        total = sum(self._backends[n].weight for n in available)
        r = random.uniform(0, total)
        cumulative = 0.0
        for name in available:
            cumulative += self._backends[name].weight
            if r <= cumulative:
                return name
        return available[-1]

    # ------------------------------------------------------------------
    # Request Forwarding & Fallback
    # ------------------------------------------------------------------

    async def _forward(self, backend: BackendConfig, request: GatewayRequest) -> GatewayResponse:
        """Forward a request to a backend and translate the response.

        In a full implementation this would actually make HTTP calls.
        For the current skeleton it provides the protocol contract.
        """
        # Protocol translation — convert GatewayRequest to backend-native format
        native_payload = self._translate_request(backend.backend_type, request)

        # Simulated async call (replace with actual httpx call in production)
        import httpx

        async with httpx.AsyncClient(timeout=request.timeout) as client:
            resp = await client.post(
                backend.endpoint,
                json={"payload": native_payload},
                headers=backend.headers,
            )
            resp.raise_for_status()
            data = resp.json()

        # Translate response back to normalised format
        return self._translate_response(backend.backend_type, request, data)

    async def _route_fallback(
        self, request: GatewayRequest, start_time: float, excluded: Set[str]
    ) -> GatewayResponse:
        """Attempt to route to an alternative backend after primary failure."""
        fallback_candidates = [
            name for name in self._backends if name not in excluded
        ]
        if not fallback_candidates:
            return GatewayResponse(
                request_id=request.request_id,
                backend="",
                status_code=503,
                error="All backends unavailable",
                latency_ms=(time.monotonic() - start_time) * 1000,
            )

        backend_name = fallback_candidates[0]
        backend = self._backends[backend_name]
        try:
            return await self._forward(backend, request)
        except Exception as exc:
            return GatewayResponse(
                request_id=request.request_id,
                backend=backend_name,
                status_code=502,
                error=str(exc),
                latency_ms=(time.monotonic() - start_time) * 1000,
            )

    # ------------------------------------------------------------------
    # Protocol Translation
    # ------------------------------------------------------------------

    def _translate_request(self, backend_type: BackendType, request: GatewayRequest) -> Dict[str, Any]:
        """Translate a normalised request into a backend-specific format."""
        translators: Dict[BackendType, Callable[[GatewayRequest], Dict[str, Any]]] = {
            BackendType.OPENAI: lambda r: {
                "model": r.agent_id or "gpt-4",
                "messages": [{"role": "user", "content": str(r.payload.get("input", ""))}],
            },
            BackendType.LANGCHAIN: lambda r: r.payload,
            BackendType.CLAUDE: lambda r: {
                "model": r.agent_id or "claude-3-opus",
                "messages": [{"role": "user", "content": r.payload.get("input", "")}],
            },
            BackendType.CREWAI: lambda r: r.payload,
            BackendType.AUTOGEN: lambda r: r.payload,
            BackendType.CUSTOM: lambda r: r.payload,
        }
        translator = translators.get(backend_type, lambda r: r.payload)
        return translator(request)

    def _translate_response(
        self, backend_type: BackendType, request: GatewayRequest, raw: Dict[str, Any]
    ) -> GatewayResponse:
        """Translate a backend response into a normalised GatewayResponse."""
        # Generic translation — specialised per backend in production
        return GatewayResponse(
            request_id=request.request_id,
            backend=request.preferred_backend or "",
            status_code=200,
            payload=raw,
        )

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------

    def add_pre_routing_hook(self, hook: Callable[[GatewayRequest], Any]) -> None:
        """Register a hook invoked before routing decisions."""
        self._pre_routing_hooks.append(hook)

    def add_post_routing_hook(self, hook: Callable[[GatewayRequest, GatewayResponse], Any]) -> None:
        """Register a hook invoked after a response is received."""
        self._post_routing_hooks.append(hook)

    # ------------------------------------------------------------------
    # Health Check
    # ------------------------------------------------------------------

    async def health_check(self) -> Dict[str, Any]:
        """Run a health check against all registered backends."""
        results: Dict[str, bool] = {}
        for name, cfg in self._backends.items():
            try:
                import httpx

                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(f"{cfg.endpoint}{cfg.health_check_path}")
                    results[name] = resp.status_code == 200
            except Exception:
                results[name] = False
        return {"backends": results, "circuit_states": {name: c.state.value for name, c in self._circuits.items()}}
