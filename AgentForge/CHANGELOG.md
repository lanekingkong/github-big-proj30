# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-06-19

### Added
- Initial project skeleton for AgentForge Enterprise AI Agent Governance Platform.
- Core engine module (`agentforge.core`) with Agent lifecycle management, registry, orchestrator,
  MCP gateway, scheduler, and sandbox.
- Observability module (`agentforge.observability`) with OpenTelemetry tracing, Prometheus
  monitoring, real-time dashboard, token cost governance, and multi-channel alerting.
- Security module (`agentforge.security`) with Skill scanner, agent firewall, audit logging,
  and RBAC policy engine.
- Knowledge module (`agentforge.knowledge`) with NetworkX-based knowledge graph engine,
  graph builder, pre-indexer, and hybrid retriever.
- Marketplace module (`agentforge.marketplace`) with Skill store, verifier, and publisher.
- Adapter module (`agentforge.adapters`) for LangChain, OpenAI, Claude, CrewAI, and AutoGen.
- REST API (`agentforge.api`) with FastAPI server, middleware, and route modules.
- CLI (`agentforge.cli`) with Typer-based command-line interface.
- Comprehensive test suite with pytest fixtures and per-module test files.
- Example configurations for basic agent, multi-agent workflow, and skill definition.
- Full documentation suite: 5W1H architecture doc, system architecture, API reference,
  contributing guide, user guide, and bilingual README.
- Docker multi-stage build and docker-compose with Redis, PostgreSQL, Jaeger, and Prometheus.
- Project configuration: pyproject.toml, Makefile, .gitignore, MIT license.
