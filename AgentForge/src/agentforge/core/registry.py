"""Agent & Skill Registry — central type and instance registration.

The registry serves as the single source of truth for all agent types,
skill definitions, and runtime agent instances.  It supports semantic
versioning, dependency resolution, and automatic discovery of plugins.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import inspect
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type, Union

import structlog
from packaging.version import Version, InvalidVersion
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class SkillCategory(str, Enum):
    """Taxonomy of supported skill categories."""

    TOOL = "tool"
    WORKFLOW = "workflow"
    KNOWLEDGE = "knowledge"
    SECURITY = "security"
    OBSERVABILITY = "observability"
    CUSTOM = "custom"


class VersionConstraint(BaseModel):
    """Semantic version constraint for dependency resolution."""

    name: str = Field(..., min_length=1)
    min_version: Optional[str] = None
    max_version: Optional[str] = None
    exact_version: Optional[str] = None

    def match(self, version_str: str) -> bool:
        """Check whether *version_str* satisfies this constraint."""
        try:
            ver = Version(version_str)
        except InvalidVersion:
            return False
        if self.exact_version is not None and ver != Version(self.exact_version):
            return False
        if self.min_version is not None and ver < Version(self.min_version):
            return False
        if self.max_version is not None and ver >= Version(self.max_version):
            return False
        return True


class AgentTypeDef(BaseModel):
    """Definition of a registered agent type."""

    type_name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(default="")
    version: str = Field(default="1.0.0")
    author: str = Field(default="")
    tags: List[str] = Field(default_factory=list)
    config_schema: Dict[str, Any] = Field(default_factory=dict)
    entrypoint: Optional[str] = None  # dotted path to callable / class
    dependencies: List[VersionConstraint] = Field(default_factory=list)
    registered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SkillDef(BaseModel):
    """Definition of a registered skill."""

    name: str = Field(..., min_length=1, max_length=128)
    version: str = Field(default="1.0.0")
    description: str = Field(default="")
    category: SkillCategory = SkillCategory.CUSTOM
    author: str = Field(default="")
    tags: List[str] = Field(default_factory=list)
    entrypoint: Optional[str] = None
    dependencies: List[VersionConstraint] = Field(default_factory=list)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    registered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass
class AgentRegistry:
    """Central registry for agent types, skills, and instances.

    Supports three registries:

    - **Agent types**: definitions of known agent archetypes (e.g. "llm", "tool-user").
    - **Skills**: reusable capabilities that agents can load at runtime.
    - **Instances**: live agent instances tracked by the engine.

    The registry is thread-safe and uses asyncio locks internally when
    running in an event-loop context.
    """

    _agent_types: Dict[str, AgentTypeDef] = field(default_factory=dict)
    _skills: Dict[str, Dict[str, SkillDef]] = field(default_factory=dict)
    _instances: Dict[str, Any] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _entrypoint_cache: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Agent Types
    # ------------------------------------------------------------------

    async def register_type(self, type_def: AgentTypeDef) -> AgentTypeDef:
        """Register a new agent type.

        Raises ValueError if the type name is already registered.
        """
        async with self._lock:
            if type_def.type_name in self._agent_types:
                raise ValueError(f"Agent type '{type_def.type_name}' is already registered")
            self._agent_types[type_def.type_name] = type_def
        logger.info("agent_type_registered", type=type_def.type_name, version=type_def.version)
        return type_def

    async def deregister_type(self, type_name: str) -> None:
        """Remove a previously registered agent type."""
        async with self._lock:
            self._agent_types.pop(type_name, None)
        logger.info("agent_type_deregistered", type=type_name)

    async def get_type(self, type_name: str) -> Optional[AgentTypeDef]:
        """Retrieve an agent type definition by name."""
        return self._agent_types.get(type_name)

    async def list_types(self) -> List[str]:
        """Return a list of all registered agent type names."""
        return list(self._agent_types.keys())

    async def search_types(self, tags: Optional[List[str]] = None, keyword: str = "") -> List[AgentTypeDef]:
        """Search agent types by tags and/or keyword."""
        results = list(self._agent_types.values())
        if tags:
            results = [t for t in results if any(tag in t.tags for tag in tags)]
        if keyword:
            kw_lower = keyword.lower()
            results = [t for t in results if kw_lower in t.description.lower() or kw_lower in t.type_name.lower()]
        return results

    # ------------------------------------------------------------------
    # Skills
    # ------------------------------------------------------------------

    async def register_skill(self, skill: SkillDef) -> SkillDef:
        """Register a skill definition.

        Multiple versions of the same skill name may be registered.
        """
        async with self._lock:
            versions = self._skills.setdefault(skill.name, {})
            if skill.version in versions:
                raise ValueError(f"Skill '{skill.name}' v{skill.version} is already registered")
            versions[skill.version] = skill
        logger.info("skill_registered", name=skill.name, version=skill.version)
        return skill

    async def deregister_skill(self, name: str, version: Optional[str] = None) -> None:
        """Remove a skill (or a specific version of a skill)."""
        async with self._lock:
            if version is not None:
                versions = self._skills.get(name, {})
                versions.pop(version, None)
                if not versions:
                    self._skills.pop(name, None)
            else:
                self._skills.pop(name, None)
        logger.info("skill_deregistered", name=name, version=version)

    async def get_skill(self, name: str, version: Optional[str] = None) -> Optional[SkillDef]:
        """Retrieve a skill definition.

        If *version* is omitted, returns the latest version.
        """
        versions = self._skills.get(name)
        if not versions:
            return None
        if version:
            return versions.get(version)
        # Return the latest version (simple string sort works for semver-like)
        latest = sorted(versions.keys(), key=lambda v: Version(v))[-1]
        return versions[latest]

    async def list_skills(self, category: Optional[SkillCategory] = None) -> List[SkillDef]:
        """List all registered skills, optionally filtered by category."""
        all_skills: List[SkillDef] = []
        for versions in self._skills.values():
            all_skills.extend(versions.values())
        if category:
            return [s for s in all_skills if s.category == category]
        return all_skills

    async def resolve_dependencies(self, skill: SkillDef) -> Tuple[List[SkillDef], List[str]]:
        """Resolve all transitive dependencies for a skill.

        Returns (resolved_skills, missing_dependencies).
        """
        resolved: List[SkillDef] = []
        missing: List[str] = []
        visited: Set[Tuple[str, str]] = set()

        async def _resolve(s: SkillDef) -> None:
            for dep in s.dependencies:
                key = (dep.name, str(dep.exact_version or dep.min_version or ""))
                if key in visited:
                    continue
                visited.add(key)
                dep_skill = await self.get_skill(dep.name)
                if dep_skill is None:
                    missing.append(f"{dep.name} (any)")
                    continue
                if not dep.match(dep_skill.version):
                    missing.append(f"{dep.name} ({dep_skill.version} does not match constraint)")
                    continue
                resolved.append(dep_skill)
                await _resolve(dep_skill)

        await _resolve(skill)
        return resolved, missing

    # ------------------------------------------------------------------
    # Instances
    # ------------------------------------------------------------------

    async def register_instance(self, name: str, instance: Any) -> None:
        """Register a live agent instance."""
        async with self._lock:
            self._instances[name] = instance
        logger.debug("instance_registered", name=name)

    async def deregister_instance(self, name: str) -> None:
        """Remove a live agent instance."""
        async with self._lock:
            self._instances.pop(name, None)
        logger.debug("instance_deregistered", name=name)

    async def get_instance(self, name: str) -> Optional[Any]:
        """Retrieve a live agent instance by name."""
        return self._instances.get(name)

    async def list_instances(self) -> List[str]:
        """Return the names of all live instances."""
        return list(self._instances.keys())

    # ------------------------------------------------------------------
    # Auto-discovery
    # ------------------------------------------------------------------

    async def discover_plugins(self, namespace: str = "agentforge") -> int:
        """Discover agent types and skills via Python entry points.

        Scans ``entry_points`` for the given *namespace* and loads
        registered agent types and skills automatically.

        Returns the number of discovered plugins.
        """
        count = 0
        try:
            entry_points = importlib.metadata.entry_points()
            for ep in entry_points.select(group=namespace):
                try:
                    obj = ep.load()
                    if isinstance(obj, dict):
                        # Plugin can expose both types and skills
                        for atype in obj.get("agent_types", []):
                            await self.register_type(AgentTypeDef(**atype))
                            count += 1
                        for skill_data in obj.get("skills", []):
                            await self.register_skill(SkillDef(**skill_data))
                            count += 1
                    elif isinstance(obj, AgentTypeDef):
                        await self.register_type(obj)
                        count += 1
                    elif isinstance(obj, SkillDef):
                        await self.register_skill(obj)
                        count += 1
                except Exception:
                    logger.exception("plugin_load_failed", entry_point=ep.name)
        except Exception:
            logger.exception("discovery_failed", namespace=namespace)
        logger.info("discovery_complete", namespace=namespace, count=count)
        return count

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    async def stats(self) -> Dict[str, int]:
        """Return registry statistics."""
        total_skill_versions = sum(len(v) for v in self._skills.values())
        return {
            "agent_types": len(self._agent_types),
            "skills": len(self._skills),
            "skill_versions": total_skill_versions,
            "instances": len(self._instances),
        }
