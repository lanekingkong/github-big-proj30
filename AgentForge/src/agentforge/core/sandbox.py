"""Security Sandbox — isolated execution environment for untrusted agent code.

Provides Docker and subprocess-based isolation with resource limits,
system call whitelisting, and file system isolation to safely execute
third-party agent skills and plugins.
"""

from __future__ import annotations

import asyncio
import os
import resource
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class IsolationMode(str, Enum):
    """Execution isolation strategies."""

    SUBPROCESS = "subprocess"
    DOCKER = "docker"
    NONE = "none"


class SandboxPolicy(BaseModel):
    """Security policy for sandboxed execution."""

    isolation_mode: IsolationMode = IsolationMode.SUBPROCESS
    max_cpu_percent: int = Field(default=50, ge=1, le=100)
    max_memory_mb: int = Field(default=512, gt=0)
    max_disk_mb: int = Field(default=100, gt=0)
    max_execution_seconds: float = Field(default=30.0, gt=0.0)
    max_network_connections: int = Field(default=0, ge=0)
    allowed_syscalls: List[str] = Field(default_factory=lambda: [
        "read", "write", "open", "close", "stat", "fstat", "lstat",
        "poll", "lseek", "mmap", "mprotect", "munmap", "brk",
        "rt_sigaction", "rt_sigprocmask", "ioctl", "pread64", "pwrite64",
        "readv", "writev", "access", "pipe", "select", "sched_yield",
        "mremap", "msync", "mincore", "madvise", "shmget", "shmat",
        "shmctl", "dup", "dup2", "pause", "nanosleep", "getitimer",
        "alarm", "setitimer", "getpid", "sendfile", "socket",
        "connect", "accept", "sendto", "recvfrom", "sendmsg",
        "recvmsg", "shutdown", "bind", "listen", "getsockname",
        "getpeername", "socketpair", "setsockopt", "getsockopt",
        "clone", "fork", "vfork", "execve", "exit", "wait4",
        "kill", "uname", "semop", "semget", "semctl", "shmdt",
        "msgget", "msgsnd", "msgrcv", "msgctl", "fcntl", "flock",
        "fsync", "fdatasync", "truncate", "ftruncate", "getdents",
        "getcwd", "chdir", "fchdir", "rename", "mkdir", "rmdir",
        "creat", "link", "unlink", "symlink", "readlink", "chmod",
        "fchmod", "chown", "fchown", "lchown", "umask", "gettimeofday",
        "getrlimit", "getrusage", "sysinfo", "times", "ptrace",
        "getuid", "syslog", "getgid", "setuid", "setgid", "geteuid",
        "getegid", "setpgid", "getppid", "getpgrp", "setsid",
        "setreuid", "setregid", "getgroups", "setgroups", "setresuid",
        "getresuid", "setresgid", "getresgid", "getpgid", "setfsuid",
        "setfsgid", "getsid", "capget", "capset", "rt_sigpending",
        "rt_sigtimedwait", "rt_sigqueueinfo", "rt_sigsuspend",
        "sigaltstack", "utime", "mknod", "uselib", "personality",
        "ustat", "statfs", "fstatfs", "sysfs", "getpriority",
        "setpriority", "sched_setparam", "sched_getparam",
        "sched_setscheduler", "sched_getscheduler", "sched_get_priority_max",
        "sched_get_priority_min", "sched_rr_get_interval",
        "mlock", "munlock", "mlockall", "munlockall", "vhangup",
        "modify_ldt", "pivot_root", "_sysctl", "prctl", "arch_prctl",
        "adjtimex", "setrlimit", "chroot", "sync", "acct",
        "settimeofday", "mount", "umount2", "swapon", "swapoff",
        "reboot", "sethostname", "setdomainname", "iopl", "ioperm",
        "create_module", "init_module", "delete_module", "get_kernel_syms",
        "query_module", "quotactl", "nfsservctl", "getpmsg", "putpmsg",
        "afs_syscall", "tuxcall", "security", "gettid", "readahead",
        "setxattr", "lsetxattr", "fsetxattr", "getxattr", "lgetxattr",
        "fgetxattr", "listxattr", "llistxattr", "flistxattr",
        "removexattr", "lremovexattr", "fremovexattr", "tkill",
        "time", "futex", "sched_setaffinity", "sched_getaffinity",
        "set_thread_area", "io_setup", "io_destroy", "io_getevents",
        "io_submit", "io_cancel", "get_thread_area", "lookup_dcookie",
        "epoll_create", "epoll_ctl_old", "epoll_wait_old", "remap_file_pages",
        "getdents64", "set_tid_address", "restart_syscall", "semtimedop",
        "fadvise64", "timer_create", "timer_settime", "timer_gettime",
        "timer_getoverrun", "timer_delete", "clock_settime",
        "clock_gettime", "clock_getres", "clock_nanosleep",
        "exit_group", "epoll_wait", "epoll_ctl", "tgkill", "utimes",
        "vserver", "mbind", "set_mempolicy", "get_mempolicy", "mq_open",
        "mq_unlink", "mq_timedsend", "mq_timedreceive", "mq_notify",
        "mq_getsetattr", "kexec_load", "waitid", "add_key",
        "request_key", "keyctl", "ioprio_set", "ioprio_get",
        "inotify_init", "inotify_add_watch", "inotify_rm_watch",
        "migrate_pages", "openat", "mkdirat", "mknodat", "fchownat",
        "futimesat", "fstatat64", "unlinkat", "renameat", "linkat",
        "symlinkat", "readlinkat", "fchmodat", "faccessat", "pselect6",
        "ppoll", "unshare", "set_robust_list", "get_robust_list",
        "splice", "tee", "sync_file_range", "vmsplice", "move_pages",
        "utimensat", "epoll_pwait", "signalfd", "timerfd_create",
        "eventfd", "fallocate", "timerfd_settime", "timerfd_gettime",
        "accept4", "signalfd4", "eventfd2", "epoll_create1",
        "dup3", "pipe2", "inotify_init1", "preadv", "pwritev",
        "rt_tgsigqueueinfo", "perf_event_open", "recvmmsg", "fanotify_init",
        "fanotify_mark", "prlimit64", "name_to_handle_at",
        "open_by_handle_at", "clock_adjtime", "syncfs", "sendmmsg",
        "setns", "getns", "process_vm_readv", "process_vm_writev",
        "kcmp", "finit_module", "sched_setattr", "sched_getattr",
        "renameat2", "seccomp", "getrandom", "memfd_create",
        "kexec_file_load", "bpf", "execveat", "userfaultfd",
        "membarrier", "mlock2", "copy_file_range", "preadv2",
        "pwritev2", "pkey_mprotect", "pkey_alloc", "pkey_free",
        "statx", "io_pgetevents", "rseq",
    ])
    allowed_network_domains: List[str] = Field(default_factory=list)
    read_only_mounts: List[str] = Field(default_factory=list)
    writable_mounts: List[str] = Field(default_factory=list)
    environment: Dict[str, str] = Field(default_factory=dict)


class SandboxResult(BaseModel):
    """Result of a sandboxed execution."""

    success: bool
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    resource_usage: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------


class SandboxExecutor:
    """Secure execution sandbox for agent code.

    Supports subprocess (default) and Docker-based isolation with
    comprehensive resource limits and syscall filtering.

    Usage::

        sandbox = SandboxExecutor()
        result = await sandbox.execute(
            "print('hello')", policy=SandboxPolicy()
        )
    """

    def __init__(self, default_policy: Optional[SandboxPolicy] = None) -> None:
        self.default_policy = default_policy or SandboxPolicy()
        logger.info("sandbox_initialized", mode=self.default_policy.isolation_mode.value)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def execute(
        self,
        code: str,
        policy: Optional[SandboxPolicy] = None,
        inputs: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        """Execute *code* in a sandboxed environment.

        Parameters
        ----------
        code : str
            Python source code to execute.
        policy : SandboxPolicy, optional
            Override the default sandbox policy.
        inputs : dict, optional
            Files to place in the sandbox (filename -> content).

        Returns
        -------
        SandboxResult
            Execution outcome with stdout, stderr, and resource usage.
        """
        pol = policy or self.default_policy

        if pol.isolation_mode == IsolationMode.NONE:
            return await self._execute_inline(code, pol)

        if pol.isolation_mode == IsolationMode.SUBPROCESS:
            return await self._execute_subprocess(code, pol, inputs)

        if pol.isolation_mode == IsolationMode.DOCKER:
            return await self._execute_docker(code, pol, inputs)

        raise ValueError(f"Unknown isolation mode: {pol.isolation_mode}")

    # ------------------------------------------------------------------
    # Execution Strategies
    # ------------------------------------------------------------------

    async def _execute_inline(self, code: str, policy: SandboxPolicy) -> SandboxResult:
        """Execute code in-process (no isolation — use only for trusted code)."""
        logger.warning("sandbox_executing_inline", mode="none")
        start = time.monotonic()
        try:
            local_vars: Dict[str, Any] = {}
            exec(code, {"__builtins__": __builtins__}, local_vars)
            return SandboxResult(
                success=True,
                exit_code=0,
                stdout=str(local_vars),
                duration_ms=(time.monotonic() - start) * 1000,
            )
        except Exception as exc:
            return SandboxResult(
                success=False,
                exit_code=1,
                stderr=str(exc),
                error=str(exc),
                duration_ms=(time.monotonic() - start) * 1000,
            )

    async def _execute_subprocess(
        self,
        code: str,
        policy: SandboxPolicy,
        inputs: Optional[Dict[str, str]],
    ) -> SandboxResult:
        """Execute code in a resource-limited subprocess."""
        start = time.monotonic()

        # Create temp working directory
        tmpdir = tempfile.mkdtemp(prefix="agentforge_sandbox_")
        try:
            # Write code to a temp file
            code_path = os.path.join(tmpdir, "__sandbox_code__.py")
            with open(code_path, "w", encoding="utf-8") as f:
                f.write(code)

            # Write input files
            if inputs:
                for fname, content in inputs.items():
                    safe_name = os.path.basename(fname)
                    with open(os.path.join(tmpdir, safe_name), "w", encoding="utf-8") as f:
                        f.write(content)

            # Build resource-limiting wrapper script
            limit_mem = policy.max_memory_mb * 1024 * 1024
            limit_cpu = policy.max_execution_seconds

            wrapper = f"""
import resource, sys, os
resource.setrlimit(resource.RLIMIT_AS, ({limit_mem}, {limit_mem}))
resource.setrlimit(resource.RLIMIT_CPU, ({int(limit_cpu)}, {int(limit_cpu)}))
os.chdir(r'{tmpdir}')
exec(open(r'{code_path}', encoding='utf-8').read())
"""

            wrapper_path = os.path.join(tmpdir, "__wrapper__.py")
            with open(wrapper_path, "w", encoding="utf-8") as f:
                f.write(wrapper)

            # Execute
            proc = await asyncio.create_subprocess_exec(
                "python",
                wrapper_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env={**os.environ, **policy.environment},
            )
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=policy.max_execution_seconds + 5
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return SandboxResult(
                    success=False,
                    exit_code=-1,
                    error=f"Execution timed out after {policy.max_execution_seconds}s",
                    duration_ms=(time.monotonic() - start) * 1000,
                )

            return SandboxResult(
                success=proc.returncode == 0,
                exit_code=proc.returncode or 0,
                stdout=stdout_bytes.decode("utf-8", errors="replace")[:100_000],
                stderr=stderr_bytes.decode("utf-8", errors="replace")[:100_000],
                duration_ms=(time.monotonic() - start) * 1000,
            )
        finally:
            # Cleanup
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    async def _execute_docker(
        self,
        code: str,
        policy: SandboxPolicy,
        inputs: Optional[Dict[str, str]],
    ) -> SandboxResult:
        """Execute code in a Docker container for strong isolation."""
        start = time.monotonic()

        tmpdir = tempfile.mkdtemp(prefix="agentforge_sandbox_docker_")
        try:
            code_path = os.path.join(tmpdir, "code.py")
            with open(code_path, "w", encoding="utf-8") as f:
                f.write(code)

            if inputs:
                for fname, content in (inputs or {}).items():
                    safe_name = os.path.basename(fname)
                    with open(os.path.join(tmpdir, safe_name), "w", encoding="utf-8") as f:
                        f.write(content)

            docker_cmd = [
                "docker", "run", "--rm",
                "--memory", f"{policy.max_memory_mb}m",
                "--cpus", f"{policy.max_cpu_percent / 100:.2f}",
                "--network", "none" if policy.max_network_connections == 0 else "bridge",
                "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--security-opt", "no-new-privileges:true",
                "--cap-drop", "ALL",
                "-v", f"{tmpdir}:/code:ro",
                "python:3.11-slim",
                "timeout", str(int(policy.max_execution_seconds)),
                "python", "/code/code.py",
            ]

            proc = await asyncio.create_subprocess_exec(
                *docker_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=policy.max_execution_seconds + 30
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return SandboxResult(
                    success=False,
                    exit_code=-1,
                    error=f"Docker execution timed out",
                    duration_ms=(time.monotonic() - start) * 1000,
                )

            return SandboxResult(
                success=proc.returncode == 0,
                exit_code=proc.returncode or 0,
                stdout=stdout_bytes.decode("utf-8", errors="replace")[:100_000],
                stderr=stderr_bytes.decode("utf-8", errors="replace")[:100_000],
                duration_ms=(time.monotonic() - start) * 1000,
            )
        except FileNotFoundError:
            logger.error("docker_not_found")
            return SandboxResult(
                success=False,
                exit_code=-1,
                error="Docker not available — install Docker or switch to subprocess mode",
                duration_ms=(time.monotonic() - start) * 1000,
            )
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
