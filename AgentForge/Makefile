.PHONY: install install-dev test lint format build clean docker-build docker-run docker-up docker-down

# Python configuration
PYTHON := python
PIP := pip
PYTEST := pytest
RUFF := ruff
MYPY := mypy

# Directories
SRC_DIR := src
TESTS_DIR := tests
BUILD_DIR := dist
DOCKER_IMAGE := agentforge
DOCKER_TAG := latest

# Default target
.DEFAULT_GOAL := help

help:
	@echo "AgentForge Makefile"
	@echo "==================="
	@echo "install       - Install package in development mode"
	@echo "install-dev   - Install with development dependencies"
	@echo "test          - Run the test suite"
	@echo "test-cov      - Run tests with coverage report"
	@echo "lint          - Run linting (ruff + mypy)"
	@echo "format        - Auto-format code with ruff"
	@echo "build         - Build distribution packages"
	@echo "clean         - Remove build artifacts and cache"
	@echo "docker-build  - Build Docker image"
	@echo "docker-run    - Run Docker container"
	@echo "docker-up     - Start all services via docker-compose"
	@echo "docker-down   - Stop all services via docker-compose"

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev]"

test:
	$(PYTEST) $(TESTS_DIR) -v

test-cov:
	$(PYTEST) $(TESTS_DIR) -v --cov=agentforge --cov-report=html --cov-report=term-missing

lint:
	$(RUFF) check $(SRC_DIR) $(TESTS_DIR)
	$(MYPY) $(SRC_DIR)

format:
	$(RUFF) check --fix $(SRC_DIR) $(TESTS_DIR)
	$(RUFF) format $(SRC_DIR) $(TESTS_DIR)

build:
	$(PYTHON) -m build

clean:
	@echo "Cleaning build artifacts..."
	@rm -rf $(BUILD_DIR) *.egg-info .eggs build
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "Clean complete."

docker-build:
	docker build -t $(DOCKER_IMAGE):$(DOCKER_TAG) -f docker/Dockerfile .

docker-run:
	docker run -p 8000:8000 -p 9090:9090 $(DOCKER_IMAGE):$(DOCKER_TAG)

docker-up:
	docker-compose -f docker/docker-compose.yml up -d

docker-down:
	docker-compose -f docker/docker-compose.yml down
