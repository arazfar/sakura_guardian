"""Pure JSON validation and graph extraction; no filesystem or SQLite code."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .graph import EdgeKey, Graph, Node


class ExtractionError(ValueError):
    """A brief is malformed or conflicts with an existing typed identity."""


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=500)

    @field_validator("id", "name")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class ProjectBrief(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    project: Entity
    owner: Entity


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def parse_brief(filename: str, payload: bytes) -> ProjectBrief:
    try:
        text = payload.decode("utf-8")
        raw = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
        return ProjectBrief.model_validate(raw)
    except (UnicodeDecodeError, ValueError, ValidationError) as exc:
        raise ExtractionError(f"Invalid project brief: {filename}") from exc


def extract_graph(files: Iterable[tuple[str, bytes]]) -> Graph:
    """Extract and merge all briefs, raising before any database is opened."""

    graph = Graph()
    for filename, payload in files:
        brief = parse_brief(filename, payload)
        project = Node(
            type="Project", id=brief.project.id, name=brief.project.name
        )
        owner = Node(type="Person", id=brief.owner.id, name=brief.owner.name)

        for node in (project, owner):
            existing = graph.nodes.get(node.key)
            if existing is not None and existing.name != node.name:
                raise ExtractionError(
                    f"Conflicting names for {node.type} ID {node.id}"
                )
            graph.nodes[node.key] = node

        edge: EdgeKey = (
            project.type,
            project.id,
            "OWNED_BY",
            owner.type,
            owner.id,
        )
        graph.edges.setdefault(edge, set()).add(filename)
    return graph
