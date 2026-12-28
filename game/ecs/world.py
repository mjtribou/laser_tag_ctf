"""Lightweight ECS world implementation."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Type, TypeVar

T = TypeVar("T")


class World:
    """Minimal entity-component storage with typed queries."""

    def __init__(self) -> None:
        self._next_entity_id: int = 1
        self._components: Dict[Type[Any], Dict[int, Any]] = defaultdict(dict)
        self._entity_components: Dict[int, set[Type[Any]]] = defaultdict(set)
        self._having: Dict[Tuple[Type[Any], ...], Tuple[int, ...]] = {}  # answers of entities_with, until something changes
        self._found: Dict[Tuple[Type[Any], ...], List[Tuple[int, Tuple[Any, ...]]]] = {}  # and of query

    def create_entity(self) -> int:
        eid = self._next_entity_id
        self._next_entity_id += 1
        self._entity_components[eid]  # seed entry
        return eid

    def remove_entity(self, entity: int) -> None:
        self._having.clear()
        self._found.clear()
        types = self._entity_components.pop(entity, set())
        for comp_type in types:
            self._components[comp_type].pop(entity, None)

    def add_component(self, entity: int, component: Any) -> None:
        comp_type = type(component)
        self._components[comp_type][entity] = component
        self._found.clear()
        if comp_type not in self._entity_components[entity]:
            self._having.clear()
        self._entity_components[entity].add(comp_type)

    def remove_component(self, entity: int, comp_type: Type[T]) -> None:
        self._having.clear()
        self._found.clear()
        if entity in self._components.get(comp_type, {}):
            del self._components[comp_type][entity]
        if entity in self._entity_components:
            self._entity_components[entity].discard(comp_type)

    def get_component(self, entity: int, comp_type: Type[T]) -> Optional[T]:
        return self._components.get(comp_type, {}).get(entity)

    def has_component(self, entity: int, comp_type: Type[Any]) -> bool:
        return comp_type in self._entity_components.get(entity, set())

    def entities_with(self, *comp_types: Type[Any]) -> Iterable[int]:
        found = self._having.get(comp_types)
        if found is None:
            required = set(comp_types)
            found = tuple(e for e, types in self._entity_components.items() if required.issubset(types))
            self._having[comp_types] = found
        return found

    def query(self, *comp_types: Type[T]) -> Sequence[Tuple[int, Tuple[Any, ...]]]:
        found = self._found.get(comp_types)
        if found is None:
            found = [(entity, tuple(self._components[ct][entity] for ct in comp_types)) for entity in self.entities_with(*comp_types)]
            self._found[comp_types] = found
        return found

    def components_of_type(self, comp_type: Type[T]) -> Dict[int, T]:
        return self._components.get(comp_type, {})


class System:
    """Base class for systems run by the server loop."""

    def __init__(self, world: World) -> None:
        self.world = world

    # Systems may override either phase depending on their needs.
    def update(self, dt: float) -> None:  # pre-physics
        pass

    def late_update(self, dt: float) -> None:  # post-physics
        pass

