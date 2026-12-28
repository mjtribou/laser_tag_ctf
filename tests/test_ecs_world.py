"""Queries are remembered, but never for longer than they are right."""
from game.ecs.components import Health, Position
from game.ecs.world import World


def test_queries_follow_every_change():
    world = World()
    one, two = world.create_entity(), world.create_entity()
    first = Position(x=1.0)
    world.add_component(one, first)
    assert list(world.query(Position)) == [(one, (first,))] and not world.query(Position, Health)
    other, health = Position(x=2.0), Health()
    world.add_component(one, other)  # in place of the first
    world.add_component(two, Position(x=3.0))
    world.add_component(two, health)
    assert [comps[0].x for _, comps in world.query(Position)] == [2.0, 3.0]
    assert world.query(Position, Health)[0][1][1] is health
    world.remove_component(two, Health)
    assert not world.query(Position, Health)
    world.remove_entity(one)
    assert [entity for entity, _ in world.query(Position)] == [two]
