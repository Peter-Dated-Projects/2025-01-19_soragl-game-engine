"""3D physics: Rapier (https://rapier.rs) stepped at a fixed rate, plus what it leaves out.

Bodies, shapes, joints and collision layers are Rapier's own builders, used directly:

    import rapier3d as rp
    from soragl.physics3d import World

    world = World()
    ball = world.add(rp.RigidBody.dynamic().translation((0, 5, 0)), rp.Collider.ball(0.5))
    world.advance(state.delta_time)  # once per frame
    mesh_instance.model = world.matrix(ball)

Imports nothing from the engine loop, so it runs in tests and servers without a window.
"""

try:
    import rapier3d  # noqa: F401
except ImportError as error:
    raise ImportError(
        'soragl.physics3d needs Rapier: uv add "soragl[physics3d]"'
    ) from error

from soragl.physics3d.character import Character
from soragl.physics3d.cloth import Cloth
from soragl.physics3d.water import Water
from soragl.physics3d.world import Hit, World

__all__ = ["Character", "Cloth", "Hit", "Water", "World"]
