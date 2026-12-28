"""A walking figure: slides along walls, climbs steps, rides platforms, pushes things."""

import math

import rapier3d as rp
from pyglm import glm

from soragl.physics3d.world import Hit, World

SKIN = (
    0.02  # metres kept between the character and what it touches, as the solver needs
)


class Character:
    """Moves by collide-and-slide, not by forces, so it goes exactly where it's told.

    Call `move` once per physics step (from `world.before_step`). Gravity and jumping are
    the caller's: put them in the velocity's y. `body` is a kinematic body that follows
    along, so other bodies bump into the character; draw with `world.matrix(body)`.
    """

    def __init__(
        self,
        world: World,
        feet,
        radius: float = 0.3,
        height: float = 1.8,
        step_height: float = 0.4,  # ledges this high are walked up, and down
        max_slope: float = 45.0,  # degrees; steeper ground is a wall, and slides you off
        mass: float = 80.0,  # how hard it shoves what it walks into
    ):
        self.world = world
        self.step_height = step_height
        self.mass = mass
        self.velocity = glm.vec3()  # what the last move managed, without the platform's
        self.grounded = False
        self.ground: rp.ColliderHandle | None = None
        self._middle = glm.vec3(0, height / 2 + SKIN, 0)
        # not a capsule: its round bottom perches on the edge of a step and slips off
        self._shape = rp.SharedShape.cylinder(height / 2, radius)
        self._flat_enough = math.cos(math.radians(max_slope)) - 1e-3
        # Rapier's own autostep climbs ledges well over its limit, so _step_up does it
        self._control = rp.KinematicCharacterController(
            offset=SKIN / 2,
            autostep=None,
            snap_to_ground=None,
            max_slope_climb_angle=math.radians(max_slope),
            min_slope_slide_angle=math.radians(max_slope),
        )
        self._centre = glm.vec3(feet) + self._middle
        self.body = world.add(
            rp.RigidBody.kinematic_position_based().translation(self._centre),
            rp.Collider.new(self._shape),
        )
        self._others = rp.QueryFilter(exclude_rigid_body=self.body).exclude_sensors()

    @property
    def feet(self) -> glm.vec3:
        return self._centre - self._middle

    def move(self, velocity, dt: float) -> None:
        velocity = glm.vec3(velocity)
        start = glm.vec3(self._centre)
        platform = self._platform_velocity()
        # going down, _find_ground keeps it on the platform
        motion = (velocity + platform * (1, platform.y > 0, 1)) * dt
        hits: list = []
        self._centre += self._slide(start, motion, hits)
        steep = any(abs(hit.hit.normal1.y) < self._flat_enough for hit in hits)
        if self.grounded and steep:
            self._step_up(start, motion)
        self._find_ground(velocity.y)
        self._shove(start, hits, dt)
        self.velocity = (self._centre - start) / dt - platform
        self.world.body(self.body).set_next_kinematic_translation(self._centre)

    def _slide(self, start: glm.vec3, motion: glm.vec3, hits: list) -> glm.vec3:
        world, rapier = self.world, self.world.rapier
        moved = self._control.move_shape(
            world.clock.step, rapier.rigid_bodies, rapier.colliders, world.queries,
            self._shape, rp.Isometry3(start), motion, self._others, hits.append,
        )  # fmt: skip
        return glm.vec3(*moved.translation)

    def _step_up(self, start: glm.vec3, motion: glm.vec3) -> None:
        """Something steep is in the way: if it's a low enough ledge, stand on it."""
        flat = glm.vec3(motion.x, 0, motion.z)
        wanted = glm.length(flat)
        if glm.length((self._centre - start).xz) > wanted - 1e-4:
            return  # it only brushed past
        # up, forward, and back down; far enough forward to clear the gap to the ledge
        lift = self._room(start, self.step_height + SKIN)
        ahead = start + glm.vec3(0, lift, 0)
        ahead += self._slide(ahead, flat / wanted * max(wanted, 4 * SKIN), [])
        ground = self._sweep(ahead, -lift)
        if not self._walkable(ground):
            return
        ahead.y -= ground.distance - SKIN
        if SKIN / 2 < ahead.y - start.y <= self.step_height + 1e-3:
            self._centre = ahead

    def _find_ground(self, rising: float) -> None:
        """Stand on what's underfoot, following it down steps and slopes."""
        reach = self.step_height if self.grounded else 0.0
        self.grounded, self.ground = False, None
        if rising > 0:
            return
        ground = self._sweep(self._centre, -reach - 2 * SKIN)
        drop = ground.distance - SKIN if ground else 0.0
        if not self._walkable(ground):
            # is there floor under the middle? Wedged against a steep slope, the sweep
            # meets that first; and within a millimetre of the centre of a huge box,
            # Rapier's shape casts can miss (rays don't)
            depth = self._middle.y + SKIN
            ground = self.world.raycast(self._centre, (0, -1, 0), depth, self._others)
            drop = ground.distance - self._middle.y if ground else 0.0
        if self._walkable(ground):
            self.grounded, self.ground = True, ground.collider
            self._centre.y -= drop

    def _walkable(self, ground: Hit | None) -> bool:
        return ground is not None and ground.normal.y >= self._flat_enough

    def _sweep(self, start: glm.vec3, rise: float) -> Hit | None:
        return self.world.sweep(self._shape, start, (0, rise, 0), self._others)

    def _room(self, start: glm.vec3, rise: float) -> float:
        """How far up it can go, to at most `rise`."""
        ceiling = self._sweep(start, rise + SKIN)
        return rise if ceiling is None else max(0.0, ceiling.distance - SKIN)

    def _shove(self, start: glm.vec3, hits: list, dt: float) -> None:
        world, rapier = self.world, self.world.rapier
        self._control.solve_character_collision_impulses(
            dt, rapier.rigid_bodies, rapier.colliders, world.queries, self._shape,
            rp.Isometry3(start), self.mass, hits, self._others,
        )  # fmt: skip

    def _platform_velocity(self) -> glm.vec3:
        """How the ground underfoot moves, turning included."""
        colliders = self.world.rapier.colliders
        if self.ground is None or self.ground not in colliders:
            return glm.vec3()
        parent = colliders[self.ground].parent
        if parent is None:
            return glm.vec3()
        return glm.vec3(*self.world.body(parent).velocity_at_point(self.feet))
