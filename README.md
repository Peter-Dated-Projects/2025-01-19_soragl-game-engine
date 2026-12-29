# SoraGL

A Python game engine for 2D and 3D games, built on [pygame-ce](https://pyga.me),
[moderngl](https://github.com/moderngl/moderngl) and Box2D. It has an entity-component
system, 2D physics, a resource manager, GPU texture management, an OBJ model loader, and an
audio engine with 2D and 3D positional sound.

Status: pre-alpha. The API will change.

## Install

SoraGL needs Python 3.11 to 3.13 (Box2D has no wheels for 3.14 yet) and an OpenGL 3.3 core
driver. Use it from another project with [uv](https://docs.astral.sh/uv/):

```bash
# a pinned release from git
uv add git+https://github.com/<you>/soragl@v0.1.0

# or a local checkout you are still editing
uv add --editable ../soragl-game-engine
```

## Quick start

```python
import soragl
from soragl import state
from soragl.audio import Attenuation
from soragl.audio.ecs import c_audio_listener, c_audio_source
from soragl.config import EngineConfig
from soragl.physics import entity

soragl.init(EngineConfig(window_title="My game"))
state.resource_manager.add_search_path("assets")  # so you can write "hit.wav"

player = state.world.add_entity(entity.Entity(name="player"))
player.add_component(c_audio_listener.AudioListenerComponent())

campfire = state.world.add_entity(entity.Entity(name="campfire"))
campfire._position.xy = (300, 0)
campfire.add_component(
    c_audio_source.AudioSourceComponent(
        "fire.ogg",
        loop=True,
        attenuation=Attenuation(min_distance=50, max_distance=800),  # pixels in 2D
    )
)

soragl.run()
```

Asset paths are resolved against the working directory first, then against any directory
added with `add_search_path`. Run `uv run python examples/spatial_audio/main.py` for a
working version that circles a sound around you.

## What is in it

| Area | Module | Notes |
| --- | --- | --- |
| Config and state | `soragl.config`, `soragl.state` | `EngineConfig` is passed to `init()`. Runtime objects live on `state`. |
| ECS | `soragl.system.ecs`, `*/ecs/c_*.py` | Components sit next to the domain they belong to. |
| Resources | `soragl.io.resource_manager` | Image, audio, model, json, text and bytes. Cached, ref counted, scoped, with stats. |
| Models | `soragl.io.model` | `.obj` and `.mtl` into unindexed `float32` vertices (`3f 2f 3f`). |
| Textures | `soragl.graphics.texture` | Filter, wrap, anisotropy, mipmaps and flips are part of the cache key. Render targets. |
| Audio | `soragl.audio` | Buses, voice pool with priorities, music, distance models, stereo panning. |
| Physics (2D) | `soragl.physics` | AABB and Box2D-backed colliders, SAT detection and resolution. |
| Physics (3D) | `soragl.physics3d` | Headless, on [Rapier](https://rapier.rs): rigid bodies, rolling, CCD, contact callbacks, queries, a walking character, water, cloth. Optional extra. |
| Physics (3D), Havok | `soragl.havok` | Headless, on Havok's free web build: rigid bodies, sensors, layers, ray casts, contact callbacks, and every Havok function. The same result on every computer. |
| Simulation | `soragl.sim` | Headless: fixed-step clock, seeded noise, grid flow fields, stat modifiers, phase cycles. |
| 2.5D rendering | `soragl.graphics.renderer3d`, `scene3d`, `shot`, `animation`, `recorder` | Lit toon meshes, flat sprites in 3D, shadows, particles, camera shots (orbit, roll, perspective, dolly zoom, framing), keyframe animation, headless video export. |

### Resources and textures

```python
from soragl.graphics.texture import TextureSettings

resources = state.resource_manager
level = resources.load("levels/one.json")  # parsed json
cat = resources.load("models/cat.obj")  # ModelData: .vertices, .groups, .materials

with resources.scope() as scope:  # released and freed when the block ends
    scope.load("music/boss.ogg")

crisp = state.texture_manager.load(
    "hero.png", TextureSettings(filter="nearest", mipmaps=False)
)
state.texture_manager.release(crisp)
state.texture_manager.collect()  # frees textures nobody references
print(resources.stats())  # count, bytes, per kind
```

### Audio

```python
audio = state.audio
audio.set_bus_volume("music", 0.6)
audio.play("hit.wav", priority=5)  # plain sound
audio.play("growl.wav", position=(10, 0, -4))  # 3D position
audio.play_music("theme.ogg", fade_ms=1000)
```

Positioned sound uses distance attenuation (`INVERSE`, `LINEAR`, `EXPONENTIAL`, `NONE`) and
constant-power stereo panning relative to the listener. It does not do HRTF, front/back
cues or Doppler. If the machine has no audio device the engine logs a warning and every
audio call becomes a no-op.

### Headless simulation

`soragl.sim` imports nothing from the rest of the engine, so game rules built on it run in
tests and tools without a window.

```python
import numpy as np
from soragl.sim import FixedStepClock, Modifiers, PhaseCycle, grid, noise

clock = FixedStepClock(step=0.1, speed=2.0)  # 10 ticks per game second, double speed
clock.advance(state.delta_time, my_game.step)  # runs my_game.step(0.1) once per tick owed

height = noise.fbm(np.random.default_rng(seed), 128, 128, cell=32)  # same seed, same map
field = grid.distance_field(walkable, sources=[(64, 64)])  # flow field toward (64, 64)
# big maps: build it a slice per tick instead, so no frame pays for the whole BFS
builder = grid.IncrementalDistanceField(walkable, sources=[(64, 64)])
while not builder.advance(budget=3000): ...  # one call per tick; builder.field is partial meanwhile
x, y = grid.downhill(field, x, y)  # next tile for any walker

mods = Modifiers().apply([("worker.speed", 0.2), ("territory_add", 4)])
mods.m("worker.speed"), mods.a("territory")  # 1.2, 4

seasons = PhaseCycle([{"food": 1.0}, {"food": 0.2}], length=180.0, blend=0.2)
seasons.advance(dt)
seasons.value("food")  # blends into the next phase over its last 20%
```

### 3D physics

`soragl.physics3d` runs [Rapier](https://rapier.rs) at a fixed 60 steps a second, whatever
the frame rate. Install it with `uv add "soragl[physics3d]"` (no Intel Mac wheel). Bodies,
shapes, joints and collision layers are Rapier's own builders; `World` adds what a game
loop needs around them.

```python
import rapier3d as rp
from soragl.physics3d import Character, World

world = World()
world.add(rp.RigidBody.fixed(), rp.Collider.cuboid(50, 0.5, 50).translation((0, -0.5, 0)))
ball = world.add(
    rp.RigidBody.dynamic().translation((0, 5, 0)),
    rp.Collider.ball(0.5).friction(1.0).restitution(0.3),
    rolling=0.01,  # metres; at 0 it would roll forever
)
hero = Character(world, feet=(3, 0, 0), step_height=0.4, max_slope=45)
world.before_step.append(lambda dt: hero.move(wanted_velocity, dt))  # per step, not frame

# every frame
world.advance(state.delta_time)
ball_mesh.model = world.matrix(ball)  # smooth: between the last two steps

world.watch(world.body(ball).colliders[0], lambda phase, other: ...)  # enter, stay, exit
hit = world.raycast(eye, forward, distance=100)  # .body .point .normal; also sweep, overlap
```

Water floats things, slows them, and ripples where they move:

```python
from soragl.physics3d import Water

lake = Water(world, low=(-20, -5, -20), high=(20, 0, 20))  # surface at y = 0
crate = rp.Collider.cuboid(0.5, 0.5, 0.5).density(400)  # kg/m3: floats 40% under
world.add(rp.RigidBody.dynamic().translation((0, 3, 0)), crate)

surface = MeshInstance(lake.mesh())
lake.mesh()  # every frame, after world.advance: brings that same mesh up to date
```

It's a height field, so its cost depends on `cells`, not on the size of the lake; there are
no fluid particles. `thickness=20` makes it goo, `flow` gives it a current, and `splash`
takes a `ParticleEmitter`. Set densities: Rapier's default of 1 is lighter than a balloon.

Cloth takes any triangle mesh, in world space, as its shape at rest:

```python
from soragl.physics3d import Cloth

cape = Cloth(world, vertices, triangles, mass=0.8, tethers=True, pins=[0, 1])
cape.attach([3, 4], ball)  # these points now follow the body, and pull on it
cape.wind = (0, 0, 6)  # m/s

flag = MeshInstance(cape.mesh())
cape.mesh()  # every frame, like the lake's; two-sided
```

It drapes over any collider. `bend` and `stretch` set how stiff it is, `tear=0.5` lets it
rip at 50% stretch, and `self_collide=True` keeps folds apart. A moving sheet of 256 points
costs 0.5 to 1 ms a step on an M2. `tethers` stops hanging cloth from sagging.

- Fast things need `.ccd_enabled(True)` on their body, or they pass through thin moving ones.
- Apply forces in `before_step`. `add_force` stays on until `reset_forces`; impulses don't.
- `world.set_grip(collider, 1.5)` makes static friction 1.5 times the dynamic one.
- For joints, snapshots and everything else, use `world.rapier`.

### Havok

`soragl.havok` runs [Havok](https://www.havok.com) with the same fixed steps. It installs with
the engine, Intel Macs included.

```python
from soragl import havok

world = havok.World()
world.add(havok.box(100, 1, 100), at=(0, -0.5, 0), kind="static")
crate = world.add(havok.box(1, 1, 1), at=(0, 5, 0), density=400, bounce=0.2)
world.watch(crate, lambda phase, other: print(phase, other))

world.advance(state.delta_time)  # once per frame
mesh_instance.model = world.matrix(crate)
crate.push((0, 900, 0))  # kg m/s
hit = world.raycast(origin=(0, 10, 0), direction=(0, -1, 0))  # .body, .distance, .point
```

| | `soragl.havok` | `soragl.physics3d` (Rapier) |
| --- | --- | --- |
| 100 and 1,000 moving boxes, a step (M2) | 0.24 and 3.0 ms | 0.11 and 1.2 ms |
| Same result on every computer | Yes, to the last bit | Only on the same build |
| Water, cloth, walking character, rolling resistance | No | Yes |
| Intel Mac | Yes | No |

- It's the WebAssembly build that Babylon.js publishes under the MIT license, not the paid
  C++ SDK. `wasmtime` runs it, and the first `World` takes about 0.3 s to load it.
- Everything else Havok does (joints, motors, shape casts) is a function on `world.havok`,
  named as in its [type definitions](https://www.npmjs.com/package/@babylonjs/havok), taking
  `world.id` and `body.id`. Each call costs about 20 us, so don't make hundreds a frame.

### Multiplayer

`soragl.net` puts a game online in one of two ways, chosen by the player:

* `via="p2p"`: a player's machine hosts; everyone else connects to its IP and port
  (LAN, or the internet with that UDP port forwarded on the host's router).
* `via="steam"`: Steam carries the traffic. The host makes a Steam lobby, others join it
  by lobby id, and Steam relays everything, so nobody forwards ports. This needs
  `uv sync --extra steam` (the [py_steam_net](https://github.com/HeatXD/py_steam_net)
  wheels), Valve's `libsteam_api` from the Steamworks SDK put in place once with
  `python -m soragl.net.steam install <path>`, and Steam running and signed in. App id
  480 (Valve's Spacewar test app) works until the game has its own.

And one of two sync models:

* `model="lockstep"`: only inputs travel and every machine runs the same deterministic
  simulation (RTS, many units). Checksums catch a drifting peer and resync it from a
  snapshot; late joiners get a snapshot too.
* `model="authority"`: the host simulates; clients send inputs and show the host's
  snapshots, interpolated (physics and action games: nothing needs to be deterministic).

The game supplies four methods, all bytes in and out (the engine never unpickles network
data):

```python
class MyGame:
    def net_input(self) -> bytes: ...                   # the local player's input
    def net_step(self, dt, inputs: dict[int, bytes]): ...  # one tick, every player's input
    def net_snapshot(self) -> bytes: ...                # the whole state
    def net_restore(self, data: bytes): ...             # become that state
    # optional: net_checksum() -> int, net_interpolate(older, newer, t)

session = soragl.net.host(game, via="p2p", model="lockstep", game_id="my-game", version="1.0")
session = soragl.net.join(game, via="p2p", address="192.168.1.20:7777", model="lockstep",
                          game_id="my-game", version="1.0")
for event in session.update(state.delta_time): ...  # join, leave, joined, rejected, closed, desync
```

The handshake refuses a client with a different game, version or sync settings, with the
reason. A dedicated server is a host whose own input is empty, run without a window by
`soragl.net.run_headless(session)`. `examples/net_demo` is a playable example of all of
it.

### 2.5D scenes and recorded clips

Flat pixel-art sprites standing in a lit 3D world (Paper Mario style), rendered
headless at a fixed frame rate and written to video. A `Scene` is plain data, so a
simulation can build one per frame from its own state.

```python
import moderngl
from soragl.graphics.camera import Camera3D
from soragl.graphics.recorder import FrameRecorder
from soragl.graphics.renderer3d import Renderer
from soragl.graphics.scene3d import Material, Mesh, MeshInstance, Scene, Sprite3D
from soragl.graphics.shot import Key, Shot

ctx = moderngl.create_standalone_context(require=330)  # or state.gl_context
renderer = Renderer(ctx, (1440, 2560), pixel_scale=4)  # draws at 360x640, scales up sharp
camera = Camera3D(0, orthogonal=True, width=1440, height=2560)
shot = Shot([Key(0, (0, 1, 0), height=12), Key(5, (4, 1, 0), height=8)])
scene = Scene(
    meshes=[MeshInstance(Mesh.plane(40, 40)), MeshInstance(Mesh.box((4, 3, 4)))],
    sprites=[Sprite3D(hero_texture, (3, 0, 3), size=(1, 1.5))],
)
# read frames at 360x640 and let ffmpeg upscale: same video, 16x less readback
with FrameRecorder("clip.mp4", renderer.render_size, fps=30, upscale=4) as recorder:
    for i in range(150):
        shot.apply(camera, i / 30)
        renderer.render(scene, camera)  # add target=ctx.screen to also show it in a window
        recorder.write(renderer.read_pixels(native=True))
```

Passes: directional shadow map, toon-lit meshes, alpha-cut sprites (they cast
shadows and are hidden by walls through the depth buffer), blended particles, then
the upscale. Needs `ffmpeg` on PATH to record. `examples/isekai_slice` is a full
10 second scene.

### Camera shots

A `Shot` is a list of `Key`s, each the camera's pose at a time, plus `Shake`s. Keys
glide into each other with an easing curve, or `ease="cut"`. Besides `target`,
`yaw`, `pitch` and `height` (the view height at the target), a key takes the same
controls as a three.js camera:

```python
Key(2.0, hero_at, roll=8)                   # tilt the picture, degrees
Key(3.0, hero_at, height=6, fov=40)         # perspective; same framing at the target
Key(4.0, hero_at, height=6, fov=75)         # keep height, change fov: a dolly zoom
Key(5.0, hero_at, eye=(3, 2.5, 6), fov=45)  # camera position + lookAt; a tripod pan
Key(6.0, hero_at, screen=(0, -0.33))        # put the target in the lower third
Shake(6.5, 0.23, 0.1, 15, roll=4)           # impact kick that flips every frame
```

`fov=None` (the default) is orthographic; switching projection needs a cut. A
`target` or `eye` can be a function of time to follow something. `Shot.apply` sets the
camera's projection, roll and position for time `t`; `Sprite3D(billboard="screen")`
stays level in a rolled picture, for HUDs.

### Keyframe animation

`soragl.graphics.animation` works like three.js's animation system: keyframe tracks,
clips, a mixer with loops, weights and crossfades, and an Object3D-style node tree
addressed by `"node.property"` paths. Everything is sampled from time `t`, never
advanced by a clock, so a frame renders the same alone, scrubbed or replayed.

```python
from soragl.graphics.animation import AnimationClip, Mixer, Node, Track, euler

arm = Node("arm", position=(0.45, 1.5, 0), mesh=arm_mesh)
root = Node("root").add(Node("hero", mesh=body_mesh).add(arm))
walk = AnimationClip("walk", {"hero.position": Track([0, 2], [(-2, 0, 0), (2, 0, 0)], easing="in_out_sine")})
wave = AnimationClip("wave", {"arm.rotation": Track([0, 0.25, 0.5], [euler(z=0), euler(z=150), euler(z=110)], interpolation="smooth")})
mixer = Mixer(root)  # partial weights blend toward the nodes' rest pose
mixer.play(walk)
mixer.play(wave, at=1.0, loop="pingpong", fade_in=0.3)

scene = root.draw(mixer.sample(t), Scene())  # the same t you pass to shot.apply
```

Track values can be numbers, vectors, `glm.quat` rotations (slerped) or anything else
(textures, pose names), which switch at each key. `EASINGS` holds `linear`, `smooth`,
`smoother` and `in_`/`out_`/`in_out_` `quad`, `cubic`, `quart`, `sine`, `expo`, `back`,
`elastic` and `bounce`; `shot.Key(ease=...)` takes the same names.

### 2D games

```python
import pygame
import soragl
from soragl import state
from soragl.config import EngineConfig
from soragl.system.game_state import GameState

soragl.init(
    EngineConfig(render_mode="2d", framebuffer_width=480, framebuffer_height=270)
)


class Play(GameState):
    def update(self):
        pygame.draw.circle(state.framebuffer_surface, (255, 200, 80), (240, 135), 20)


state.game_state_manager.add_game_state("play", Play("play"))
state.game_state_manager.set_game_state("play")
soragl.run()  # scaled to the window, pixels kept sharp
```

## Layout

```
src/soragl/
  audio/       engine, spatial math, listener and source components
  ecs/         general-purpose components (sprites, tasks, particles)
  graphics/    buffers, camera, shaders, textures, sprite sheets
  io/          input, resource manager, model loader
  physics/     2D: entities, interaction field, collision detection and resolution
  havok/       3D: the Havok world, and the library that runs its WebAssembly
  physics3d/   3D: the Rapier world, the walking character, water, cloth
  net/         multiplayer: UDP and Steam transports, sessions, lockstep and authority
  sim/         headless simulation helpers (clock, noise, grid, modifiers, cycles)
  system/      ECS core, world, game state, signals, animation, logging
  data/        shaders bundled with the package
  testing.py   play your game in a hidden window, for its tests
examples/      archer_demo (full demo), spatial_audio, net_demo, isekai_slice (2.5D clip)
tests/         unit/ (pure logic) and e2e/ (real pygame, mixer and OpenGL objects)
docs/          architecture.md
```

## Development

```bash
uv sync                       # create .venv and install everything, including dev tools
uv run pytest                 # tests; the OpenGL ones skip without a display (Linux: xvfb-run)
uv run ruff check             # lint
uv run ruff format            # format
uv run python examples/archer_demo/main.py
uv build                      # sdist + wheel in dist/
```

Conventions: `snake_case` for modules, functions and variables, `PascalCase` for classes.
Component modules start with `c_`. Log through `logging.getLogger(__name__)`; call
`soragl.system.log.configure()` in your app to see the output.

## About the game

Welcome to game development with Peter! Today we will be coding the greatest game to ever
walk the earth. Walk. No.. more like `ink` the earth haha... yeah its an ink game.
**Splatoon** but better and rogue-lite and with **teleportation** because that's always nice.

Also...

We've got anime based lore lol. That's good right? Kinda like `Wistoria` but **ink** and
**squids** and **gun** and **teleport**.

### Development log

I should start a YouTube series for this if I want to get anywhere.

### Images

Hey. Here are some images of my work so far.

![image6](docs/images/img_4031.jpg)
![image5](docs/images/img_4030.jpg)
![image4](docs/images/img_4029.jpg)
![image3](docs/images/img_4028.jpg)
![image2](docs/images/img_4027.jpg)
![image1](docs/images/img_4026.jpg)
