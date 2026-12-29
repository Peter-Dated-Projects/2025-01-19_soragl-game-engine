# Architecture

## Layers

```
examples/, your game
        │
   soragl.init / run / stop            (context.py)
        │
   soragl.state  ◄── soragl.config     runtime objects, EngineConfig
        │
 ┌──────┼───────────────┬──────────────┬───────────┐
 system/ (ECS, world,   graphics/      audio/      io/
 game state, signals)   physics/                   (resources, models, input)
```

Dependencies point downward. `io/`, `sim/` and `audio/spatial.py` import nothing from the
rest of the engine, `havok/` only `sim/`, and `physics3d/` only `sim/` and
`graphics/scene3d.py`, which is why they are unit-tested without a window.

## Config and state

- `soragl.config.EngineConfig` holds everything you choose before the engine starts. Pass it
  to `soragl.init()`. `window_width` / `window_height` track the live window size afterwards.
- `soragl.state` holds what `init()` creates: the GL context, framebuffer, `world`,
  `resource_manager`, `texture_manager`, `audio`, signal and input handlers, and timing
  (`run_time`, `delta_time`). Always read it as `state.x`, never `from soragl.state import x`,
  or you will keep a stale copy. `state.reset()` restores the import-time defaults; `run()`
  calls it on shutdown.

## Start-up, frame, shutdown

`init(config)` sets up these, in order:

1. pygame, the OpenGL 3.3 core context and the window.
2. `input_handler`, `signal_handler`, `ResourceManager`, `TextureManager` and `AudioEngine`.
3. `GameStateManager`, which creates the default world.
4. Either the 3D post-processing framebuffer, or, when `render_mode="2d"`, the `SurfacePresenter`.

Each frame in `run()`:

1. Advance time. `delta_time` is capped at `config.max_delta_time`, so a stalled window does
   not teleport anything.
2. Poll events. They are forwarded to `InputHandler.process_event` and kept as `state.events`
   for the frame.
3. Call `input_handler.update()`.
4. Draw the frame. Both modes call `game_state_manager.update()` and `signal_handler.handle()`.
   - 3D: either a two-pass render (the scene to the framebuffer, then the post shader, while E
     is held) or a direct render.
   - 2D: clear `framebuffer_surface`, update, then present the surface.
5. Call `audio.update()`, last, so it sees this frame's positions.
6. `display.flip()` and the frame limiter.

## 2D games

Set `EngineConfig(render_mode="2d")` and draw everything with pygame into
`state.framebuffer_surface`.

- Each frame `SurfacePresenter` uploads that surface to a texture and draws it letterboxed to
  fill the window. `present_scaling` picks the filter: `"sharp"` (sharp-bilinear: crisp pixels
  at any scale, the default), `"nearest"` or `"linear"`. `present_integer_scale=True` limits the
  scale to whole numbers.
- `soragl.context.mouse_surface_position()` maps the mouse into surface pixels.
- Scenes are `GameState` subclasses that override `update()`. `on_enter()` and `on_exit()` run
  when `set_game_state`, `push_state` and `pop_state` switch scenes, and `__post_init__` runs
  only the first time a state becomes current.

Shutdown: game states, shader programs, buffers, VAOs, framebuffers, then `audio.shutdown()`,
`texture_manager.shutdown()` and `resource_manager.clear()` in that order, then `state.reset()`.

## ECS

- `system/ecs.py` is the framework: `ECSHandler` and `Component`.
- Concrete components live beside their domain in an `ecs/` folder: `ecs/` (general),
  `graphics/ecs/`, `physics/ecs/`, `audio/ecs/`. File names start with `c_`.
- A component can define `update()`, `debug()`, `__post_init__()` (runs again whenever
  another component joins the entity, so keep it idempotent), `__on_remove__()` (taken off
  its entity at runtime) and `__on_clean__()` (engine shutdown).
- Entities die through `entity.alive = False`, which emits a signal that the world handles.

## Simulation

`soragl.sim` is for game rules that must not depend on rendering or frame rate.

- `FixedStepClock.advance(real_dt, step_fn)` turns frame time into whole fixed steps,
  scaled by `speed` (0 pauses) and capped by `max_steps`, so a stall drops its backlog
  instead of freezing the game. It keeps a smoothed and a peak step time in milliseconds.
- `noise.value_noise` / `noise.fbm` are seeded by a `numpy.random.Generator`, so the same
  seed produces the same world everywhere.
- `grid.distance_field` is a BFS flow field: build it once per destination and walkers
  follow `grid.downhill`. `majority_smooth`, `neighbours_any` and `disc` help with
  procedural tile maps.
- `grid.IncrementalDistanceField` computes the same field a bounded number of tiles per
  `advance(budget)` call, for large maps where a full BFS would stall a frame.
- `Modifiers` sums `(stat, amount)` effects into multipliers (`m`) and flat additions
  (`a`, stats ending in `_add`), plus unlock flags.
- `PhaseCycle` runs repeating phases (seasons, day and night) whose numeric properties
  blend into the next phase near the end of each one.

## 3D physics

`soragl.physics3d` wraps Rapier (Rust) instead of solving in Python: 1,000 stacked boxes
take about 1 ms a step on an M2, which numpy can't come near. It imports only `soragl.sim`
and the plain data in `graphics/scene3d.py`, so it runs headless,
and it is unrelated to the 2D `soragl.physics`.

`World.advance(frame_time)` feeds `FixedStepClock`; each fixed step does, in order:

1. `before_step` callbacks: character moves, forces.
2. Rolling resistance, from the last step's contact impulses.
3. Rapier: broad phase (BVH), narrow phase (persistent, warm-started manifolds), 4 solver
   substeps with gyroscopic forces, CCD, islands and sleeping.
4. Contact callbacks, sorted by collider so that every run calls them in the same order.

`World.matrix` blends the last two steps by `clock.alpha`. The same steps give the same
bits on the same build of Rapier; its wheels don't promise that across platforms, so sync
networked physics with `soragl.net`'s authority model, not lockstep.

`Character` uses Rapier's collide-and-slide but climbs steps and finds the ground itself:
Rapier's autostep got 30 of 250 random stairs wrong with a capsule, and climbed 0.57 m
ledges with a 0.4 m limit. Its shape casts can also miss a very wide box within a
millimetre of its centre line, hence the ray in `_find_ground`.

### Water

`Water` is a height field that bodies float in, not particles: a numpy particle fluid took
4.7 ms a step for 300 particles, before touching a rigid body. Every shape is cut once into
up to 27 pieces, and all the pieces of all the bodies are pushed on in one numpy pass:
about 0.4 ms for 10 moving floaters and 1 ms for 50 on an M2, and next to nothing once they
sleep. Its step is ordered to be stable, and `tests/unit/test_water.py` fails if it isn't:

1. The volume each body pushes aside, measured against still water, raises the surface.
2. Lift comes from that new surface and from where each piece will be at the end of the
   step. It's applied as `gravity_scale`, because an impulse would never quite cancel the
   gravity that Rapier spreads over its substeps, and nothing would ever sleep.
3. Drag takes away an exact share of the speed (`1 - exp(-rate * dt)`), so it can't overshoot.
4. The waves move on, capped at half a cell a step.

### Cloth

`Cloth` is a Rapier soft body: springs along the edges, dihedral bending and optional
tethers, solved together with the rigid bodies, so contact, attachments and CCD work both
ways. We add air: every triangle is pushed along its normal by the wind it meets, minus its
own speed, as an exact share of the difference, like the water's drag. Three things to know:

- `SoftBody.trimesh` turns on shape matching, which makes a stiff shell. `Cloth` turns it off.
- Tension-only edges let cloth crumple (a draped sheet lost 23% of its area), so only
  `tethers` uses them.
- Writing a soft body's velocities wakes it and moves its pinned points, so `Cloth` skips
  the air when nothing moves, and leaves `held` points out.

Rapier's soft bodies date from September 2026 and it's pre-1.0: read its changelog before
raising the version pin, and trust the tests in `tests/unit/test_cloth.py`.

A `Mesh` that changes shape (water, cloth) calls `Mesh.update`; the renderer then fills a
fresh block of its buffer, which doesn't wait for the GPU.

`soragl.havok` is a second 3D engine beside it, not a layer over both: their shapes, joints and
handles differ, and only Rapier has the soft bodies that `Cloth` needs. How it works:

- `HavokPhysics.wasm` is a copy from the npm package `@babylonjs/havok` (version in `library.py`),
  with its MIT license next to it. To update it, replace the file and run the tests.
- The file describes its own functions, structs and enums as it starts, for JavaScript to bind
  (Emscripten's embind). `Library` reads those descriptions, so nothing is written out by hand.
- One `Library` serves the whole program. Every `World` in it is freed with its Python object.
- Havok accepts the id of a released body and reads freed memory. `World.remove` sets `Body.id`
  to 0, which Havok refuses. Keep the `Body`, not the number.
- A call costs about 20 us, so `World.step` copies every transform at once and `matrix` makes no
  calls.
- WebAssembly rounds alike everywhere. `test_every_computer_gets_the_same_answer` pins that with a
  hash, on ARM and x86 and all three systems. A new `.wasm` may change the hash.

## Resources

`ResourceManager.load(path, kind=None, **options)` resolves the path (as given, then each
search path), picks the kind from the extension, and caches by `(kind, absolute path,
options)`. Each `load` adds a reference; `release` removes one; `collect()` frees what has
none; `clear()` frees everything. A kind is a `ResourceKind(name, extensions, load, unload,
size_of)`, so other systems plug in their own. `TextureManager` does this with a `"texture"`
kind: file textures are ordinary resources whose loader reads the `"image"` resource and
whose unloader releases it.

## Audio

`AudioEngine` is a thin mixer over `pygame.mixer`: a fixed pool of channels ("voices"), a
volume per bus (`master`, `sfx`, `music`, `ui`), priority-based stealing when the pool is
full, and streamed music. A positioned voice gets its left and right gain each frame from
`audio.spatial.spatialize(listener, position, attenuation)`. Attenuation distances are in
world units, so use pixels in 2D and metres (or whatever you pick) in 3D.

## Logging

The library logs through `logging.getLogger("soragl.*")` with a `NullHandler`, so it is
silent by default. `soragl.system.log.configure(level)` prints to stderr.

## Testing

- `tests/unit/`: pure logic with no GL context (model parser, spatial audio math, resource
  manager, signals).
- `tests/e2e/`: real objects. The `engine` fixture builds the engine's objects without
  OpenGL, on SDL's dummy video and audio drivers. GPU tests use a standalone OpenGL context.
- `tests/e2e/test_engine_loop.py` plays the real loop, and the examples, through
  `soragl.testing.hidden_window`: a window that never shows, and a clock that moves the same
  amount every frame. Games can use it for their own tests:

  ```python
  with hidden_window(frames=60):  # closes the game after a second of game time
      my_game.main()
  ```

- `tests/unit/test_fuzz.py` breaks model files and network messages at random, from fixed
  seeds. A new file format or message belongs in it.
- OpenGL tests skip where there's no OpenGL, unless `SORAGL_REQUIRE_GL` is set (CI on Linux):
  then they fail. Try shaders on Mesa before shipping them; a Mac accepts code it refuses.
- Warnings are errors. No test waits for a fixed time: it steps a clock, or polls until a
  condition holds, with a limit.

## Known gaps

- `World2D.remove_entity` is deferred and only drops the entity from the world's table. Use
  `entity.alive = False` for a full teardown (chunks, components).
- Spatial audio is stereo panning, not HRTF.
